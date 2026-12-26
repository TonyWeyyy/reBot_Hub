"""Shared read-only runtime log analysis, Chinese diagnosis report, query & export engine.

Pure Python stdlib so CLI, Gateway, Agent, Desktop Log Center, and `.envs/rt` share
exact same parsing, causal attribution, incident timeline, comparison & redaction rules.

Compatibility guarantees:
- Reads both legacy v1 sessions (e.g. `20261226_133053_desktop_real`) and v2 sessions.
- Skips corrupted JSONL lines gracefully and reports `corrupted_lines`.
- Never fabricates missing measurements or backfills unknown values.
- Distinguishes proven causality (matching trace_id/run_id/incident_id) from mere
  time proximity (`correlation="time_proximity_only"`).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import re
from typing import Any
import zipfile

from .hub_logging import (
    _sanitize_value,
    flush_hub_logging,
    get_hub_log_root,
    list_log_sessions,
    resolve_session_dir,
    sanitize_text,
    write_text_atomic,
)

# Known human-readable advice indexed by event or reason_code
DIAG_ADVICE: dict[str, str] = {
    "camera_open_failed": "核对相机序列号、USB 带宽与设备占用，检查深度流与重连记录。",
    "grasp_plan_empty": "复查目标掩码、深度有效比例和候选抓姿拒绝原因。",
    "ik_unreachable": "检查关节余量及预抓、抓取、撤离三段逆解可达性。",
    "pick_contact_unconfirmed": "对照闭合开度、触觉基线和目标宽度，确认是否实际接触到目标。",
    "pick_object_slipped": "检查撤回/抬升阶段左右指垫载荷、滑移指标和目标宽度。",
    "pick_tactile_aborted": "核对触觉帧龄、过压保护阈值及传感器健康状态。",
    "v13_contact_lost": "对照接触丢失前后的左右 ADC 载荷、夹爪开度和运动速度。",
    "watchdog_tripped": "检查控制命令间隔、上位机 CPU/负载和反馈延迟，确认保持状态。",
    "estop_latched": "确认急停来源（按键/RPC/看门狗/保护），排除故障并复核姿态后再复位。",
    "tactile_calib_failed": "检查空载/轻按实测 ADC、左右接线、指尖 CoP 区域及夹爪张开到位状态。",
    "left_pressure_insufficient": "左指尖实测压力低于 80 ADC 阈值，请稳住轻按左指尖前端并检查传感器连接。",
    "right_pressure_insufficient": "右指尖实测压力低于 80 ADC 阈值，请稳住轻按右指尖前端并检查传感器连接。",
    "left_opposite_side_pressed": "核验左指时右指同时受力过大，请避免双指同按或核对左右 USB 接线。",
    "right_opposite_side_pressed": "核验右指时左指同时受力过大，请避免双指同按或核对左右 USB 接线。",
    "left_cop_off_tip": "左指按压位置偏离指尖（列号 > 3），请移至指尖前端重新核验。",
    "right_cop_off_tip": "右指按压位置偏离指尖（列号 > 3），请移至指尖前端重新核验。",
    "tare_load_too_high": "空载归零时总力 >= 40 ADC，请移开指间物体并检查指垫是否受压。",
    "stale_grasp": "目标位姿已变化，请重新检测并预演抓姿。",
    "camera_unavailable": "先恢复相机视频流反馈，再重新检测目标。",
    "estop_or_m6_latched": "现场核实保护来源，排除故障后再由本机解除。",
    "explicitly_released": "控制会话已主动释放，属正常退出或停止；若非预期操作请检查前端焦点与停止事件。",
    "session_expired": "控制会话心跳超时（>650ms），检查浏览器卡顿、事件循环阻塞或网络抖动。",
    "station_state_changed": "会话期间安全或设备状态发生改变，请对照 changed_fields 检查使能/急停/故障纪元。",
    "no_active_session": "无活跃连续控制会话收到心跳，通常是停止后前端残留一次脉冲。",
    "slow_http_request": "查看该接口的 phase_timings_ms 判断瓶颈位于相机读帧、模型推理还是后处理。",
}

_NORMAL_APPROVAL_428_EVENTS = frozenset({"approval_challenge"})


def _read_jsonl_safe(path: Path) -> tuple[list[dict[str, Any]], int]:
    if not path.is_file():
        return [], 0
    rows: list[dict[str, Any]] = []
    bad = 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        rows.append(obj)
                    else:
                        bad += 1
                except Exception:
                    bad += 1
    except OSError:
        return [], 0
    return rows, bad


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _is_normal_428(ev: dict[str, Any]) -> bool:
    """Recognize normal local confirmation 428 in both v2 and legacy v1 logs."""
    name = str(ev.get("event") or "")
    if name in _NORMAL_APPROVAL_428_EVENTS:
        return True
    if name == "http_4xx":
        data = ev.get("data") or {}
        if data.get("status") == 428:
            return True
    return False


def _discover_session_artifacts(session_dir: Path, meta: dict[str, Any]) -> list[dict[str, Any]]:
    art_doc = _read_json_safe(session_dir / "artifacts.json")
    items: list[dict[str, Any]] = [a for a in (art_doc.get("artifacts") or []) if isinstance(a, dict)]
    known_paths = {str(a.get("path")) for a in items if a.get("path")}
    # Discover unindexed TCP pivot CSVs inside legacy/current session directory
    for csv_p in sorted(session_dir.glob("tcp_pivot_trace_*.csv")):
        sp = str(csv_p)
        if sp not in known_paths:
            try:
                sz = csv_p.stat().st_size
            except OSError:
                sz = 0
            items.append({
                "artifact_id": f"tcp_csv_{hashlib.sha1(sp.encode('utf-8')).hexdigest()[:10]}",
                "kind": "tcp_pivot_csv",
                "name": csv_p.name,
                "path": sp,
                "size_bytes": sz,
                "auto_discovered": True,
            })
            known_paths.add(sp)
    # Discover incidents inside session_dir/incidents/
    inc_root = session_dir / "incidents"
    if inc_root.is_dir():
        for d in sorted(inc_root.iterdir()):
            if d.is_dir() and (d / "summary.json").is_file() and str(d) not in known_paths:
                sdoc = _read_json_safe(d / "summary.json")
                items.append({
                    "artifact_id": f"incident_{d.name}",
                    "kind": "incident",
                    "name": d.name,
                    "path": str(d),
                    "incident_id": sdoc.get("incident_id", d.name),
                    "reason_code": sdoc.get("primary_reason", ""),
                    "severity": sdoc.get("severity", ""),
                    "auto_discovered": True,
                })
                known_paths.add(str(d))
    return items


def list_incidents(*, session: str = "latest", log_root: str | Path | None = None) -> list[dict[str, Any]]:
    """List captured incident summaries inside a session directory, newest first."""
    try:
        sdir = resolve_session_dir(session, log_root=log_root)
    except FileNotFoundError:
        return []
    inc_root = sdir / "incidents"
    if not inc_root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for d in sorted(inc_root.iterdir(), key=lambda p: p.name, reverse=True):
        if not d.is_dir():
            continue
        sp = d / "summary.json"
        if not sp.is_file():
            continue
        doc = _read_json_safe(sp)
        if doc:
            doc.setdefault("incident_id", d.name)
            doc.setdefault("session_id", sdir.name)
            out.append(doc)
    return out


def load_incident_detail(
    incident_id: str,
    *,
    session: str = "latest",
    max_points: int = 480,
    log_root: str | Path | None = None,
) -> dict[str, Any]:
    """Load incident summary + decompressed, evenly downsampled timeline for charting."""
    sdir = resolve_session_dir(session, log_root=log_root)
    safe_id = Path(str(incident_id).strip()).name
    inc_dir = (sdir / "incidents" / safe_id).resolve()
    if inc_dir.parent != (sdir / "incidents").resolve() or not inc_dir.is_dir():
        raise FileNotFoundError(f"Incident not found: {incident_id}")
    summary = _read_json_safe(inc_dir / "summary.json")
    tl_file = inc_dir / str(summary.get("timeline_file") or "timeline.jsonl.gz")
    rows: list[dict[str, Any]] = []
    corrupted = 0
    if tl_file.is_file():
        opener = gzip.open if tl_file.suffix == ".gz" else open
        try:
            with opener(tl_file, "rt", encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    s = ln.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                        if isinstance(obj, dict):
                            rows.append(obj)
                        else:
                            corrupted += 1
                    except Exception:
                        corrupted += 1
        except OSError:
            pass

    first_ns = int(summary.get("first_trigger_monotonic_ns") or 0)
    cap = max(20, min(2000, int(max_points)))
    if len(rows) > cap:
        # Preserve exact trigger-nearest points while downsampling evenly
        step = max(1, len(rows) // cap)
        sampled = rows[::step]
        if rows[-1] is not sampled[-1]:
            sampled.append(rows[-1])
        rows = sampled[:cap]

    series_rt: list[dict[str, Any]] = []
    series_tactile: list[dict[str, Any]] = []
    for r in rows:
        m_ns = int(r.get("monotonic_ns") or r.get("mono_ns") or 0)
        t_rel_s = round((m_ns - first_ns) * 1e-9, 3) if (first_ns and m_ns) else None
        stream = str(r.get("stream") or "")
        if stream == "rt_control" or "q_act_rad" in r:
            series_rt.append({
                "t_rel_s": t_rel_s,
                "seq": r.get("seq"),
                "mode": r.get("mode"),
                "q_act_rad": r.get("q_act_rad"),
                "q_cmd_rad": r.get("q_cmd_rad"),
                "tau_act_nm": r.get("tau_act_nm"),
                "track_err_deg": r.get("track_err_deg"),
                "gripper_deg": r.get("gripper_deg"),
                "latency_ms": r.get("latency_ms"),
            })
        elif stream == "tactile" or "left_adc" in r:
            series_tactile.append({
                "t_rel_s": t_rel_s,
                "left_adc": r.get("left_adc"),
                "right_adc": r.get("right_adc"),
                "total_adc": r.get("total_adc"),
                "peak_adc": r.get("peak_adc"),
                "age_ms": r.get("age_ms"),
                "pair_skew_ms": r.get("pair_skew_ms"),
                "slip": r.get("slip"),
            })

    return {
        "ok": True,
        "summary": summary,
        "corrupted_lines": corrupted,
        "rt_series": series_rt,
        "tactile_series": series_tactile,
        "sample_count": len(rows),
    }


def _synthesize_operations_from_events(ev_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fallback operation view for legacy v1 sessions lacking `operations.jsonl`."""
    ops: list[dict[str, Any]] = []
    seq = 0
    for ev in ev_rows:
        name = str(ev.get("event") or "")
        if name not in ("http_mutation", "http_4xx", "http_5xx", "operation_failed", "http_slow", "approval_challenge", "tactile_calib_failed", "tactile_calib_step_ok"):
            continue
        data = ev.get("data") or {}
        path = str(data.get("path") or ev.get("summary") or name)
        # Skip raw pulse spam when synthesizing legacy ops
        if name == "http_mutation" and path == "/api/motion/session/pulse":
            continue
        seq += 1
        status_code = data.get("status")
        if _is_normal_428(ev):
            biz = "pending_approval"
            rc = "confirmation_required"
        elif name in ("http_5xx", "http_4xx", "operation_failed", "tactile_calib_failed"):
            biz = "failed"
            rc = str(ev.get("reason_code") or data.get("reason_code") or data.get("error") or (f"http_{status_code}" if status_code else name))
            if path == "/api/motion/session/pulse" and name == "operation_failed" and not data.get("error"):
                rc = "pulse_failed_legacy_no_reason"
        elif name == "http_slow":
            biz = "succeeded"
            rc = "slow_http_request"
        else:
            biz = "succeeded"
            rc = str(ev.get("reason_code") or "")
        ops.append({
            "ts": ev.get("ts"),
            "iso": ev.get("iso", ""),
            "monotonic_ns": ev.get("monotonic_ns"),
            "log_session_id": ev.get("log_session_id", ""),
            "op_id": str(ev.get("op_id") or f"LEG-{seq:04d}"),
            "trace_id": str(ev.get("trace_id") or ""),
            "run_id": str(ev.get("run_id") or data.get("run_id") or ""),
            "source": str(ev.get("source") or "legacy"),
            "subsystem": str(ev.get("subsystem") or ""),
            "action": f"{data.get('method', 'POST')} {path}".strip() if data.get("method") else path,
            "status": biz,
            "http_status": status_code,
            "reason_code": rc,
            "duration_ms": ev.get("duration_ms", data.get("elapsed_ms")),
            "summary": str(ev.get("summary") or "")[:300],
            "legacy_synthesized": True,
        })
    return ops


def analyze_session(*, session: str = "latest", log_root: str | Path | None = None) -> dict[str, Any]:
    """Build a complete structured diagnostic analysis for any v1 or v2 hub_log session."""
    flush_hub_logging(timeout_s=0.5)
    sdir = resolve_session_dir(session, log_root=log_root)
    meta = _read_json_safe(sdir / "session_meta.json")
    ev_rows, ev_bad = _read_jsonl_safe(sdir / "events.jsonl")
    op_rows, op_bad = _read_jsonl_safe(sdir / "operations.jsonl")
    health_rows, health_bad = _read_jsonl_safe(sdir / "health.jsonl")
    incidents = list_incidents(session=sdir.name, log_root=sdir.parent)
    artifacts = _discover_session_artifacts(sdir, meta)

    is_legacy = not (sdir / "operations.jsonl").is_file() or (len(op_rows) == 0 and len(ev_rows) > 0)
    ops_effective = op_rows if op_rows else _synthesize_operations_from_events(ev_rows)

    # Time bounds
    ts_vals = [float(r["ts"]) for r in ev_rows if isinstance(r.get("ts"), (int, float))]
    start_iso = meta.get("created_at") or (ev_rows[0].get("iso", "") if ev_rows else "")
    end_iso = meta.get("ended_at") or (ev_rows[-1].get("iso", "") if ev_rows else "")
    duration_s = round(max(0.0, max(ts_vals) - min(ts_vals)), 1) if len(ts_vals) >= 2 else None

    # Counts (separating normal 428 confirmation challenges from actual faults)
    normal_428_count = 0
    pulse_ok_count = 0
    pulse_fail_count = 0
    warn_count = 0
    err_count = 0
    slow_requests: list[dict[str, Any]] = []
    fault_events: list[dict[str, Any]] = []
    config_changes: list[dict[str, Any]] = []
    rt_hz_vals: list[float] = []
    rt_p99_vals: list[float] = []
    rt_overruns = 0
    eskf_infer_ms: list[float] = []
    grasp_funnel = Counter()

    for ev in ev_rows:
        lvl = str(ev.get("level") or "INFO").upper()
        name = str(ev.get("event") or "")
        data = ev.get("data") or {}
        if _is_normal_428(ev):
            normal_428_count += 1
            continue
        if name == "http_mutation" and data.get("path") == "/api/motion/session/pulse":
            pulse_ok_count += 1
            continue
        if name == "motion_pulse_summary":
            pulse_ok_count += int(data.get("count") or 0)
            continue
        if name in ("motion_pulse_failed",) or (name == "operation_failed" and data.get("path") == "/api/motion/session/pulse"):
            pulse_fail_count += 1
        if lvl in ("ERROR", "CRITICAL"):
            err_count += 1
        elif lvl == "WARNING":
            warn_count += 1
        if name == "http_slow":
            slow_requests.append({
                "iso": ev.get("iso", ""),
                "ts": ev.get("ts"),
                "op_id": ev.get("op_id", ""),
                "path": data.get("path", ""),
                "elapsed_ms": ev.get("duration_ms", data.get("elapsed_ms")),
                "phase_timings_ms": data.get("phase_timings_ms"),
                "summary": str(ev.get("summary") or "")[:240],
            })
        if lvl in ("WARNING", "ERROR", "CRITICAL") or name in (
            "estop_latched", "watchdog_tripped", "pick_object_slipped", "pick_contact_unconfirmed",
            "v13_contact_lost", "tactile_calib_failed", "plugin_failed", "plugin_exception",
        ):
            rc = str(ev.get("reason_code") or data.get("reason_code") or data.get("error") or name)
            fault_events.append({
                "ts": ev.get("ts"),
                "iso": ev.get("iso", ""),
                "monotonic_ns": ev.get("monotonic_ns"),
                "level": lvl,
                "subsystem": ev.get("subsystem", ""),
                "event": name,
                "reason_code": rc,
                "op_id": ev.get("op_id", ""),
                "trace_id": ev.get("trace_id", ""),
                "run_id": ev.get("run_id") or data.get("run_id") or "",
                "incident_id": ev.get("incident_id", ""),
                "summary": str(ev.get("summary") or "")[:300],
                "data": data,
            })
        if name in ("config_changed", "gravity_scale_updated", "dynamics_model_updated", "tactile_calib_step_ok", "home_pose_saved"):
            config_changes.append({
                "iso": ev.get("iso", ""),
                "event": name,
                "subsystem": ev.get("subsystem", ""),
                "summary": str(ev.get("summary") or "")[:220],
            })
        if name == "rt_perf":
            if isinstance(data.get("hz_actual"), (int, float)):
                rt_hz_vals.append(float(data["hz_actual"]))
            if isinstance(data.get("step_p99_ms"), (int, float)):
                rt_p99_vals.append(float(data["step_p99_ms"]))
        # Grasp funnel
        if name in ("grasp_planned", "grasp_candidates_scored"):
            grasp_funnel["planned"] += 1
        elif name in ("pick_approach",):
            grasp_funnel["approached"] += 1
        elif name in ("pick_contact_confirmed", "v13_contact_confirmed"):
            grasp_funnel["contact_confirmed"] += 1
        elif name in ("pick_contact_unconfirmed",):
            grasp_funnel["contact_unconfirmed"] += 1
        elif name in ("pick_object_slipped", "v13_contact_lost"):
            grasp_funnel["slipped_or_lost"] += 1
        elif name in ("pick_succeeded",):
            grasp_funnel["succeeded"] += 1
        elif name in ("pick_failed", "pick_tactile_aborted"):
            grasp_funnel["failed"] += 1

    # Extract system resource peaks from health.jsonl
    cpu_vals: list[float] = []
    mem_pct_vals: list[float] = []
    disk_free_min: float | None = None
    for h in health_rows:
        kind = str(h.get("kind") or "")
        m = h.get("metrics") or {}
        if kind == "rt_health":
            if isinstance(m.get("actual_hz"), (int, float)):
                rt_hz_vals.append(float(m["actual_hz"]))
            if isinstance(m.get("step_p99_ms"), (int, float)):
                rt_p99_vals.append(float(m["step_p99_ms"]))
            rt_overruns += int(m.get("overrun_count") or 0)
        elif kind == "system_resources":
            if isinstance(m.get("cpu_pct"), (int, float)):
                cpu_vals.append(float(m["cpu_pct"]))
            if isinstance(m.get("mem_pct"), (int, float)):
                mem_pct_vals.append(float(m["mem_pct"]))
            if isinstance(m.get("disk_free_gb"), (int, float)):
                df = float(m["disk_free_gb"])
                disk_free_min = df if disk_free_min is None else min(disk_free_min, df)

    # Fault summary grouped by (level, reason_code, event)
    sev_rank = {"CRITICAL": 4, "ERROR": 3, "WARNING": 2, "INFO": 1}
    grouped_faults: dict[tuple[str, str], dict[str, Any]] = {}
    for fe in fault_events:
        k = (fe["level"], fe["reason_code"] or fe["event"])
        g = grouped_faults.get(k)
        if g is None:
            grouped_faults[k] = {
                "level": fe["level"],
                "reason_code": fe["reason_code"] or fe["event"],
                "event": fe["event"],
                "subsystem": fe["subsystem"],
                "count": 1,
                "first_iso": fe["iso"],
                "last_iso": fe["iso"],
                "sample_summary": fe["summary"],
                "advice": DIAG_ADVICE.get(fe["reason_code"]) or DIAG_ADVICE.get(fe["event"]) or "",
            }
        else:
            g["count"] += 1
            g["last_iso"] = fe["iso"]
    fault_summary = sorted(
        grouped_faults.values(),
        key=lambda x: (-sev_rank.get(x["level"], 0), -x["count"]),
    )

    # Causal timeline (distinguishing proven correlation vs time proximity)
    causal_timeline: list[dict[str, Any]] = []
    prev_fe: dict[str, Any] | None = None
    for fe in fault_events[:80]:
        corr = "root_or_standalone"
        linked_to = ""
        if prev_fe is not None:
            same_trace = bool(fe.get("trace_id") and fe["trace_id"] == prev_fe.get("trace_id"))
            same_run = bool(fe.get("run_id") and fe["run_id"] == prev_fe.get("run_id"))
            same_inc = bool(fe.get("incident_id") and fe["incident_id"] == prev_fe.get("incident_id"))
            if same_trace or same_run or same_inc:
                corr = "proven_id_link"
                linked_to = prev_fe.get("incident_id") or prev_fe.get("trace_id") or prev_fe.get("run_id") or ""
            elif isinstance(fe.get("ts"), (int, float)) and isinstance(prev_fe.get("ts"), (int, float)) and 0 <= (fe["ts"] - prev_fe["ts"]) <= 5.0:
                corr = "time_proximity_only"
                linked_to = str(prev_fe.get("reason_code") or prev_fe.get("event"))
        causal_timeline.append({
            "iso": fe["iso"],
            "level": fe["level"],
            "subsystem": fe["subsystem"],
            "event": fe["event"],
            "reason_code": fe["reason_code"],
            "op_id": fe["op_id"],
            "incident_id": fe["incident_id"],
            "summary": fe["summary"],
            "correlation": corr,
            "linked_to": linked_to,
        })
        prev_fe = fe

    op_status_counts = Counter(str(o.get("status") or "unknown") for o in ops_effective)
    total_ops = len(ops_effective)
    succ_ops = op_status_counts.get("succeeded", 0)
    fail_ops = op_status_counts.get("failed", 0)
    success_rate = round(100.0 * succ_ops / (succ_ops + fail_ops), 1) if (succ_ops + fail_ops) > 0 else None

    # Build 4-section evidence-backed recommendations
    confirmed_facts: list[str] = []
    possible_causes: list[str] = []
    missing_evidence: list[str] = []
    next_checks: list[str] = []
    if normal_428_count > 0:
        confirmed_facts.append(f"检测到 {normal_428_count} 次 HTTP 428 本机确认请求（正常审批流程，未计入错误/告警）。")
    if pulse_fail_count > 0:
        confirmed_facts.append(f"发生 {pulse_fail_count} 次控制会话心跳失败（pulse_ok={pulse_ok_count}）。")
    if slow_requests:
        worst = max(slow_requests, key=lambda x: float(x.get("elapsed_ms") or 0))
        confirmed_facts.append(f"最慢接口 {worst['path']} 耗时 {worst['elapsed_ms']} ms（共 {len(slow_requests)} 次超过 500 ms）。")
        if not worst.get("phase_timings_ms"):
            missing_evidence.append(f"{worst['path']} 缺少内部阶段耗时拆分（历史日志或旧版接口）。")
    for fs in fault_summary[:5]:
        confirmed_facts.append(f"[{fs['level']}] {fs['reason_code']} × {fs['count']}（首次 {fs['first_iso']}）：{fs['sample_summary'][:120]}")
        if fs["advice"]:
            next_checks.append(f"{fs['reason_code']} → {fs['advice']}")
    if is_legacy:
        missing_evidence.append("该会话为历史旧版日志，缺少 operations.jsonl / health.jsonl / incidents/ 结构化文件（缺失字段未虚构补全）。")
    if meta.get("unclean_shutdown"):
        confirmed_facts.append("上次运行未记录正常退出（可能崩溃、强杀或断电中断）。")
        missing_evidence.append("异常退出前的最后若干秒数据与未闭合故障窗口可能不完整。")
    if not fault_summary:
        possible_causes.append("本次运行未捕获有效告警或故障事件。")
    else:
        for ct in causal_timeline[:3]:
            if ct["correlation"] == "time_proximity_only":
                possible_causes.append(f"{ct['reason_code']} 与 {ct['linked_to']} 仅时间接近（<=5s），尚未证实直接因果。")

    return {
        "schema_version": 2,
        "session_id": sdir.name,
        "session_path": str(sdir),
        "is_legacy": is_legacy,
        "overview": {
            "created_at": start_iso,
            "ended_at": end_iso,
            "duration_s": duration_s,
            "backend": meta.get("backend", ""),
            "profile": meta.get("profile", ""),
            "clean_shutdown": meta.get("clean_shutdown"),
            "unclean_shutdown": bool(meta.get("unclean_shutdown", False)),
            "git": meta.get("git") or {"commit": "unknown"},
            "assembly_hash": meta.get("assembly_hash", ""),
            "calibration": meta.get("calibration") or {},
            "devices": meta.get("devices") or {},
            "total_events": len(ev_rows),
            "corrupted_lines": {"events": ev_bad, "operations": op_bad, "health": health_bad},
            "normal_428_filtered": normal_428_count,
            "pulse_ok_count": pulse_ok_count,
            "pulse_fail_count": pulse_fail_count,
        },
        "stats": {
            "error_count": err_count,
            "warning_count": warn_count,
            "incident_count": len(incidents),
            "slow_request_count": len(slow_requests),
            "total_operations": total_ops,
            "operation_status_counts": dict(op_status_counts),
            "operation_success_rate_pct": success_rate,
        },
        "fault_summary": fault_summary,
        "causal_timeline": causal_timeline,
        "performance": {
            "rt_hz_avg": round(sum(rt_hz_vals) / len(rt_hz_vals), 2) if rt_hz_vals else None,
            "rt_p99_max_ms": round(max(rt_p99_vals), 3) if rt_p99_vals else None,
            "rt_overruns": rt_overruns,
            "cpu_peak_pct": round(max(cpu_vals), 1) if cpu_vals else None,
            "mem_peak_pct": round(max(mem_pct_vals), 1) if mem_pct_vals else None,
            "disk_free_min_gb": round(disk_free_min, 2) if disk_free_min is not None else None,
            "slow_requests": sorted(slow_requests, key=lambda x: -float(x.get("elapsed_ms") or 0))[:15],
        },
        "grasp_funnel": dict(grasp_funnel),
        "config_changes": config_changes[-20:],
        "incidents": incidents[:30],
        "artifacts": artifacts,
        "advice": {
            "confirmed_facts": confirmed_facts,
            "possible_causes": possible_causes,
            "missing_evidence": missing_evidence,
            "next_checks": list(dict.fromkeys(next_checks)),
        },
    }


def render_diagnosis_markdown(analysis: dict[str, Any]) -> str:
    """Render a concise, evidence-grounded Chinese `diagnosis.md` report."""
    ov = analysis.get("overview") or {}
    st = analysis.get("stats") or {}
    pf = analysis.get("performance") or {}
    adv = analysis.get("advice") or {}
    lines = [
        f"# ReBot Hub 运行诊断报告 · `{analysis.get('session_id', '-')}`",
        "",
        "## 1. 运行概况",
        f"- 启动时间：{ov.get('created_at') or '未知'}",
        f"- 结束时间：{ov.get('ended_at') or '运行中或未记录'}",
        f"- 运行时长：{ov.get('duration_s')} s" if ov.get("duration_s") is not None else "- 运行时长：未知",
        f"- 后端 / 配置：`{ov.get('backend') or '-'}` / `{ov.get('profile') or '-'}`",
        f"- 退出状态：{'异常退出（已追补）' if ov.get('unclean_shutdown') else ('正常退出' if ov.get('clean_shutdown') else '进行中 / 历史未记录')}",
        f"- Git 指纹：`{(ov.get('git') or {}).get('commit', 'unknown')}`（dirty={bool((ov.get('git') or {}).get('dirty'))}）",
        f"- 日志格式：{'历史旧版 v1 兼容解析' if analysis.get('is_legacy') else '新版 v2 结构化'}（过滤正常 428 审批={ov.get('normal_428_filtered', 0)}，心跳成功={ov.get('pulse_ok_count', 0)}，心跳失败={ov.get('pulse_fail_count', 0)}）",
        "",
        "## 2. 操作统计",
        f"- 操作总数：{st.get('total_operations', 0)}（成功={((st.get('operation_status_counts') or {}).get('succeeded', 0))}，失败={((st.get('operation_status_counts') or {}).get('failed', 0))}，拒绝={((st.get('operation_status_counts') or {}).get('rejected', 0))}，待审批={((st.get('operation_status_counts') or {}).get('pending_approval', 0))}）",
        f"- 有效成功率：{st.get('operation_success_rate_pct')}%" if st.get("operation_success_rate_pct") is not None else "- 有效成功率：未知",
        f"- 错误 / 告警 / 故障现场 / 慢接口：{st.get('error_count', 0)} / {st.get('warning_count', 0)} / {st.get('incident_count', 0)} / {st.get('slow_request_count', 0)}",
        "",
        "## 3. 故障摘要",
    ]
    faults = analysis.get("fault_summary") or []
    if not faults:
        lines.append("- 无有效告警或故障。")
    else:
        for f in faults[:15]:
            lines.append(f"- **[{f['level']}] `{f['reason_code']}`** × {f['count']}（{f['first_iso']} ~ {f['last_iso']}）— {f['sample_summary']}")
    lines.extend(["", "## 4. 故障时间轴与因果关系"])
    tl = analysis.get("causal_timeline") or []
    if not tl:
        lines.append("- 无异常时间轴事件。")
    else:
        for item in tl[:25]:
            tag = {"proven_id_link": "已证实关联", "time_proximity_only": "仅时间接近(可能相关)", "root_or_standalone": "独立/首发"}.get(item["correlation"], item["correlation"])
            lines.append(f"- `{item['iso']}` [{item['level']}] `{item['reason_code']}`（{tag}）{item['summary'][:120]}")
    lines.extend([
        "",
        "## 5. 性能分析",
        f"- RT 平均频率：{pf.get('rt_hz_avg')} Hz" if pf.get("rt_hz_avg") is not None else "- RT 平均频率：未知",
        f"- RT 单步 P99 峰值：{pf.get('rt_p99_max_ms')} ms（超期={pf.get('rt_overruns', 0)}）" if pf.get("rt_p99_max_ms") is not None else "- RT 单步 P99 峰值：未知",
        f"- CPU / 内存峰值：{pf.get('cpu_peak_pct')}% / {pf.get('mem_peak_pct')}%" if pf.get("cpu_peak_pct") is not None else "- 系统资源峰值：未知（历史会话无 health.jsonl）",
    ])
    for sr in (pf.get("slow_requests") or [])[:8]:
        ph = f" 阶段={sr['phase_timings_ms']}" if sr.get("phase_timings_ms") else ""
        lines.append(f"- 慢接口 `{sr['path']}`：{sr['elapsed_ms']} ms（{sr['iso']}）{ph}")
    lines.extend(["", "## 6. 抓取统计"])
    gf = analysis.get("grasp_funnel") or {}
    lines.append("- " + (", ".join(f"{k}={v}" for k, v in gf.items()) if gf else "本次无抓取漏斗事件记录。"))
    lines.extend(["", "## 7. 配置变化"])
    cc = analysis.get("config_changes") or []
    lines.extend([f"- `{c['iso']}` `{c['event']}`: {c['summary']}" for c in cc[:10]] or ["- 未记录配置或标定变更。"])
    lines.extend(["", "## 8. 排查建议"])
    for title, key in (("已确认事实", "confirmed_facts"), ("可能原因", "possible_causes"), ("缺失证据", "missing_evidence"), ("建议检查项", "next_checks")):
        lines.append(f"### {title}")
        items = adv.get(key) or []
        lines.extend([f"- {x}" for x in items] or ["- 无。"])
    return "\n".join(lines) + "\n"


def write_session_reports(session_dir: Path) -> dict[str, Path]:
    """Generate `session_summary.json` and `diagnosis.md` atomically for `session_dir`."""
    analysis = analyze_session(session=session_dir.name, log_root=session_dir.parent)
    md = render_diagnosis_markdown(analysis)
    sum_p = session_dir / "session_summary.json"
    md_p = session_dir / "diagnosis.md"
    write_text_atomic(sum_p, json.dumps(analysis, ensure_ascii=False, indent=2, default=str) + "\n")
    write_text_atomic(md_p, md)
    return {"summary_path": sum_p, "diagnosis_path": md_p}


# ── Query, Trace, Compare & Offline Q&A ───────────────────────────────────


def query_events(
    *,
    session: str = "latest",
    subsystem: str = "",
    level: str = "",
    trace_id: str = "",
    run_id: str = "",
    reason_code: str = "",
    q: str = "",
    since_ts: float | None = None,
    until_ts: float | None = None,
    limit: int = 100,
    offset: int = 0,
    include_normal_428: bool = True,
    log_root: str | Path | None = None,
) -> dict[str, Any]:
    flush_hub_logging(timeout_s=0.5)
    sdir = resolve_session_dir(session, log_root=log_root)
    rows, bad = _read_jsonl_safe(sdir / "events.jsonl")
    sub_l = subsystem.strip().lower()
    lvl_u = level.strip().upper()
    q_l = q.strip().lower()
    matched: list[dict[str, Any]] = []
    for ev in rows:
        if not include_normal_428 and _is_normal_428(ev):
            continue
        if sub_l and sub_l not in str(ev.get("subsystem") or "").lower():
            continue
        if lvl_u and str(ev.get("level") or "").upper() != lvl_u:
            continue
        if trace_id and trace_id not in (str(ev.get("trace_id") or ""), str(ev.get("op_id") or "")):
            continue
        data = ev.get("data") or {}
        if run_id and run_id != str(ev.get("run_id") or data.get("run_id") or ""):
            continue
        if reason_code and reason_code.lower() not in str(ev.get("reason_code") or data.get("reason_code") or ev.get("event") or "").lower():
            continue
        ts = ev.get("ts")
        if since_ts is not None and (not isinstance(ts, (int, float)) or ts < since_ts):
            continue
        if until_ts is not None and (not isinstance(ts, (int, float)) or ts > until_ts):
            continue
        if q_l:
            hay = f"{ev.get('subsystem','')} {ev.get('event','')} {ev.get('summary','')} {ev.get('reason_code','')} {ev.get('op_id','')} {ev.get('trace_id','')}".lower()
            if q_l not in hay:
                continue
        matched.append(ev)
    matched.reverse()  # newest first
    lim = max(1, min(500, int(limit)))
    off = max(0, int(offset))
    return {
        "ok": True,
        "session_id": sdir.name,
        "total": len(matched),
        "corrupted_lines": bad,
        "offset": off,
        "limit": lim,
        "events": matched[off: off + lim],
    }


def query_operations(
    *,
    session: str = "latest",
    status: str = "",
    subsystem: str = "",
    q: str = "",
    failed_only: bool = False,
    limit: int = 100,
    offset: int = 0,
    log_root: str | Path | None = None,
) -> dict[str, Any]:
    flush_hub_logging(timeout_s=0.5)
    sdir = resolve_session_dir(session, log_root=log_root)
    op_rows, bad = _read_jsonl_safe(sdir / "operations.jsonl")
    legacy = False
    if not op_rows:
        ev_rows, _ = _read_jsonl_safe(sdir / "events.jsonl")
        op_rows = _synthesize_operations_from_events(ev_rows)
        legacy = True
    st_l = status.strip().lower()
    sub_l = subsystem.strip().lower()
    q_l = q.strip().lower()
    out: list[dict[str, Any]] = []
    for op in op_rows:
        cur_st = str(op.get("status") or "").lower()
        if failed_only and cur_st not in ("failed", "rejected", "error"):
            continue
        if st_l and cur_st != st_l:
            continue
        if sub_l and sub_l not in str(op.get("subsystem") or "").lower():
            continue
        if q_l:
            hay = f"{op.get('op_id','')} {op.get('trace_id','')} {op.get('action','')} {op.get('reason_code','')} {op.get('summary','')}".lower()
            if q_l not in hay:
                continue
        out.append(op)
    out.reverse()
    lim = max(1, min(500, int(limit)))
    off = max(0, int(offset))
    return {
        "ok": True,
        "session_id": sdir.name,
        "legacy_synthesized": legacy,
        "total": len(out),
        "corrupted_lines": bad,
        "operations": out[off: off + lim],
    }


def trace_operation(trace_or_op_id: str, *, session: str = "latest", log_root: str | Path | None = None) -> dict[str, Any]:
    """Correlate all events, operations & incidents linked to a `trace_id`, `op_id`, or `run_id`."""
    flush_hub_logging(timeout_s=0.5)
    sdir = resolve_session_dir(session, log_root=log_root)
    target = str(trace_or_op_id).strip()
    ev_rows, _ = _read_jsonl_safe(sdir / "events.jsonl")
    ops = query_operations(session=sdir.name, log_root=sdir.parent, limit=500)["operations"]
    matched_ops = [o for o in ops if target in (str(o.get("trace_id") or ""), str(o.get("op_id") or ""), str(o.get("run_id") or ""))]
    related_ids = {target}
    for o in matched_ops:
        for k in ("trace_id", "op_id", "run_id", "incident_id"):
            if o.get(k):
                related_ids.add(str(o[k]))
    matched_events = [
        ev for ev in ev_rows
        if any(str(ev.get(k) or (ev.get("data") or {}).get(k) or "") in related_ids for k in ("trace_id", "op_id", "run_id", "incident_id"))
    ]
    matched_events.sort(key=lambda r: int(r.get("monotonic_ns") or 0) or float(r.get("ts") or 0))
    incs = [
        inc for inc in list_incidents(session=sdir.name, log_root=sdir.parent)
        if inc.get("incident_id") in related_ids
        or any(str(tr.get(k) or "") in related_ids for tr in (inc.get("triggers") or []) for k in ("trace_id", "op_id", "run_id"))
    ]
    return {
        "ok": True,
        "session_id": sdir.name,
        "query_id": target,
        "operations": matched_ops,
        "events": matched_events,
        "incidents": incs,
    }


def compare_sessions(session_a: str, session_b: str, *, log_root: str | Path | None = None) -> dict[str, Any]:
    a = analyze_session(session=session_a, log_root=log_root)
    b = analyze_session(session=session_b, log_root=log_root)
    return {
        "ok": True,
        "session_a": a["session_id"],
        "session_b": b["session_id"],
        "delta": {
            "error_count": b["stats"]["error_count"] - a["stats"]["error_count"],
            "warning_count": b["stats"]["warning_count"] - a["stats"]["warning_count"],
            "incident_count": b["stats"]["incident_count"] - a["stats"]["incident_count"],
            "slow_request_count": b["stats"]["slow_request_count"] - a["stats"]["slow_request_count"],
            "rt_p99_max_ms_a": a["performance"]["rt_p99_max_ms"],
            "rt_p99_max_ms_b": b["performance"]["rt_p99_max_ms"],
            "config_a": a["overview"].get("calibration"),
            "config_b": b["overview"].get("calibration"),
        },
        "summary_a": a["stats"],
        "summary_b": b["stats"],
    }


def find_recurring_issues(*, limit_sessions: int = 8, log_root: str | Path | None = None) -> dict[str, Any]:
    sessions = list_log_sessions(limit=limit_sessions, log_root=log_root)
    counter: Counter[str] = Counter()
    by_code: dict[str, list[str]] = defaultdict(list)
    for s in sessions:
        try:
            a = analyze_session(session=s["session_id"], log_root=log_root)
        except Exception:
            continue
        for f in a.get("fault_summary") or []:
            rc = str(f.get("reason_code") or "")
            if not rc:
                continue
            counter[rc] += int(f.get("count") or 1)
            by_code[rc].append(s["session_id"])
    recurring = [
        {"reason_code": rc, "total_count": cnt, "sessions": list(dict.fromkeys(by_code[rc]))}
        for rc, cnt in counter.most_common(12)
        if len(set(by_code[rc])) >= 2 or cnt >= 2
    ]
    return {"ok": True, "sessions_scanned": len(sessions), "recurring": recurring}


def answer_diagnostic_question(
    question: str,
    *,
    log_root: str | Path | None = None,
    current_status: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic, read-only offline natural-language log Q&A covering all 7 core queries."""
    q = str(question or "").strip()
    ql = q.lower()
    sessions = list_log_sessions(limit=10, log_root=log_root)
    if not sessions:
        return {"ok": False, "answer": "当前 hub_log/ 目录下暂无可分析的运行日志会话。", "evidence": []}

    latest_id = sessions[0]["session_id"]
    latest = analyze_session(session=latest_id, log_root=log_root)
    ops_res = query_operations(session=latest_id, log_root=log_root, limit=300)
    ops = ops_res["operations"]
    evidence: list[dict[str, Any]] = []

    if re.search("触觉.*标定|tare|归零.*失败|核验.*失败", q):
        hits = [f for f in latest["fault_summary"] if "tactile" in f["reason_code"].lower() or "calib" in f["subsystem"].lower() or "tactile" in f["sample_summary"].lower()]
        op_hits = [o for o in ops if "tactile" in str(o.get("action", "")).lower() and o.get("status") == "failed"]
        if hits or op_hits:
            lines = [f"在会话 `{latest_id}` 中找到触觉标定失败记录："]
            for o in op_hits[:5]:
                lines.append(f"- `{o['op_id']}` ({o['iso']}) {o['action']} 失败，原因码=`{o['reason_code']}`，耗时={o.get('duration_ms')} ms，说明={o.get('summary','')[:120]}")
                evidence.append(o)
            for h in hits[:3]:
                if h.get("advice"):
                    lines.append(f"- 建议：{h['advice']}")
            return {"ok": True, "intent": "tactile_calib", "answer": "\n".join(lines), "evidence": evidence}
        return {"ok": True, "intent": "tactile_calib", "answer": f"会话 `{latest_id}` 中未发现触觉标定失败事件。", "evidence": []}

    if re.search("抓取|没抓住|抓空|滑落|接触丢失", q):
        hits = [e for e in latest["causal_timeline"] if any(k in e["reason_code"].lower() or k in e["event"].lower() for k in ("pick_", "grasp_", "slip", "contact_lost", "tactile_aborted"))]
        if hits:
            lines = [f"在会话 `{latest_id}` 中找到 {len(hits)} 条抓取相关异常："]
            for h in hits[:6]:
                lines.append(f"- `{h.get('op_id') or '-'}` ({h['iso']}) `{h['reason_code']}` — {h['summary'][:120]}")
                evidence.append(h)
            return {"ok": True, "intent": "grasp_failure", "answer": "\n".join(lines), "evidence": evidence}
        return {"ok": True, "intent": "grasp_failure", "answer": f"会话 `{latest_id}` 中未发现抓取失败事件（抓取漏斗={latest['grasp_funnel'] or '无记录'}）。", "evidence": []}

    if re.search("突然停止|急停|停了|为什么停", q):
        hits = [e for e in latest["causal_timeline"] if any(k in e["reason_code"].lower() for k in ("estop", "watchdog", "can", "fault", "expired", "release"))]
        if hits:
            lines = [f"在会话 `{latest_id}` 中找到可能导致停止的事件："]
            for h in hits[:6]:
                lines.append(f"- `{h.get('op_id') or '-'}` ({h['iso']}) `{h['reason_code']}` [{h['correlation']}] — {h['summary'][:120]}")
                evidence.append(h)
            return {"ok": True, "intent": "sudden_stop", "answer": "\n".join(lines), "evidence": evidence}
        return {"ok": True, "intent": "sudden_stop", "answer": f"会话 `{latest_id}` 中未检测到急停/看门狗停止记录（可能为主动停止或当前未连接故障日志）。", "evidence": []}

    if re.search("超时|timeout|watchdog", ql):
        today = datetime.now().strftime("%Y%m%d")
        cnt = 0
        details: list[str] = []
        for s in sessions:
            if not s["session_id"].startswith(today) and len(sessions) > 1:
                continue
            a = analyze_session(session=s["session_id"], log_root=log_root)
            for f in a["fault_summary"]:
                if any(k in f["reason_code"].lower() for k in ("timeout", "watchdog", "expired", "pulse")):
                    cnt += f["count"]
                    details.append(f"`{s['session_id']}`: `{f['reason_code']}` × {f['count']}")
                    evidence.append(f)
        ans = f"今天共检索到 {cnt} 次控制/心跳超时相关事件。" + ("\n" + "\n".join(f"- {d}" for d in details[:8]) if details else "")
        return {"ok": True, "intent": "control_timeouts", "answer": ans, "evidence": evidence}

    if re.search("重复|最近几次|经常|总是", q):
        rec = find_recurring_issues(limit_sessions=6, log_root=log_root)
        if rec["recurring"]:
            lines = [f"扫描最近 {rec['sessions_scanned']} 次会话，发现重复出现的问题："]
            for r in rec["recurring"][:6]:
                lines.append(f"- `{r['reason_code']}` 共 {r['total_count']} 次，涉及会话：{', '.join(r['sessions'][:4])}")
            return {"ok": True, "intent": "recurring", "answer": "\n".join(lines), "evidence": rec["recurring"][:6]}
        return {"ok": True, "intent": "recurring", "answer": f"最近 {rec['sessions_scanned']} 次会话未发现跨运行重复故障。", "evidence": []}

    if re.search("6d|eskf|foundationpose|卡顿|慢.*模型|相机慢", ql):
        slow = [s for s in latest["performance"]["slow_requests"] if any(k in s["path"].lower() for k in ("eskf", "tracking", "vision", "grasp", "camera"))]
        if slow:
            lines = [f"会话 `{latest_id}` 中定位到以下 6D/视觉慢接口："]
            for s in slow[:5]:
                pt = s.get("phase_timings_ms") or {}
                verdict = ""
                if pt:
                    cam_ms = float(pt.get("camera_read_ms") or 0)
                    inf_ms = float(pt.get("yoloe_infer_ms") or pt.get("infer_ms") or 0)
                    verdict = "（瓶颈偏向模型推理）" if inf_ms > cam_ms * 1.5 else ("（瓶颈偏向相机取帧）" if cam_ms > inf_ms * 1.5 else "")
                else:
                    verdict = "（历史日志未拆分相机与推理阶段耗时，新版已补齐 phase_timings_ms）"
                lines.append(f"- `{s['path']}` 耗时 {s['elapsed_ms']} ms {verdict} — 阶段={pt or '未知'}")
                evidence.append(s)
            return {"ok": True, "intent": "6d_lag", "answer": "\n".join(lines), "evidence": evidence}
        return {"ok": True, "intent": "6d_lag", "answer": f"会话 `{latest_id}` 未记录到 6D/视觉超过 500 ms 的慢接口。", "evidence": []}

    if re.search("对比|前后|修改参数|变化", q) and len(sessions) >= 2:
        cmp_res = compare_sessions(sessions[1]["session_id"], sessions[0]["session_id"], log_root=log_root)
        d = cmp_res["delta"]
        ans = (
            f"对比 `{cmp_res['session_a']}` → `{cmp_res['session_b']}`：\n"
            f"- 错误数变化：{d['error_count']:+d}\n"
            f"- 告警数变化：{d['warning_count']:+d}\n"
            f"- 故障现场变化：{d['incident_count']:+d}\n"
            f"- 慢接口变化：{d['slow_request_count']:+d}\n"
            f"- RT P99 峰值：{d['rt_p99_max_ms_a']} ms → {d['rt_p99_max_ms_b']} ms"
        )
        return {"ok": True, "intent": "compare", "answer": ans, "evidence": [cmp_res]}

    # Default comprehensive digest
    md = render_diagnosis_markdown(latest)
    return {"ok": True, "intent": "summary", "answer": md[:1800], "evidence": latest["fault_summary"][:5]}


# ── Sanitized Diagnostic Bundle Export (.zip) ─────────────────────────────


def export_sanitized_bundle(
    *,
    session: str = "latest",
    output_path: str | Path | None = None,
    include_mcap: bool = False,
    log_root: str | Path | None = None,
) -> Path:
    """Export a sanitized `.zip` diagnostic bundle with linked safety_events, TCP CSVs, and optional MCAP."""
    sdir = resolve_session_dir(session, log_root=log_root)
    reports = write_session_reports(sdir)
    analysis = _read_json_safe(reports["summary_path"])
    out_p = Path(output_path).expanduser().resolve() if output_path else (sdir.parent / f"diag_bundle_{sdir.name}.zip")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    manifest_files: list[dict[str, Any]] = []
    text_exts = {".log", ".jsonl", ".json", ".md", ".csv", ".txt"}

    def _add_file_sanitized(zf: zipfile.ZipFile, src: Path, arcname: str) -> None:
        if not src.is_file():
            return
        if src.suffix.lower() in text_exts:
            raw_txt = src.read_text(encoding="utf-8", errors="replace")
            if src.suffix.lower() == ".json":
                try:
                    data = json.loads(raw_txt)
                    safe_txt = json.dumps(_sanitize_value(data), ensure_ascii=False, indent=2) + "\n"
                except Exception:
                    safe_txt = sanitize_text(raw_txt, max_len=len(raw_txt) + 64)
            else:
                # Line-by-line redaction preserves full file without truncating large logs
                safe_txt = "\n".join(sanitize_text(ln, max_len=4000) for ln in raw_txt.splitlines()) + "\n"
            blob = safe_txt.encode("utf-8")
            zf.writestr(arcname, blob)
            manifest_files.append({"arcname": arcname, "size_bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()[:16]})
        else:
            zf.write(src, arcname=arcname)
            st = src.stat()
            manifest_files.append({"arcname": arcname, "size_bytes": st.st_size})

    with zipfile.ZipFile(out_p, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(sdir.iterdir()):
            if p.is_file() and not p.name.startswith("."):
                _add_file_sanitized(zf, p, f"{sdir.name}/{p.name}")
        inc_root = sdir / "incidents"
        if inc_root.is_dir():
            for inc_d in sorted(inc_root.iterdir()):
                if not inc_d.is_dir():
                    continue
                for f in sorted(inc_d.iterdir()):
                    if f.is_file():
                        _add_file_sanitized(zf, f, f"{sdir.name}/incidents/{inc_d.name}/{f.name}")

        # Linked external artifacts
        for art in analysis.get("artifacts") or []:
            kind = str(art.get("kind") or "")
            ap = Path(str(art.get("path") or ""))
            if not ap.is_file():
                continue
            if kind == "safety_event":
                _add_file_sanitized(zf, ap, f"linked/safety_events/{ap.name}")
            elif kind == "mcap":
                if include_mcap:
                    zf.write(ap, arcname=f"linked/mcap/{ap.name}")
                    manifest_files.append({"arcname": f"linked/mcap/{ap.name}", "size_bytes": ap.stat().st_size})
                else:
                    # Timeline metadata summary only by default
                    try:
                        from rebot_core.mcap_recorder import MCAPBlackboxReplayer
                        tl = MCAPBlackboxReplayer(recordings_dir=ap.parent).read_timeline(ap.name)
                        blob = json.dumps(tl, ensure_ascii=False, indent=2).encode("utf-8")
                        zf.writestr(f"mcap_summaries/{ap.name}.timeline.json", blob)
                        manifest_files.append({"arcname": f"mcap_summaries/{ap.name}.timeline.json", "size_bytes": len(blob)})
                    except Exception:
                        stub = json.dumps({"file_id": ap.name, "size_bytes": ap.stat().st_size, "note": "timeline_unavailable"}, ensure_ascii=False).encode("utf-8")
                        zf.writestr(f"mcap_summaries/{ap.name}.meta.json", stub)

        manifest = {
            "schema_version": 2,
            "session_id": sdir.name,
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "sanitized": True,
            "include_mcap": bool(include_mcap),
            "files": manifest_files,
        }
        zf.writestr("bundle_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return out_p
