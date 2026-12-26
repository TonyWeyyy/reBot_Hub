"""Run-scoped, read-only diagnostics. Never infer sensor events from missing data."""
from __future__ import annotations

import json
from collections import Counter, deque

ADVICE = {
    "camera_open_failed": "核对相机序列号、USB 带宽和设备占用，再检查深度流。",
    "grasp_plan_empty": "复查目标掩码、深度有效比例和候选拒绝原因。",
    "ik_unreachable": "检查关节余量和预抓、抓取、撤离三个姿态的逆解。",
    "pick_contact_unconfirmed": "对照闭合开度、触觉基线和目标宽度，确认是否实际接触。",
    "pick_object_slipped": "检查撤回阶段左右指垫载荷和目标滑移记录，复核后再抓取。",
    "pick_tactile_aborted": "核对触觉帧时戳、过压与传感器健康状态。",
    "v13_contact_lost": "对照接触丢失前后的左右载荷、夹爪开度和运动速度。",
    "watchdog_tripped": "检查控制命令间隔、上位机负载和反馈延迟，确认保持状态。",
    "stale_grasp": "目标已变化，请重新检测并预演。",
    "camera_unavailable": "先恢复相机反馈，再重新检测目标。",
    "estop_or_m6_latched": "请现场核实保护来源，排除故障后再由本机处理。",
}
EVIDENCE = ("target_label", "algorithm_used", "close_reason", "tactile_diag", "final_gripper_deg",
            "age_ms", "timeout_ms", "elapsed_ms", "ik_pos_err_mm", "depth_valid_fraction",
            "grasp_pos_m", "error", "plugin_id", "holder", "prev_mode")


def events(lines):
    for line in lines:
        try:
            record = json.loads(line)
        except (ValueError, TypeError):
            continue
        if isinstance(record, dict) and isinstance(record.get("event"), str):
            yield record


def evidence(record):
    data = record.get("data") or {}
    code = record["event"]
    reason = str(data.get("error", ""))
    return {"ts": record.get("ts"), "run_id": data.get("run_id"), "event": code,
            "next": ADVICE.get(code) or ADVICE.get(reason),
            "metrics": {k: data[k] for k in EVIDENCE if k in data}}


def run_diagnosis(snapshot, lines):
    run_id = snapshot.get("run_id")
    selected = deque(maxlen=12)
    advice = []
    for record in events(lines):
        if not run_id or (record.get("data") or {}).get("run_id") != run_id:
            continue
        if record["event"] in ADVICE or record["event"] in ("grasp_planned", "plugin_failed", "plugin_exception"):
            selected.append(evidence(record))
    for item in selected:
        if item["next"]:
            advice.append(f'{item["event"]} · {item["next"]}')
    for node in snapshot.get("nodes", {}).values():
        if node.get("status") == "failed" and node.get("error") in ADVICE:
            advice.append(ADVICE[node["error"]])
    return list(dict.fromkeys(advice)), list(selected)


def summarize(path):
    counts, cases = Counter(), []
    with path.open(encoding="utf-8", errors="replace") as f:
        for row in events(f):
            code = row["event"]
            counts[code] += 1
            if code in ADVICE or code in ("pick_succeeded", "plugin_failed", "plugin_exception"):
                cases.append(evidence(row))
    return {"session": path.parent.name, "counts": dict(counts), "events": cases}


# Re-export unified v2 diagnosis engine helpers (pure stdlib, read-only)
from .diagnosis_engine import (  # noqa: E402,F401
    DIAG_ADVICE,
    analyze_session,
    answer_diagnostic_question,
    compare_sessions,
    export_sanitized_bundle,
    find_recurring_issues,
    list_incidents,
    load_incident_detail,
    query_events,
    query_operations,
    render_diagnosis_markdown,
    trace_operation,
    write_session_reports,
)
