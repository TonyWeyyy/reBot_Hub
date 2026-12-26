"""Closed-loop gripper stroke + SEN0705 tactile verification plugin (v2.0)."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from rebot_contracts import ControlMode, ExecutionMode
from rebot_core import PluginExecutionContext, PluginResult


def run_gripper_tactile_self_check(
    ctx: PluginExecutionContext,
    params: dict[str, Any] | None = None,
) -> PluginResult:
    """Execute open -> half -> near-close -> open check with arrival, latency, torque & SEN0705 diagnostics."""
    p = dict(params or {})
    ee = ctx.profile.primary_robot().end_effector
    open_deg = float(ee.open_deg)
    closed_deg = float(ee.closed_deg)
    span = max(10.0, open_deg - closed_deg)
    half_deg = round(closed_deg + 0.50 * span, 1)
    near_close_deg = round(closed_deg + 0.10 * span, 1)
    err_tol_deg = float(p.get("err_tol_deg", 12.0))
    timeout_s = float(p.get("stage_timeout_s", 2.2))
    dry_run = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN
    is_mock = bool(getattr(ctx.bridge, "mock_sensors", True)) or ctx.bridge.backend_name in ("mock", "mujoco")

    targets = [
        ("全开", open_deg),
        ("半开", half_deg),
        ("近闭合", near_close_deg),
        ("复位全开", open_deg),
    ]

    # Sample baseline tactile noise before moving
    tac_samples_l: list[float] = []
    tac_samples_r: list[float] = []
    tac_online = False
    seqs = set()
    changes = 0
    tf = None
    for _ in range(5):
        tf = ctx.bridge.read_tactile()
        if tf is not None and getattr(tf, "sensor_ok", False):
            tac_online = True
            if hasattr(tf,"seq") and tf.seq not in seqs:
                changes += int(getattr(tf,"raw_changed",True))
                seqs.add(tf.seq)
            tac_samples_l.append(float(tf.left_force_adc))
            tac_samples_r.append(float(tf.right_force_adc))
        if not is_mock:
            time.sleep(0.02)

    left_noise = float(np.std(tac_samples_l)) if tac_samples_l else 0.0
    right_noise = float(np.std(tac_samples_r)) if tac_samples_r else 0.0
    max_idle_force = max(max(tac_samples_l, default=0.0), max(tac_samples_r, default=0.0))

    rates = getattr(getattr(ctx.bridge,"sensor_daemon",None),"tactile_rates",{})
    status = ctx.bridge.get_tactile_guard_status() if hasattr(ctx.bridge,"get_tactile_guard_status") else {}
    from rebot_contracts import v13
    ready = bool(len(seqs)>=3 and v13.ready(tf) and status.get("ok") and status.get("calibration_version")==v13.VERSION
                 and rates.get("pair_hz",0)>=35 and max_idle_force<40 and not status.get("session_id"))
    stages: list[dict[str, Any]] = []
    false_preload = False
    stalled = False
    st0 = ctx.bridge.read_joint_state() or ctx.belief.joint_state

    if dry_run:
        for name, tgt in targets:
            stages.append(
                {
                    "name": name,
                    "target_deg": round(tgt, 1),
                    "actual_deg": round(tgt, 1),
                    "err_deg": 0.0,
                    "latency_ms": 0.0,
                    "peak_torque_nm": 0.0,
                    "ok": True,
                    "dry_run": True,
                }
            )
    else:
        for name, tgt in targets:
            if ctx.cancel_event.is_set():
                break
            t0 = time.monotonic()
            q_hold = list(st0.q_act_rad) if st0 is not None else [0.0] * 6
            ctx.bridge.stream_joint_trajectory(
                [q_hold] * 3,
                gripper_deg=tgt,
                holder="gripper_self_check",
                mode=ControlMode.TRAJ_TRACK,
                max_speed_rad_s=0.25,
                dt_s=0.02,
                dry_run=False,
                cancel_event=ctx.cancel_event,
            )
            peak_tau = 0.0
            actual_deg = tgt
            deadline = t0 + (0.15 if is_mock else timeout_s)
            while time.monotonic() < deadline:
                st = ctx.bridge.read_joint_state()
                if st is not None:
                    actual_deg = float(st.gripper_deg)
                    peak_tau = max(peak_tau, abs(float(getattr(st, "gripper_torque_nm", 0.0) or 0.0)))
                    if abs(actual_deg - tgt) <= err_tol_deg:
                        break
                tf_m = ctx.bridge.read_tactile()
                if tf_m is not None and getattr(tf_m, "sensor_ok", False):
                    if max(float(tf_m.left_force_adc), float(tf_m.right_force_adc)) > max(120.0, max_idle_force + 95.0):
                        false_preload = True
                time.sleep(0.01 if is_mock else 0.03)
            lat_ms = (time.monotonic() - t0) * 1000.0
            err_deg = abs(actual_deg - tgt)
            ok_stage = err_deg <= err_tol_deg and lat_ms <= (timeout_s * 1000.0 + 200.0)
            if not ok_stage and (lat_ms >= timeout_s * 950.0 or peak_tau >= 3.5):
                stalled = True
            stages.append(
                {
                    "name": name,
                    "target_deg": round(tgt, 1),
                    "actual_deg": round(actual_deg, 1),
                    "err_deg": round(err_deg, 1),
                    "latency_ms": round(lat_ms, 1),
                    "peak_torque_nm": round(peak_tau, 2),
                    "ok": bool(ok_stage),
                }
            )

    all_stages_ok = bool(stages) and all(s["ok"] for s in stages)
    tactile_required = bool(ctx.profile.primary_robot().end_effector.tactile_sensor)
    overall_ok = all_stages_ok and (not tactile_required or tac_online or dry_run) and not false_preload

    diag_parts: list[str] = []
    if stalled:
        diag_parts.append("检测到夹爪卡滞或响应超时，请检查夹爪导轨/连杆阻尼及 J7 电流上限。")
    elif not all_stages_ok:
        diag_parts.append("存在阶段到位误差超限，建议重新标定夹爪行程开/合零位。")
    if tactile_required and not tac_online and not dry_run:
        diag_parts.append("SEN0705 触觉传感器离线，请检查 RS485/USB-CH343 接线。")
    if false_preload:
        diag_parts.append("空程开合过程中检测到触觉误触发，建议执行 6 步触觉归零与基线标定。")
    if not diag_parts:
        diag_parts.append("夹爪行程、到位误差、力矩与 SEN0705 空载噪声均正常。")

    summary = (
        f"夹爪与触觉自检{'通过' if overall_ok else '发现异常'}："
        f"行程 {len(stages)} 段（全开 {open_deg:.0f}° / 半开 {half_deg:.0f}° / 近合 {near_close_deg:.0f}°），"
        f"触觉{'在线' if tac_online else '离线'}（左噪 {left_noise:.1f} / 右噪 {right_noise:.1f} ADC）。"
    )
    return PluginResult(
        ok=overall_ok,
        summary=summary,
        error="" if overall_ok else ("gripper_stall" if stalled else "gripper_check_warning"),
        data={
            "ok": overall_ok,
            "stages": stages,
            "tactile_check": {
                "sensor_ok": tac_online,
                "stepless_ready":ready,"sampling":rates,"unique_polls":len(seqs),"changed":changes,
                "vibration_rms_adc":float(np.std(np.diff(np.add(tac_samples_l,tac_samples_r)))) if len(seqs)>1 else None,
                "left_noise_adc": round(left_noise, 2),
                "right_noise_adc": round(right_noise, 2),
                "false_preload": false_preload,
            },
            "summary_zh": summary,
            "diagnosis_zh": " ".join(diag_parts),
        },
    )
