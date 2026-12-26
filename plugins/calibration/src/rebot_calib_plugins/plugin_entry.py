"""Registry adapter exposing calibration plugins (Doctor, MIT Auto-Tuner, Auto Gravity/Friction SysID, Auto Hand-Eye EIH/ETH, Tactile Zero) to PluginRegistry and Agent Chat."""

from __future__ import annotations

from rebot_contracts.camera_binding import bind_handeye
from rebot_contracts.workspace import RightWall, assembly_gravity_signature, gravity_digest

from datetime import datetime, timezone
import math
import threading
import time
from typing import Any, Literal

import numpy as np
import pinocchio as pin
import yaml
from rebot_contracts import (
    HARD_MAX_FRICTION_COULOMB_NM,
    HARD_MAX_FRICTION_VISCOUS_NMS,
    HARD_MAX_GRAVITY_BIAS_NM,
    HARD_MAX_GRAVITY_TAU_NM,
    HARD_MAX_PAYLOAD_DELTA_INERTIAL,
    ControlMode,
    ExecutionMode,
    PluginArchetype,
    PluginManifest,
    PluginRuntimeSpec,
    RiskTier,
    get_assets_root,
    resolve_asset_path,
    save_profile_snapshot,
)
from rebot_core import CallablePlugin, PluginExecutionContext, PluginRegistry, PluginResult

from .doctor import run_doctor
from .dynamic_preview import excitation_quality, replay as replay_dynamic
from rebot_rt_daemon.dynamic_tracking import TrackingAbort, tracking_config
from .gravity_friction_sysid import (
    HOVER_TEST_DEFAULT_POSES,
    build_gravity_excitation_keyframes,
    compute_applied_gravity_bias,
    compute_applied_gravity_scale,
    compute_applied_payload_delta,
    compute_applied_static_base,
    compute_applied_static_delta,
    fit_gravity_and_friction,
    save_deferred_dynamics_snapshot,
    select_trim_probe_poses,
    validate_hover_poses,
)
from .two_stage_sysid import (
    build_static_safe_tour,
    cpqr_select_base_columns,
    export_param_id_npz,
    generate_fourier_excitation_trajectories,
    run_two_stage_dynamic_identification,
)
from .gravity_safety import calibration_segment_safe, prepare_gravity_motion, plan_leg, schedule_preview
from .two_stage_sysid import MuJoCoSelfCollisionChecker
from rebot_contracts.gravity_commissioning import (
    GRAVITY_RUNTIME_FIELDS, gravity_options, gravity_release, invalidate_gravity_release, read_record, report_digest,
)
from .handeye_eih import (
    detect_aruco_marker_pose,
    solve_handeye_eih_axxb,
    solve_handeye_eth_axxb,
    solve_handeye_rigid,
)
from .mit_gain_autotuner import MITGainAutoTuner
from .tactile_calib import calibrate_tactile_thresholds

# Safe conservative B601-RS joint envelopes for autonomous calibration sweeps (well inside URDF limits)
_SAFE_Q_MIN = np.array([-1.60, 0.05, 0.05, -1.20, -1.20, -2.20], dtype=np.float64)
_SAFE_Q_MAX = np.array([1.60, 1.55, 1.55, 1.20, 1.20, 2.20], dtype=np.float64)


def _clamp_safe_q(q: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(q, dtype=np.float64).reshape(6), _SAFE_Q_MIN, _SAFE_Q_MAX)


def _smooth_interp(q_start: np.ndarray, q_goal: np.ndarray, steps: int = 24) -> list[list[float]]:
    out: list[list[float]] = []
    n = max(2, int(steps))
    for i in range(1, n + 1):
        u = i / float(n)
        s = u * u * (3.0 - 2.0 * u)
        q = (1.0 - s) * q_start + s * q_goal
        out.append([round(float(v), 5) for v in q])
    return out


def _build_pinocchio_model(robot_cfg: Any) -> Any:
    from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel

    urdf_path = resolve_asset_path(str(robot_cfg.assets.urdf))
    return PinocchioDynamicsModel(
        urdf_path,
        tcp_frame=robot_cfg.assets.tcp_frame,
        joint_offset_rad=list(robot_cfg.joint_offset_rad),
        extra_payload_mass_kg=float(robot_cfg.mit_v15.gravity_payload_mass_kg),
        extra_payload_com_link6_m=list(robot_cfg.mit_v15.gravity_payload_com_link6_m),
        asset_hash=str(getattr(robot_cfg.assets, "compiled_hash", "") or ""),
    )


def _check_real_hw_ready(ctx: PluginExecutionContext, action_label: str) -> PluginResult | None:
    """Verify safety latches and motor enable status before autonomous real-hardware motion."""
    safety = ctx.bridge.get_safety_status()
    if safety.estop_latched:
        return PluginResult(
            ok=False,
            summary=f"急停已锁存，已中止{action_label}",
            error="estop_latched",
        )
    if safety.m6_fault_latched:
        return PluginResult(
            ok=False,
            summary=f"M6 保护故障锁存 ({safety.m6_reason})，请先清除故障后再执行{action_label}",
            error="m6_fault_latched",
        )
    if ctx.bridge.backend_name == "real" and not safety.motors_enabled:
        return PluginResult(
            ok=False,
            summary=f"48V 实机电机尚未使能：请先点击左侧安全栏「使能」让机械臂进入重力保位，再执行{action_label}",
            error="motors_not_enabled",
        )
    return None


def _run_doctor_plugin(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    from .doctor import format_doctor_report_zh

    rep = run_doctor(probe_mit=bool(params.get("probe_mit", False)), bridge=ctx.bridge)
    counts = rep.summary_counts
    return PluginResult(
        ok=not rep.has_failures,
        summary=f"体检完成：通过 {counts.get('OK', 0)} 项 · 告警 {counts.get('WARN', 0)} 项 · 失败 {counts.get('FAIL', 0)} 项",
        data={
            "counts": counts,
            "items": [
                {"name": it.name, "status": it.status, "detail": it.detail, "hint": it.hint}
                for it in rep.items
            ],
            "items_zh": format_doctor_report_zh(rep),
        },
    )


def _run_autotuner_plugin(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    from rebot_rt_daemon.backends import MockArmBackend, MuJoCoArmBackend
    from rebot_urdf_studio import build_and_sync_profile

    style = str(params.get("style", "precision_grasp"))
    if style not in ("soft_teleop", "precision_grasp", "fast_servo"):
        style = "precision_grasp"
    step_deg = float(params.get("step_deg", params.get("step_amp_deg", 2.5)))
    apply_immediately = bool(params.get("apply_immediately", False))
    raw_backend = str(params.get("backend") or "").strip().lower()
    if raw_backend in ("", "auto", "real"):
        # Always run closed-loop step excitation safely inside MuJoCo digital twin
        backend_name = "mujoco"
    else:
        backend_name = raw_backend

    target_profile = ctx.profile if apply_immediately else ctx.profile.model_copy(deep=True)
    try:
        if backend_name == "mujoco":
            built = build_and_sync_profile(target_profile, save_snapshot=False)
            backend = MuJoCoArmBackend(built.mjcf_path, q_init=target_profile.primary_robot().home_joints_rad)
        elif backend_name == "mock":
            backend = MockArmBackend(q_init=target_profile.primary_robot().home_joints_rad)
        else:
            return PluginResult(ok=False, summary="独立自整定缺少 RT 整机保护，已强制限制为 MuJoCo/mock 后端", error="right_wall_unprotected")

        tuner = MITGainAutoTuner(target_profile, backend)
        rep = tuner.run(style=style, step_deg=step_deg)  # type: ignore[arg-type]
    except Exception as exc:
        return PluginResult(ok=False, summary=f"MIT 自整定运行失败: {exc}", error=str(exc))

    applied = False
    if rep.accepted and apply_immediately:
        try:
            ctx.bridge.set_mit_gains(rep.kp_after, rep.kd_near_after, rep.kd_far_after)
            applied = True
        except Exception:
            applied = False
        try:
            ctx.persist_profile()
        except Exception:
            pass

    comparison_rows: list[dict[str, Any]] = []
    for i in range(6):
        vm = rep.verify_metrics[i] if i < len(rep.verify_metrics) else None
        sn = rep.sysid_near[i] if i < len(rep.sysid_near) else None
        comparison_rows.append(
            {
                "joint": f"J{i + 1}",
                "kp_before": round(float(rep.kp_before[i]), 2),
                "kp_after": round(float(rep.kp_after[i]), 2),
                "kd_near_before": round(float(rep.kd_near_before[i]), 2),
                "kd_near_after": round(float(rep.kd_near_after[i]), 2),
                "kd_far_before": round(float(rep.kd_far_before[i]), 2),
                "kd_far_after": round(float(rep.kd_far_after[i]), 2),
                "delay_ms": round(float(sn.delay_ms), 1) if sn else 0.0,
                "overshoot_pct": round(float(vm.overshoot_pct), 1) if vm else 0.0,
                "zeta": round(float(vm.zeta), 2) if vm else 0.0,
                "steady_err_deg": round(float(vm.steady_err_deg), 2) if vm else 0.0,
                "r2": round(float(vm.r2), 3) if vm else 0.0,
            }
        )
    summary_metrics = {
        "max_overshoot_pct": round(max((r["overshoot_pct"] for r in comparison_rows), default=0.0), 1),
        "min_zeta": round(min((r["zeta"] for r in comparison_rows), default=0.0), 2),
        "max_steady_err_deg": round(max((r["steady_err_deg"] for r in comparison_rows), default=0.0), 2),
        "mean_r2": round(sum(r["r2"] for r in comparison_rows) / max(1, len(comparison_rows)), 3),
    }
    style_zh = {"soft_teleop": "轻柔遥操", "precision_grasp": "精准抓取", "fast_servo": "高速伺服"}.get(style, style)
    return PluginResult(
        ok=rep.accepted,
        summary=(
            f"MIT 自动整定（{style_zh} · {backend_name}）："
            + (
                f"验证通过（最大超调 {summary_metrics['max_overshoot_pct']}%, 最小阻尼比 ζ={summary_metrics['min_zeta']}, 平均 R²={summary_metrics['mean_r2']}）"
                + (" · 已应用生效" if applied else " · 待确认应用")
                if rep.accepted
                else f"已自动回滚：{rep.rollback_reason}"
            )
        ),
        data={
            "style": style,
            "backend_used": backend_name,
            "accepted": rep.accepted,
            "applied": applied,
            "rolled_back": rep.rolled_back,
            "rollback_reason": rep.rollback_reason,
            "kp_before": [round(float(x), 3) for x in rep.kp_before],
            "kp_after": [round(float(x), 3) for x in rep.kp_after],
            "kd_near_before": [round(float(x), 3) for x in rep.kd_near_before],
            "kd_near_after": [round(float(x), 3) for x in rep.kd_near_after],
            "kd_far_before": [round(float(x), 3) for x in rep.kd_far_before],
            "kd_far_after": [round(float(x), 3) for x in rep.kd_far_after],
            "comparison_rows": comparison_rows,
            "summary_metrics": summary_metrics,
            "snapshot_path": str(rep.snapshot_path) if rep.snapshot_path else "",
        },
        error="" if rep.accepted else rep.rollback_reason,
    )


def _apply_gravity(ctx, config, stale, verified_digest=None, expected_safety_epoch=None):
    kwargs = {k: getattr(config, k) for k in GRAVITY_RUNTIME_FIELDS}
    kwargs["gravity_stale"] = stale
    if verified_digest is not None:
        kwargs["gravity_verified_digest"] = verified_digest
    if expected_safety_epoch is not None:
        kwargs["expected_safety_epoch"] = expected_safety_epoch
    result = ctx.bridge.set_gravity_scale(**kwargs)
    if not result.get("ok"):
        raise RuntimeError(str(result.get("error") or "RT 拒绝重力模型"))


def _gravity_runtime_snapshot(ctx):
    snap = ctx.bridge.get_calibration_runtime()
    if (not snap.get("ok") or not isinstance(snap.get("gravity"), dict)
            or any(k not in snap["gravity"] for k in GRAVITY_RUNTIME_FIELDS)
            or any(len(snap.get(k, [])) != 6 or not np.isfinite(snap[k]).all()
                   for k in ("kp", "kd_near", "kd_far"))
            or type(snap.get("gravity_stale")) is not bool):
        raise RuntimeError("无法读取实时重力参数和增益，禁止启动标定")
    return snap


def _read_joint_state_retry(bridge, attempts: int = 3, sleep_s: float = 0.004):
    """Retry transient None from SHM seqlock preemption without masking faults."""
    st = None
    for i in range(max(1, int(attempts))):
        st = bridge.read_joint_state()
        if st is not None:
            return st
        if i + 1 < attempts and sleep_s > 0.0:
            time.sleep(sleep_s)
    return None


def _measured_state(ctx):
    prepared = getattr(ctx, "prepared_gravity_plan", None) or {}
    epoch = prepared.get("fault_epoch")
    if epoch is not None and ctx.bridge.get_safety_status().safety_fault_epoch != epoch:
        raise RuntimeError("标定期间保护状态已变化，禁止续跑")
    st = _read_joint_state_retry(ctx.bridge)
    if (st is None or not st.motors_enabled or st.m6_fault_latched or st.estop_latched
            or not 0 <= time.monotonic_ns() - st.monotonic_ns <= 100_000_000):
        raise RuntimeError("关节反馈不可用或已触发保护")
    if not np.isfinite([*st.q_act_rad, st.gripper_deg]).all():
        raise RuntimeError("实测关节或夹爪反馈无效")
    return st


def _gravity_epoch(ctx):
    return (getattr(ctx, "prepared_gravity_plan", None) or {}).get("fault_epoch")


def _measured(ctx, fallback):
    if ctx.bridge.backend_name != "real":
        return np.asarray(fallback)
    return np.asarray(_measured_state(ctx).q_act_rad, dtype=float)


def _gravity_failure(ctx, visit, result=None):
    status = ctx.bridge.get_safety_status()
    preview = (result or {}).get("stop_preview")
    detail = (result or {}).get("safety") or ({"reason": "right_wall_stop", "details": preview} if preview else None) or {
        "reason": status.estop_source or status.m6_reason,
        "details": status.right_guard_details,
    }
    return {"visit": visit, "safety": detail, "motion_error": (result or {}).get("error", "")}


def _run_auto_gravity_friction_plugin(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    if ctx.bridge.backend_name != "real" or ctx.execution_mode == ExecutionMode.REAL_DRY_RUN:
        return _collect_gravity(ctx, params)
    if ctx.execution_mode not in (ExecutionMode.REAL_AUTO, ExecutionMode.REAL_STEP):
        return PluginResult(ok=False, summary="真机重力标定需要真机执行模式", error="invalid_execution_mode")
    try:
        gravity_options(params)
    except (ValueError, TypeError, OverflowError) as exc:
        return PluginResult(ok=False, summary=str(exc), error="invalid_options")
    if ctx.prepared_gravity_plan is None:
        ctx.prepared_gravity_plan = _prepare_gravity_graph(ctx, params)
    robot = ctx.profile.primary_robot()
    cfg = robot.mit_v15.model_copy(deep=True)
    status = robot.calibration_status.model_copy(deep=True)
    runtime = _gravity_runtime_snapshot(ctx)
    runtime_cfg = cfg.model_copy(update=runtime["gravity"], deep=True)
    save_profile_snapshot(ctx.profile, tag="before_real_gravity_validation")
    ctx.gravity_runtime_snapshot = runtime
    committed = False
    staged = None
    failure_reason = "calibration_failed"
    try:
        result = _collect_gravity(ctx, params)
        if not result.ok:
            failure_reason = result.error or "collection_failed"
            return result
        verification = _run_gravity_comp_test_plugin(ctx, {
            "test_poses_rad": result.data["validation_poses"],
            "_planned_legs": ctx.prepared_gravity_plan["plan"]["validation_legs"],
        })
        if not verification.ok or ctx.cancel_event.is_set():
            ver_err = str(getattr(verification, "error", "") or "")
            if (
                ver_err in ("safety_aborted", "estop_or_m6_latched", "safety_epoch_changed", "watchdog_tripped", "unsafe_measured_path")
                or ver_err.startswith("right_wall")
            ):
                failure_reason = ver_err
            else:
                failure_reason = "hover_validation_failed"
            return PluginResult(ok=False, summary="重力候选参数未通过悬停验证，回滚",
                                error="hover_validation_failed", data=verification.data)
        _measured(ctx, None)
        sig = assembly_gravity_signature(robot)
        if sig != result.data["wall_signature"]:
            raise RuntimeError("装配参数已变化")
        folder = get_assets_root() / "calibrations" / robot.robot_id
        verified_snapshot = save_deferred_dynamics_snapshot(ctx.gravity_fit_artifact, folder)
        latest = folder / "dynamics_latest.yaml"
        staged = latest.with_suffix(".tmp")
        staged.write_bytes(verified_snapshot.read_bytes())
        verified_dig = gravity_digest(sig, robot.mit_v15)
        robot.calibration_status.gravity_verified_digest = verified_dig
        robot.calibration_status.gravity_stale = False
        _apply_gravity(ctx, robot.mit_v15, False, verified_digest=verified_dig,
                       expected_safety_epoch=_gravity_epoch(ctx))
        _measured(ctx, None)
        if not ctx.persist_profile():
            try:
                staged.unlink(missing_ok=True)
            except OSError:
                pass
            raise RuntimeError("重力参数未保存")
        try:
            _measured(ctx, None)
            staged.replace(latest)
        except Exception:
            robot.mit_v15 = cfg
            robot.calibration_status = status
            if not ctx.persist_profile():
                ctx.bridge.trigger_estop("gravity_profile_rollback_failed")
            staged.unlink(missing_ok=True)
            raise
        committed = True
        result.data.update(profile_persisted=True, hover_validation=verification.data,
                           snapshot_path=str(verified_snapshot),
                           static_npz_path=str(folder / f"{robot.robot_id}_static_robust_wls.npz")
                           if ctx.gravity_fit_artifact.deferred_static_result is not None else "")
        prepared = ctx.prepared_gravity_plan
        result.data["motion_archive"] = _archive_motion(
            ctx, "gravity", sig, verification=verification.data,
            **{key: prepared.get(key) for key in ("start", "count", "speed", "ready_legs", "plan")})
        result.summary += "，已通过悬停验证并保存"
        return result
    except RuntimeError as exc:
        try:
            safety = ctx.bridge.get_safety_status()
        except Exception:
            raise exc
        if safety.estop_latched or safety.m6_fault_latched:
            return PluginResult(ok=False, summary="安全保护触发，重力标定已中止",
                                error="safety_aborted", data=_gravity_failure(ctx, ctx.gravity_visit_index))
        raise
    finally:
        ctx.gravity_fit_artifact = None
        ctx.gravity_runtime_snapshot = None
        if not committed:
            if staged is not None:
                try:
                    staged.unlink(missing_ok=True)
                except OSError:
                    pass
            robot.mit_v15 = cfg
            robot.calibration_status = status
            try:
                _apply_gravity(
                    ctx,
                    runtime_cfg,
                    runtime["gravity_stale"],
                    verified_digest=runtime.get("gravity_verified_digest", "") if not runtime["gravity_stale"] else "",
                )
            except Exception:
                robot.calibration_status.gravity_stale = True
                ctx.bridge.trigger_estop("gravity_rollback_failed")
                raise
            finally:
                _quality_only_failures = {"incomplete_trim_probes", "preliminary_fit_failed", "hover_validation_failed"}
                preserve_release = failure_reason in ("cancelled", "motors_not_enabled")
                if not preserve_release and failure_reason in _quality_only_failures:
                    try:
                        sf_fin = ctx.bridge.get_safety_status()
                        ep_fin = _gravity_epoch(ctx)
                        preserve_release = bool(
                            not sf_fin.estop_latched
                            and not sf_fin.m6_fault_latched
                            and not getattr(sf_fin, "watchdog_tripped", False)
                            and (ep_fin is None or sf_fin.safety_fault_epoch == ep_fin)
                        )
                    except Exception:
                        preserve_release = False
                if not preserve_release:
                    try:
                        invalidate_gravity_release(robot, assembly_gravity_signature(robot), None, failure_reason)
                    except Exception:
                        ctx.bridge.trigger_estop("gravity_release_invalidation_failed")
                        raise


def _prepare_gravity_graph(ctx, params, *, move_ready=False, ready_speed=.28):
    """Prepare before the first graph node, without sending motor commands."""
    robot = ctx.profile.primary_robot()
    count, speed = gravity_options(params)
    sig = assembly_gravity_signature(robot)
    safety = ctx.bridge.get_safety_status()
    if safety.estop_latched or safety.m6_fault_latched:
        raise ValueError("保护已锁定，禁止启动标定")
    _gravity_runtime_snapshot(ctx)
    st = _measured_state(ctx)
    start = np.asarray(st.q_act_rad, float)
    dyn = _build_pinocchio_model(robot)
    ready_legs = []
    ready_checker = None
    if move_ready:
        checker = MuJoCoSelfCollisionChecker(dyn, robot.assets.mjcf, safety_cfg=robot.safety_shield, for_runtime=True)
        ready_checker = checker
        ready_legs = plan_leg(None, checker, start, robot.home_joints_rad, max(.05, min(ready_speed, .28)),
                              allow_start_at_limit=True)
        start = np.asarray(robot.home_joints_rad, float)
    elif np.max(np.abs(start - np.asarray(robot.home_joints_rad, float))) > .04:
        raise ValueError("独立标定须从默认就绪位开始，请先通过就绪节点预检")
    actual_start = start.copy()
    start = np.asarray(robot.home_joints_rad, float)
    plan = prepare_gravity_motion(dyn, robot, None, start, num_poses=count, speed=speed)
    if not move_ready and not np.allclose(actual_start, start):
        first = plan["visits"][0]
        leg = first["transit"][0] if first["transit"] else {"q": first["target_q"], "speed": first["target_speed"]}
        checker = MuJoCoSelfCollisionChecker(dyn, robot.assets.mjcf, safety_cfg=robot.safety_shield)
        plan_leg(None, checker, actual_start, leg["q"], leg["speed"], allow_via=False,
                 allow_start_at_limit=True)
    if ctx.bridge.get_safety_status().safety_fault_epoch != safety.safety_fault_epoch:
        raise ValueError("预检期间保护状态已变化，请重新启动标定")
    return {"plan": plan, "count": count, "speed": speed, "signature": sig,
            "ready_legs": ready_legs, "ready_checker": ready_checker, "start": start.tolist(),
            "fault_epoch": safety.safety_fault_epoch}


def _archive_motion(ctx, stage, signature, **record):
    """Keep the accepted profile intact even if the separate evidence disk fills up."""
    import json
    def convert(obj):
        if isinstance(obj, (np.ndarray, np.generic)):
            return obj.tolist()
        if hasattr(obj, "model_dump"):
            return obj.model_dump(mode="json")
        raise TypeError(type(obj).__name__)

    try:
        robot = ctx.profile.primary_robot()
        folder = get_assets_root() / "calibrations" / robot.robot_id / "motion_history"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{time.time_ns()}_{stage}.json"
        payload = json.dumps(dict(stage=stage, signature=signature, assembly=robot.assets.compiled_hash,
                                  **record), default=convert, ensure_ascii=False, allow_nan=False)
        staged = target.with_suffix(".tmp")
        staged.write_text(payload, encoding="utf8")
        staged.replace(target)
        return str(target)
    except Exception as exc:
        ctx.log_fn("warning", f"标定轨迹归档失败，请保留原测量文件 {exc}")
        return ""


def _collect_gravity(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Autonomous bidirectional FK+MuJoCo-verified Stage-1 SysID (CPQR static_base_v2 + low-Kp + tau_ff anchor)."""
    robot = ctx.profile.primary_robot()
    dry_run = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN
    max_speed = min(float(params.get("max_speed_rad_s", 0.30)), 0.40)
    preset = str(params.get("preset", "") or "").lower()
    preset_poses = {"quick": 20, "standard": 40, "thorough": 80}.get(preset, 40)
    num_poses = int(np.clip(int(params.get("num_poses", preset_poses)), 6, 100))
    bidirectional = bool(params.get("bidirectional", True))
    use_low_kp = bool(params.get("use_low_kp_collect", True))
    mjcf_path = getattr(getattr(robot, "assets", None), "mjcf", None)

    st0 = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    q_start = np.asarray(st0.q_act_rad, dtype=np.float64)

    dyn = _build_pinocchio_model(robot)
    wall = RightWall.from_robot(robot)
    if ctx.bridge.backend_name == "real":
        if not dry_run:
            st0 = _measured_state(ctx)
            q_start = np.asarray(st0.q_act_rad, dtype=float)
        prepared = ctx.prepared_gravity_plan
        if prepared is None:
            count, cap = gravity_options(params)
            prepared = {"plan": prepare_gravity_motion(dyn, robot, None, q_start,
                        num_poses=count, bidirectional=True, speed=cap),
                        "count": count, "speed": cap, "signature": wall.signature}
            ctx.prepared_gravity_plan = prepared
        count, cap = gravity_options(params)
        max_speed = cap
        if (prepared["count"] != count or prepared["speed"] != cap
                or prepared["signature"] != wall.signature):
            return PluginResult(ok=False, summary="标定计划已变化，请重新预检", error="plan_changed")
        plan = prepared["plan"]
        keyframes, excite_diag, visits = plan["keyframes"], plan["diag"], plan["visits"]
        probe_plan, validation_poses = plan["probes"], plan["validation"]
        unique_kf = [np.asarray(v["target_q"], float) for v in visits if v["direction"] == 1]
        full_preview = schedule_preview(q_start, plan)
    else:
        keyframes, excite_diag = build_static_safe_tour(
            dyn,
            wall_margin_m=wall.margin,
            mjcf_path=mjcf_path,
            num_poses=num_poses,
            safety_cfg=robot.safety_shield,
            bidirectional=bidirectional,
        )
        visits = list(excite_diag.get("visits") or [])
        if not visits:
            visits = [
                {"pose_id": i, "direction": 1, "pre_q": None, "post_q": None, "target_q": k.tolist()}
                for i, k in enumerate(keyframes)
            ]
        unique_kf = [
            np.asarray(v["target_q"], dtype=np.float64) for v in visits if int(v.get("direction", 1)) == 1
        ] or list(keyframes)
        probe_plan = select_trim_probe_poses(dyn, unique_kf, safety_cfg=robot.safety_shield, num_probes=6, wall=wall)

        if ctx.bridge.backend_name == "real" and not dry_run:
            st0 = _measured_state(ctx)
            q_start = np.asarray(st0.q_act_rad, dtype=float)
        full_preview: list[list[float]] = []
        prev_q = q_start
        for v in visits:
            if "via_q" in v:
                via = np.asarray(v["via_q"])
                full_preview.extend(_smooth_interp(prev_q, via, steps=12))
                prev_q = via
            if v.get("pre_q") is not None:
                pq = np.asarray(v["pre_q"], dtype=np.float64)
                full_preview.extend(_smooth_interp(prev_q, pq, steps=10))
                prev_q = pq
            tq = np.asarray(v["target_q"], dtype=np.float64)
            full_preview.extend(_smooth_interp(prev_q, tq, steps=14))
            prev_q = tq

        wall.require_path(q_start, full_preview)
        for pr in probe_plan:
            for sign, key in ((1, "pre_q_plus"), (-1, "pre_q_minus")):
                over = np.array(pr["q_rad"], float)
                over[1:5] += sign*.015
                wall.require_path(prev_q, [pr[key], over, pr["q_rad"]])
                prev_q = np.asarray(pr["q_rad"])
        validation_poses = []
        if ctx.bridge.backend_name == "real":
            # Hold out three J2/J3/J4 configurations from both fitting and trim.
            used = unique_kf + [np.asarray(pr["q_rad"]) for pr in probe_plan]
            for _, base in HOVER_TEST_DEFAULT_POSES:
                for sign in (1, -1):
                    q = np.asarray(base) + sign*np.array([0.,.045,-.03,.035,0.,0.])
                    if any(np.linalg.norm(q[1:5] - old[1:5]) < .035 for old in used):
                        continue
                    try:
                        _, target = validate_hover_poses(dyn, [("验证",q)], safety_cfg=robot.safety_shield)[0]
                    except ValueError:
                        continue
                    if np.allclose(q, target) and wall.segment_safe(prev_q, target):
                        validation_poses.append(target.tolist())
                        prev_q = target
                        break
                if len(validation_poses) == 3:
                    break
            if len(validation_poses) < 3:
                return PluginResult(ok=False, summary="独立验证姿态不足", error="unsafe_validation")
    if dry_run:
        dir_label = "双向往返" if bidirectional else "单向"
        return PluginResult(
            ok=True,
            summary=(
                f"无奇异{dir_label}静态重力/摩擦辨识轨迹已生成影子预演"
                f"（{excite_diag.get('pose_count', len(keyframes))} 个姿态 · {len(visits)} 次停靠 · "
                f"自碰撞检测={'MuJoCo' if excite_diag.get('self_collision_checked') else 'FK包络'} · "
                f"重力秩={excite_diag.get('base_regressor_rank', '-')}/10 · "
                f"基底条件数={excite_diag.get('base_regressor_cond', '-')}）"
            ),
            data={
                "dry_run": True,
                "preset": preset or "standard",
                "pose_count": int(excite_diag.get("pose_count", len(keyframes))),
                "visit_count": len(visits),
                "trim_probe_count": len(probe_plan),
                "bidirectional": bidirectional,
                "keyframes": [k.tolist() for k in keyframes],
                "max_speed_rad_s": max_speed,
                "excitation_diag": excite_diag,
            },
            shadow_trajectory=full_preview,
        )

    blocked = _check_real_hw_ready(ctx, "自动重力/摩擦辨识")
    if blocked is not None:
        return blocked

    # Background telemetry recorder synchronized with dynamic transitions + steady-state pose dwells
    recorded_t: list[float] = []
    recorded_q: list[list[float]] = []
    recorded_dq: list[list[float]] = []
    recorded_tau: list[list[float]] = []
    recorded_tau_cmd: list[list[float]] = []
    recorded_pose_id: list[int] = []
    recorded_approach_sign: list[int] = []
    active_pose_id = [-1]
    active_approach_sign = [0]
    pass_target_q = [np.zeros(6, dtype=np.float64)]
    pass_pose_id = [-1]
    pass_dir = [0]
    rec_lock = threading.Lock()
    rec_stop = threading.Event()
    is_real_hw = ctx.bridge.backend_name == "real"
    sample_dt_s = 0.02 if is_real_hw else 0.005

    def _sampler_loop() -> None:
        last_stamp = 0
        q_prev_s: np.ndarray | None = None
        while not rec_stop.is_set() and not (ctx.cancel_event and ctx.cancel_event.is_set()):
            st = ctx.bridge.read_joint_state()
            if st is not None and (not is_real_hw or (
                st.monotonic_ns > last_stamp and 0 <= time.monotonic_ns() - st.monotonic_ns < 100_000_000
                and st.motors_enabled and not st.estop_latched and not st.m6_fault_latched)):
                last_stamp = st.monotonic_ns
                q_now_s = np.asarray(st.q_act_rad, dtype=np.float64)
                step_delta = float(np.max(np.abs(q_now_s - q_prev_s))) if q_prev_s is not None else 0.0
                q_prev_s = q_now_s
                with rec_lock:
                    pid_cur = int(active_pose_id[0])
                    sgn_cur = int(active_approach_sign[0])
                    pt_id = int(pass_pose_id[0])
                    if is_real_hw and pid_cur >= 0:
                        # Filter by measured pose stability (not RS single-frame velocity noise floor ~0.09-0.22 rad/s)
                        if (np.max(np.abs(q_now_s - unique_kf[pid_cur])) > tol_main
                                or step_delta > 0.004
                                or np.max(np.abs(st.dq_act_rad_s)) > 0.30):
                            pid_cur = -1
                    if not is_real_hw and pid_cur < 0 and pt_id >= 0:
                        pt_q = pass_target_q[0]
                        pt_dir = int(pass_dir[0])
                        q_now = np.asarray(st.q_act_rad, dtype=np.float64)
                        dq_now = np.asarray(st.dq_act_rad_s, dtype=np.float64)
                        if (
                            float(np.max(np.abs(q_now[1:5] - pt_q[1:5]))) <= 0.022
                            and int(np.sum((pt_dir * dq_now[1:5]) >= 0.015)) >= 3
                        ):
                            pid_cur = pt_id
                            sgn_cur = pt_dir
                    recorded_t.append(time.monotonic())
                    recorded_q.append(list(st.q_act_rad))
                    recorded_dq.append(list(st.dq_act_rad_s))
                    recorded_tau.append(list(st.tau_act_nm))
                    recorded_tau_cmd.append(list(getattr(st, "tau_cmd_nm", [0.0] * 6)))
                    recorded_pose_id.append(pid_cur)
                    recorded_approach_sign.append(sgn_cur)
            time.sleep(sample_dt_s)

    orig_kp = [float(m.kp) for m in robot.motors[:6]]
    orig_kd_near = [float(v) for v in robot.mit_v15.gain_sched_kd_near[:6]]
    orig_kd_far = [float(v) for v in robot.mit_v15.gain_sched_kd_far[:6]]
    if is_real_hw:
        runtime = ctx.gravity_runtime_snapshot
        if not runtime:
            return PluginResult(ok=False, summary="缺少实时增益快照", error="missing_runtime_snapshot")
        if not hasattr(ctx.bridge, "set_mit_gains"):
            return PluginResult(ok=False, summary="无法恢复实时增益", error="missing_gain_control")
        orig_kp, orig_kd_near, orig_kd_far = runtime["kp"], runtime["kd_near"], runtime["kd_far"]
    low_kp_applied = False
    apply_low_kp = bool(use_low_kp and (is_real_hw or bool(params.get("low_kp_in_sim", False))))
    tol_main = (0.12 if apply_low_kp else 0.035) if is_real_hw else 0.08
    tol_pre = (0.13 if apply_low_kp else 0.04) if is_real_hw else 0.08

    skipped_visits: list[dict[str, Any]] = []
    live_checker = None
    if is_real_hw:
        live_checker = MuJoCoSelfCollisionChecker(dyn, robot.assets.mjcf, safety_cfg=robot.safety_shield, for_runtime=True)

    def measured_path_ok(start, target):
        return live_checker is None or calibration_segment_safe(live_checker, start, target)

    sampler = threading.Thread(target=_sampler_loop, name="gravity-sysid-sampler", daemon=True)
    sampler.start()
    try:
        if apply_low_kp and hasattr(ctx.bridge, "set_mit_gains"):
            try:
                low_kp_applied = True
                gain_result = ctx.bridge.set_mit_gains(
                    [50.0, 50.0, 50.0, 25.0, 20.0, 15.0],
                    [5.0, 5.0, 5.0, 1.0, 0.8, 0.5],
                    [5.0, 5.0, 5.0, 1.0, 0.8, 0.5],
                )
                if not gain_result.get("ok"):
                    raise RuntimeError("低刚度增益设置失败")
                ctx.log_fn("info", "阶段一采集已切换至低刚度 RS MIT 增益 [50/50/50/25/20/15]（消除高刚度偏置失真）")
                # Allow GainScheduler slew rate (~125 Nm/rad/s) to settle from Kp=216 -> 50 before moving.
                time.sleep(1.4 if is_real_hw else 0.02)
            except Exception:
                if is_real_hw:
                    raise
                low_kp_applied = False

        prev = q_start
        seg_steps = 18 if is_real_hw else 3
        seg_dt_s = 0.02 if is_real_hw else 0.002
        skipped_visits = 0
        max_skipped_visits = max(2, int(len(visits) * 0.05))
        hard_errors = {"cancelled", "estop_or_m6_latched", "safety_epoch_changed", "unsafe_measured_path", "safety_aborted"}

        def _leg_steps(a: np.ndarray, b: np.ndarray, base_steps: int) -> int:
            if not is_real_hw:
                return max(2, base_steps)
            disp = float(np.max(np.abs(np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64))))
            return min(60, max(base_steps, int(np.ceil(disp / 0.035))))

        def _replan_or_stream_leg(
            a_q: np.ndarray,
            b_q: np.ndarray,
            speed_lim: float,
            base_steps: int,
            tol_rad: float,
            *,
            allow_via: bool,
        ) -> dict[str, Any]:
            if measured_path_ok(a_q, b_q):
                seg_pts = _smooth_interp(a_q, b_q, steps=_leg_steps(a_q, b_q, base_steps))
                return ctx.bridge.stream_joint_trajectory(
                    seg_pts,
                    gripper_deg=float(st0.gripper_deg),
                    holder="auto_gravity_sysid",
                    mode=ControlMode.TRAJ_TRACK,
                    max_speed_rad_s=speed_lim,
                    cbf_enabled=False,
                    dt_s=seg_dt_s,
                    dry_run=False,
                    cancel_event=ctx.cancel_event,
                    require_arrival=ctx.bridge.backend_name == "real",
                    wait_for_arrival=is_real_hw,
                    arrival_tol_rad=tol_rad,
                    check_gripper_arrival=False,
                    send_vel_ff=True,
                    validate_stop_preview=is_real_hw,
                    expected_safety_epoch=_gravity_epoch(ctx) if is_real_hw else None,
                )
            if not is_real_hw or live_checker is None:
                return {"ok": False, "error": "unsafe_measured_path"}
            # Try a safe detour from the actual deflected pose before skipping the visit.
            try:
                detour_legs = plan_leg(
                    wall,
                    live_checker,
                    a_q,
                    b_q,
                    speed_lim,
                    allow_via=allow_via,
                    allow_start_at_limit=True,
                )
            except Exception:
                return {"ok": False, "error": "unsafe_measured_path_no_detour"}
            cur_det = a_q
            last_det_res: dict[str, Any] = {"ok": True}
            for dleg in detour_legs:
                dq_to = np.asarray(dleg["q"], dtype=np.float64)
                if not measured_path_ok(cur_det, dq_to):
                    return {"ok": False, "error": "unsafe_measured_path_no_detour"}
                d_pts = _smooth_interp(cur_det, dq_to, steps=_leg_steps(cur_det, dq_to, base_steps))
                last_det_res = ctx.bridge.stream_joint_trajectory(
                    d_pts,
                    gripper_deg=float(st0.gripper_deg),
                    holder="auto_gravity_sysid",
                    mode=ControlMode.TRAJ_TRACK,
                    max_speed_rad_s=float(dleg["speed"]),
                    cbf_enabled=False,
                    dt_s=seg_dt_s,
                    dry_run=False,
                    cancel_event=ctx.cancel_event,
                    require_arrival=True,
                    wait_for_arrival=True,
                    arrival_tol_rad=tol_rad,
                    check_gripper_arrival=False,
                    send_vel_ff=True,
                    validate_stop_preview=True,
                    expected_safety_epoch=_gravity_epoch(ctx),
                )
                if not last_det_res.get("ok", False):
                    return last_det_res
                cur_det = _measured(ctx, dq_to)
            return last_det_res

        for idx, v in enumerate(visits, start=1):
            ctx.gravity_visit_index = idx
            if ctx.cancel_event.is_set():
                return PluginResult(ok=False, summary="自动重力/摩擦辨识已被人工取消", error="cancelled")
            sf = ctx.bridge.get_safety_status()
            if sf.estop_latched or sf.m6_fault_latched:
                return PluginResult(
                    ok=False,
                    summary=f"安全保护触发（E-Stop={sf.estop_latched}, M6={sf.m6_reason}），已中止辨识扫动",
                    error="safety_aborted",
                    data=_gravity_failure(ctx, idx),
                )
            with rec_lock:
                active_pose_id[0] = -1
                active_approach_sign[0] = 0
            dir_sym = "+" if int(v["direction"]) >= 0 else "-"
            if is_real_hw or idx in (1, len(visits)) or idx % 10 == 0:
                ctx.log_fn(
                    "info",
                    f"静力学重力采集 {idx}/{len(visits)} (位姿#{int(v['pose_id']) + 1} · {dir_sym}向 · v≤{max_speed:.2f} rad/s)",
                )

            transit = (v.get("transit", []) if is_real_hw else
                       [{"q": q, "speed": max_speed} for q in (v.get("via_q"), v.get("pre_q")) if q is not None])
            skip_this_visit = False
            for leg in transit:
                waypoint = leg["q"]
                if waypoint is None:
                    continue
                pq = np.asarray(waypoint, dtype=np.float64)
                res_pre: dict[str, Any] = {}
                for attempt in range(2 if is_real_hw else 1):
                    prev = _measured(ctx, prev)
                    res_pre = _replan_or_stream_leg(
                        prev, pq, float(leg["speed"]), max(6, seg_steps - 4) if is_real_hw else 2, tol_pre, allow_via=True
                    )
                    if res_pre.get("ok", False):
                        break
                    err_str = str(res_pre.get("error", "stream_failed"))
                    if err_str in hard_errors or err_str.startswith("right_wall") or err_str == "unsafe_measured_path_no_detour":
                        break
                    if attempt == 0 and is_real_hw:
                        ctx.log_fn("warn", f"停靠 {idx} 预备位首次未到达 ({err_str})，重试 1 次…")
                        time.sleep(0.25)
                if not res_pre.get("ok", False):
                    err_str = str(res_pre.get("error", "stream_failed"))
                    if err_str == "estop_or_m6_latched":
                        return PluginResult(ok=False, summary=f"安全保护触发，已中止停靠 {idx}", error="safety_aborted",
                                            data=_gravity_failure(ctx, idx, res_pre))
                    if is_real_hw and err_str not in hard_errors and not err_str.startswith("right_wall") and skipped_visits < max_skipped_visits:
                        skipped_visits += 1
                        ctx.log_fn("warn", f"停靠 {idx} 预备位未到达 ({err_str})，已安全跳过 ({skipped_visits}/{max_skipped_visits})")
                        skip_this_visit = True
                        break
                    out_err = "unsafe_measured_path" if err_str == "unsafe_measured_path_no_detour" else err_str
                    return PluginResult(ok=False, summary=f"停靠 {idx} 预备位未到达", error=out_err,
                                        data=_gravity_failure(ctx, idx, res_pre))
                prev = _measured(ctx, pq)

            if skip_this_visit:
                continue

            tq = np.asarray(v["target_q"], dtype=np.float64)
            pid_v = int(v["pose_id"])
            sgn_v = int(v["direction"])
            res: dict[str, Any] = {}
            for attempt in range(2 if is_real_hw else 1):
                prev = _measured(ctx, prev)
                tgt_spd = float(v.get("target_speed", min(0.28, max_speed))) if is_real_hw else max_speed
                res = _replan_or_stream_leg(prev, tq, tgt_spd, seg_steps if is_real_hw else 2, tol_main, allow_via=False)
                if res.get("ok", False):
                    break
                err_str = str(res.get("error", "stream_failed"))
                if err_str in hard_errors or err_str.startswith("right_wall") or err_str == "unsafe_measured_path_no_detour":
                    break
                if attempt == 0 and is_real_hw:
                    ctx.log_fn("warn", f"停靠 {idx} 首次未到达 ({err_str})，重试 1 次…")
                    time.sleep(0.25)
            if not res.get("ok", False):
                err_str = str(res.get("error", "stream_failed"))
                if err_str == "estop_or_m6_latched":
                    return PluginResult(ok=False, summary=f"安全保护触发，已中止停靠 {idx}", error="safety_aborted",
                                        data=_gravity_failure(ctx, idx, res))
                if is_real_hw and err_str not in hard_errors and not err_str.startswith("right_wall") and skipped_visits < max_skipped_visits:
                    skipped_visits += 1
                    ctx.log_fn("warn", f"停靠 {idx} 未到达 ({err_str})，已安全跳过 ({skipped_visits}/{max_skipped_visits})")
                    continue
                out_err = "unsafe_measured_path" if err_str == "unsafe_measured_path_no_detour" else err_str
                return PluginResult(ok=False, summary=f"停靠 {idx} 未到达", error=out_err,
                                    data=_gravity_failure(ctx, idx, res))
            prev = _measured(ctx, tq)

            if is_real_hw:
                # Position-window standstill gate (immune to RS encoder single-frame velocity noise 0.05-0.22 rad/s)
                settle_ok = False
                settle_fail_reason = "settle_timeout"
                for settle_attempt in range(2):
                    settle_timeout_s = 3.0 if settle_attempt == 0 else 1.2
                    settle_start = time.monotonic()
                    quiet_since = 0.0
                    q_prev_chk: np.ndarray | None = None
                    q_win_anchor: np.ndarray | None = None
                    while time.monotonic() - settle_start < settle_timeout_s and not ctx.cancel_event.is_set():
                        if _gravity_epoch(ctx) is not None and ctx.bridge.get_safety_status().safety_fault_epoch != _gravity_epoch(ctx):
                            return PluginResult(ok=False, summary="保护状态已变化，禁止续跑",
                                                error="safety_aborted", data=_gravity_failure(ctx, idx))
                        st_chk = _read_joint_state_retry(ctx.bridge)
                        if st_chk is None:
                            sf_chk = ctx.bridge.get_safety_status()
                            if sf_chk.estop_latched or sf_chk.m6_fault_latched:
                                return PluginResult(
                                    ok=False,
                                    summary=(
                                        f"安全保护触发（E-Stop={sf_chk.estop_source or '-'}, "
                                        f"M6={sf_chk.m6_reason or '-'}），已中止停靠 {idx}"
                                    ),
                                    error="safety_aborted",
                                    data=_gravity_failure(ctx, idx),
                                )
                            return PluginResult(
                                ok=False,
                                summary=f"停靠 {idx} 实时状态读取超时（RT 未触发急停，请检查 SHM/总线）",
                                error="feedback_unavailable",
                                data=_gravity_failure(ctx, idx),
                            )
                        if st_chk.estop_latched or st_chk.m6_fault_latched:
                            sf_chk = ctx.bridge.get_safety_status()
                            return PluginResult(
                                ok=False,
                                summary=(
                                    f"安全保护触发（E-Stop={sf_chk.estop_source or '-'}, "
                                    f"M6={sf_chk.m6_reason or '-'}），已中止停靠 {idx}"
                                ),
                                error="safety_aborted",
                                data=_gravity_failure(ctx, idx),
                            )
                        q_now_chk = np.asarray(st_chk.q_act_rad, dtype=np.float64)
                        dq_ok = float(np.max(np.abs(st_chk.dq_act_rad_s))) <= 0.30
                        step_ok = q_prev_chk is not None and float(np.max(np.abs(q_now_chk - q_prev_chk))) <= 0.003
                        win_ok = q_win_anchor is None or float(np.max(np.abs(q_now_chk - q_win_anchor))) <= 0.004
                        q_prev_chk = q_now_chk
                        if dq_ok and step_ok and win_ok:
                            if quiet_since <= 0.0:
                                quiet_since = time.monotonic()
                                q_win_anchor = q_now_chk
                            elif time.monotonic() - quiet_since >= 0.15:
                                settle_ok = True
                                break
                        else:
                            quiet_since = 0.0
                            q_win_anchor = None
                        time.sleep(0.03)
                    if ctx.cancel_event.is_set():
                        break
                    if settle_ok:
                        if np.max(np.abs(_measured(ctx, tq) - tq)) <= tol_main:
                            break
                        settle_ok = False
                        settle_fail_reason = "position_error"
                    if settle_attempt == 0:
                        time.sleep(0.30)
                if not settle_ok:
                    if skipped_visits < max_skipped_visits:
                        skipped_visits += 1
                        ctx.log_fn(
                            "warn",
                            f"停靠 {idx} 稳定等待未通过 ({settle_fail_reason})，已跳过 ({skipped_visits}/{max_skipped_visits})",
                        )
                        continue
                    return PluginResult(
                        ok=False,
                        summary="标定停靠未稳定" if settle_fail_reason == "settle_timeout" else "静止位置超差",
                        error=settle_fail_reason,
                    )
            else:
                time.sleep(0.001)

            with rec_lock:
                active_pose_id[0] = pid_v
                active_approach_sign[0] = sgn_v
            time.sleep(0.45 if is_real_hw else 0.004)
            if is_real_hw:
                sf = ctx.bridge.get_safety_status()
                if sf.estop_latched or sf.m6_fault_latched:
                    return PluginResult(ok=False, summary=f"安全保护触发，已中止停靠 {idx}",
                                        error="safety_aborted", data=_gravity_failure(ctx, idx))
            with rec_lock:
                active_pose_id[0] = -1
                active_approach_sign[0] = 0
    finally:
        rec_stop.set()
        sampler.join(timeout=1.0)
        if low_kp_applied and hasattr(ctx.bridge, "set_mit_gains"):
            try:
                restored = ctx.bridge.set_mit_gains(orig_kp, orig_kd_near, orig_kd_far)
                if not restored.get("ok"):
                    raise RuntimeError("原始 MIT 增益恢复失败")
            except Exception:
                if is_real_hw:
                    ctx.bridge.trigger_estop("gain_restore_failed")
                    raise

    with rec_lock:
        t_arr = np.asarray(recorded_t, dtype=np.float64)
        q_arr = np.asarray(recorded_q, dtype=np.float64)
        dq_arr = np.asarray(recorded_dq, dtype=np.float64)
        tau_arr = np.asarray(recorded_tau, dtype=np.float64)
        pose_id_arr = np.asarray(recorded_pose_id, dtype=np.int64)
        approach_arr = np.asarray(recorded_approach_sign, dtype=np.int64)

    if ctx.cancel_event.is_set():
        return PluginResult(ok=False, summary="取消标定", error="cancelled")
    if is_real_hw:
        _measured(ctx, None)
        missing_cnt = sum(
            1 for v in visits if np.count_nonzero((pose_id_arr == v["pose_id"]) & (approach_arr == v["direction"])) < 10
        )
        if missing_cnt > max_skipped_visits or (len(visits) - missing_cnt) < 20:
            return PluginResult(ok=False, summary=f"实测停靠样本不完整（缺失 {missing_cnt}/{len(visits)}）", error="missing_visits")
        if missing_cnt > 0:
            ctx.log_fn("warn", f"静力学采集完成：共跳过 {missing_cnt}/{len(visits)} 个抖动停靠点，继续进行秩校验与拟合")
    if len(q_arr) < 16:
        return PluginResult(
            ok=False,
            summary=f"采集到的遥测帧不足（仅 {len(q_arr)} 帧），无法拟合重力与摩擦参数",
            error="insufficient_samples",
        )

    q_spread = float(np.max(np.std(q_arr[:, :4], axis=0)))
    if is_real_hw and q_spread < 0.05:
        return PluginResult(
            ok=False,
            summary=f"真机扫动幅度不足 (std={q_spread:.3f} rad < 0.05 rad)，请检查电机使能与限位",
            error="insufficient_motion_spread",
        )

    ddq_arr: np.ndarray | None = None
    if len(t_arr) >= 5:
        t_rel = np.cumsum(np.concatenate([[0.0], np.maximum(np.diff(t_arr), 1e-3)]))
        ddq_arr = np.gradient(dq_arr, t_rel, axis=0)

    tau_g = np.asarray([dyn.gravity(row) for row in q_arr], dtype=np.float64)
    payload_reg = np.asarray([dyn.payload_gravity_regressor(row) for row in q_arr], dtype=np.float64)
    static_reg = np.asarray([dyn.static_gravity_regressor(row) for row in q_arr], dtype=np.float64)
    arm6_static_reg = np.asarray([dyn.arm6_static_gravity_regressor(row) for row in q_arr], dtype=np.float64)

    # On pure mock backend without physical gravity load, synthesize realistic bidirectional sweep torques
    tau_act_diag: np.ndarray | None = None
    tau_cmd_diag: np.ndarray | None = None
    torque_source = "sim_mock_pinocchio"
    if ctx.bridge.backend_name == "mock" or (not is_real_hw and float(np.std(tau_arr)) < 1e-4):
        if float(np.std(q_arr[:, :4])) < 0.25 or int(np.sum(approach_arr < 0)) < 10:
            syn_q, syn_dq, syn_pid, syn_sign = [], [], [], []
            prev_k = q_start
            for v in visits:
                kf = np.asarray(v["target_q"], dtype=np.float64)
                sgn = int(v["direction"])
                pid = int(v["pose_id"])
                for m_i in range(1, 10):
                    u = m_i / 9.0
                    s = u * u * (3.0 - 2.0 * u)
                    ds = (6.0 * u * (1.0 - u)) / 2.0
                    syn_q.append((1.0 - s) * prev_k + s * kf)
                    syn_dq.append(ds * (kf - prev_k))
                    syn_pid.append(-1)
                    syn_sign.append(0)
                for _ in range(6):
                    syn_q.append(kf.copy())
                    syn_dq.append(np.zeros(6, dtype=np.float64))
                    syn_pid.append(pid)
                    syn_sign.append(sgn)
                prev_k = kf
            q_arr = np.asarray(syn_q, dtype=np.float64)
            dq_arr = np.asarray(syn_dq, dtype=np.float64)
            pose_id_arr = np.asarray(syn_pid, dtype=np.int64)
            approach_arr = np.asarray(syn_sign, dtype=np.int64)
            ddq_arr = np.zeros_like(dq_arr)
            q_spread = float(np.max(np.std(q_arr[:, :4], axis=0)))
            tau_g = np.asarray([dyn.gravity(row) for row in q_arr], dtype=np.float64)
            payload_reg = np.asarray([dyn.payload_gravity_regressor(row) for row in q_arr], dtype=np.float64)
            static_reg = np.asarray([dyn.static_gravity_regressor(row) for row in q_arr], dtype=np.float64)
            arm6_static_reg = np.asarray([dyn.arm6_static_gravity_regressor(row) for row in q_arr], dtype=np.float64)

        rng = np.random.default_rng(19)
        pi_nom6 = dyn.arm6_nominal_inertial_params()
        pi_pert6 = np.zeros(24, dtype=np.float64)
        # Synthesize realistic proximal/distal inertia deviation on canonical 6-DOF links
        for b_i in range(6):
            g_b = np.array([pi_nom6[10 * b_i + k] for k in range(4)], dtype=np.float64)
            scale_b = 0.10 if b_i == 1 else (-0.15 if b_i == 5 else 0.03)
            pi_pert6[4 * b_i : 4 * b_i + 4] = scale_b * g_b
        motion_sign = np.where(np.abs(dq_arr) > 0.01, np.tanh(dq_arr / 0.03), approach_arr[:, None] * 0.85)
        tau_arr = (
            tau_g
            + np.einsum("nij,j->ni", arm6_static_reg, pi_pert6)
            + 0.14 * motion_sign
            + 0.05 * dq_arr
            + rng.normal(0.0, 0.008, size=tau_g.shape)
        )
        data_source = "sim_mock_pinocchio"
        torque_source = "sim_mock_pinocchio"
    else:
        data_source = "real_auto_sweep_pinocchio" if is_real_hw else "mujoco_auto_sweep_pinocchio"
        with rec_lock:
            tau_cmd_arr = np.asarray(recorded_tau_cmd, dtype=np.float64)
        # Use tau_act_nm (free from kp=216 quantization blowup) as primary Stage 1 torque;
        # keep tau_cmd_nm as telemetry diagnostic and refine exact tau_ff channel in Stage 2!
        if tau_cmd_arr.shape == tau_arr.shape and float(np.max(np.abs(tau_cmd_arr[:, 1:5]))) > 0.05:
            tau_cmd_diag = tau_cmd_arr
        torque_source = "tau_act_nm"

    before_scale = [round(float(x), 4) for x in robot.mit_v15.gravity_ff_scale[:6]]
    before_bias = [round(float(x), 4) for x in robot.mit_v15.gravity_ff_bias_nm[:6]]
    before_pdelta = [round(float(x), 5) for x in robot.mit_v15.gravity_payload_delta_inertial[:4]]
    if is_real_hw:
        gravity = ctx.gravity_runtime_snapshot["gravity"]
        before_scale = [round(float(x), 4) for x in gravity["gravity_ff_scale"][:6]]
        before_bias = [round(float(x), 4) for x in gravity["gravity_ff_bias_nm"][:6]]
        before_pdelta = [round(float(x), 5) for x in gravity["gravity_payload_delta_inertial"][:4]]
    asset_hash = str(getattr(robot.assets, "compiled_hash", "") or "")
    hover_eval_reg = [
        (lbl, dyn.gravity(np.asarray(hq, dtype=np.float64)), dyn.static_gravity_regressor(np.asarray(hq, dtype=np.float64)))
        for lbl, hq in HOVER_TEST_DEFAULT_POSES
    ]
    mock_save_dir = (
        (get_assets_root() / "calibrations" / f"{robot.robot_id}_mock")
        if ctx.bridge.backend_name == "mock"
        else None
    )

    # Stage 2: 6-pose low-Kp closed-loop pure-tau_ff equilibrium trim probe on real/mujoco hardware
    trim_probe_results: list[dict[str, Any]] = []
    run_stage2_probe = bool(
        (is_real_hw or bool(params.get("run_probe_in_mock", False)))
        and bool(params.get("enable_trim_probe", True))
        and probe_plan
        and hasattr(ctx.bridge, "start_gravity_trim_probe")
    )
    if run_stage2_probe and not ctx.cancel_event.is_set():
        # Preliminary Stage 1 fit hot-reloaded into L0 so the Stage 2 integrator starts near true equilibrium
        prelim_fit = fit_gravity_and_friction(
            tau_g,
            tau_arr,
            dq_arr,
            ddq_meas=ddq_arr,
            robot_id=robot.robot_id,
            write_snapshot=False,
            prev_gravity_scale=before_scale,
            payload_regressors=payload_reg,
            pose_ids=pose_id_arr,
            static_regressors=static_reg,
            arm6_static_regressors=arm6_static_reg,
            approach_signs=approach_arr,
            q_meas=q_arr,
            static_delta_hash=asset_hash,
            nominal_static_params=dyn.nominal_static_params(),
            hover_eval_regressors=hover_eval_reg,
            tau_cmd_meas=tau_cmd_diag,
            torque_source=torque_source,
            arm6_static_regressor_fn=dyn.arm6_static_gravity_regressor,
            static_regressor_fn=dyn.static_gravity_regressor,
            payload_regressor_fn=dyn.payload_gravity_regressor,
            gravity_fn=dyn.gravity,
        )
        if not math.isfinite(prelim_fit.residual_rmse_nm) or prelim_fit.residual_rmse_nm > 1.2:
            return PluginResult(ok=False, summary="初拟合误差过大", error="preliminary_fit_failed")
        if is_real_hw:
            try:
                pre_sbase = compute_applied_static_base(prelim_fit)
                pre_rt = ctx.bridge.set_gravity_scale(
                    compute_applied_gravity_scale(prelim_fit, before_scale),
                    gravity_stale=True,
                    gravity_ff_bias_nm=compute_applied_gravity_bias(prelim_fit),
                    gravity_payload_delta_inertial=compute_applied_payload_delta(prelim_fit),
                    gravity_static_delta=compute_applied_static_delta(prelim_fit)[0],
                    gravity_static_delta_hash=compute_applied_static_delta(prelim_fit)[1],
                    gravity_model_mode=pre_sbase["gravity_model_mode"],
                    gravity_static_base_cols=pre_sbase["gravity_static_base_cols"],
                    gravity_static_base_params=pre_sbase["gravity_static_base_params"],
                    gravity_static_base_offset_nm=pre_sbase["gravity_static_base_offset_nm"],
                    gravity_static_base_hash=pre_sbase["gravity_static_base_hash"],
                    expected_safety_epoch=_gravity_epoch(ctx),
                )
                if not pre_rt.get("ok"):
                    raise RuntimeError("精校前 RT 参数加载失败")
            except Exception as exc:
                return PluginResult(ok=False, summary=str(exc), error="preliminary_rt_failed")

        ctx.log_fn(
            "info",
            f"开始第二阶段 {len(probe_plan)} 姿态低刚度纯 tau_ff 闭环平衡精校（直测 FREE_TEACH 生效通道真值）…",
        )
        st_cur = ctx.bridge.read_joint_state()
        prev_p = np.asarray(st_cur.q_act_rad, dtype=np.float64) if st_cur is not None else prev
        def _replan_or_stream_leg_probe(
            a_q: np.ndarray,
            b_q: np.ndarray,
            speed_lim: float,
            tol_rad: float,
            req_settled: bool,
        ) -> dict[str, Any]:
            if measured_path_ok(a_q, b_q):
                return ctx.bridge.stream_joint_trajectory(
                    _smooth_interp(a_q, b_q, steps=_leg_steps(a_q, b_q, 16 if is_real_hw else 4)),
                    gripper_deg=float(st0.gripper_deg),
                    holder="auto_gravity_sysid_probe",
                    mode=ControlMode.TRAJ_TRACK,
                    max_speed_rad_s=speed_lim,
                    cbf_enabled=False,
                    dt_s=0.02 if is_real_hw else 0.005,
                    dry_run=False,
                    cancel_event=ctx.cancel_event,
                    require_arrival=ctx.bridge.backend_name == "real",
                    wait_for_arrival=True,
                    arrival_tol_rad=tol_rad,
                    require_settled=req_settled,
                    check_gripper_arrival=False,
                    send_vel_ff=True,
                    wait_in_mock=not is_real_hw,
                    validate_stop_preview=is_real_hw,
                    expected_safety_epoch=_gravity_epoch(ctx) if is_real_hw else None,
                )
            if not is_real_hw or live_checker is None:
                return {"ok": False, "error": "unsafe_measured_path"}
            try:
                detour_legs = plan_leg(
                    wall,
                    live_checker,
                    a_q,
                    b_q,
                    speed_lim,
                    allow_via=True,
                    allow_start_at_limit=True,
                )
            except Exception:
                return {"ok": False, "error": "unsafe_measured_path_no_detour"}
            cur_det = a_q
            last_det_res: dict[str, Any] = {"ok": True}
            for d_idx, dleg in enumerate(detour_legs):
                dq_to = np.asarray(dleg["q"], dtype=np.float64)
                if not measured_path_ok(cur_det, dq_to):
                    return {"ok": False, "error": "unsafe_measured_path_no_detour"}
                is_final_det = d_idx == len(detour_legs) - 1
                last_det_res = ctx.bridge.stream_joint_trajectory(
                    _smooth_interp(cur_det, dq_to, steps=_leg_steps(cur_det, dq_to, 16)),
                    gripper_deg=float(st0.gripper_deg),
                    holder="auto_gravity_sysid_probe",
                    mode=ControlMode.TRAJ_TRACK,
                    max_speed_rad_s=float(dleg["speed"]),
                    cbf_enabled=False,
                    dt_s=0.02,
                    dry_run=False,
                    cancel_event=ctx.cancel_event,
                    require_arrival=True,
                    wait_for_arrival=True,
                    arrival_tol_rad=tol_rad if is_final_det else 0.04,
                    require_settled=req_settled if is_final_det else False,
                    check_gripper_arrival=False,
                    send_vel_ff=True,
                    validate_stop_preview=True,
                    expected_safety_epoch=_gravity_epoch(ctx),
                )
                if not last_det_res.get("ok", False):
                    return last_det_res
                cur_det = _measured(ctx, dq_to)
            return last_det_res

        missed_probes = 0
        for p_idx, pr in enumerate(probe_plan, start=1):
            ctx.gravity_visit_index = f"精校 {p_idx}"
            if ctx.cancel_event.is_set():
                break
            qt_arr = np.asarray(pr["q_rad"], dtype=np.float64)
            for pose_attempt in range(2 if is_real_hw else 1):
                if ctx.cancel_event.is_set():
                    break
                probe_creep_speed = (0.040 if pose_attempt == 0 else 0.025) if is_real_hw else 0.055
                dir_outcomes: dict[int, dict[str, Any]] = {}
                mv: dict[str, Any] = {"ok": True}
                for sgn in (1, -1):
                    if ctx.cancel_event.is_set():
                        break
                    pq_arr = np.asarray(pr["pre_q_plus"] if sgn > 0 else pr["pre_q_minus"], dtype=np.float64)
                    pre_span = float(np.max(np.abs(qt_arr[1:5] - pq_arr[1:5])))
                    legs = (pr["transit"][str(sgn)] if is_real_hw else
                            [{"q": pq_arr.tolist(), "speed": min(0.26, max_speed)}])
                    for leg_idx, leg in enumerate(legs):
                        is_final_leg = leg_idx == len(legs) - 1
                        if is_final_leg:
                            probe_tol = min(0.020, max(0.008, 0.45 * pre_span)) if is_real_hw else 0.03
                            req_settled = is_real_hw
                        else:
                            probe_tol = 0.04 if is_real_hw else 0.03
                            req_settled = False
                        leg_q = np.asarray(leg["q"], dtype=np.float64)
                        mv = {"ok": False, "error": "stream_failed"}
                        for mv_attempt in range(2 if is_real_hw else 1):
                            prev_p = _measured(ctx, prev_p)
                            mv = _replan_or_stream_leg_probe(
                                prev_p, leg_q, float(leg["speed"]), probe_tol, req_settled
                            )
                            if mv.get("ok", False):
                                break
                            mv_err = str(mv.get("error", "probe_move_failed"))
                            if (
                                not is_real_hw
                                or mv_err in hard_errors
                                or mv_err == "unsafe_measured_path_no_detour"
                                or mv_err.startswith("right_wall")
                            ):
                                break
                            can_retry = False
                            if mv_attempt == 0 and (mv_err == "watchdog_tripped" or mv_err.startswith("trajectory_not_arrived")):
                                sf_mv = ctx.bridge.get_safety_status()
                                ep_mv = _gravity_epoch(ctx)
                                can_retry = bool(
                                    not sf_mv.estop_latched
                                    and not sf_mv.m6_fault_latched
                                    and (ep_mv is None or sf_mv.safety_fault_epoch == ep_mv)
                                )
                            if can_retry:
                                ctx.log_fn("warn", f"精校位姿 #{p_idx} 过渡段首次未到达 ({mv_err})，重试 1 次…")
                                time.sleep(0.25)
                            else:
                                break
                        if not mv.get("ok", False):
                            mv_err = str(mv.get("error", "probe_move_failed"))
                            if is_real_hw or mv_err == "estop_or_m6_latched":
                                out_err = "unsafe_measured_path" if mv_err == "unsafe_measured_path_no_detour" else mv_err
                                return PluginResult(ok=False, summary=f"精校位姿 #{p_idx} 已中止：{out_err}",
                                                    error=out_err,
                                                    data=_gravity_failure(ctx, p_idx, mv))
                            missed_probes += 1
                            break
                        prev_p = _measured(ctx, leg["q"])
                    if not mv.get("ok", False):
                        break
                    time.sleep(0.20 if is_real_hw else 0.02)

                    over = qt_arr.copy()
                    over[1:5] += sgn * .015
                    probe_res: dict[str, Any] = {}
                    for attempt in range(2 if is_real_hw else 1):
                        if not measured_path_ok(_measured(ctx, prev_p), over):
                            return PluginResult(ok=False, summary=f"精校 {p_idx} 实测探测路径不安全",
                                                error="unsafe_measured_path", data=_gravity_failure(ctx, f"精校 {p_idx}"))
                        st_res = ctx.bridge.start_gravity_trim_probe(
                            pr["q_rad"],
                            direction=sgn,
                            creep_speed_rad_s=probe_creep_speed,
                            settle_timeout_s=1.6 if is_real_hw else 1.2,
                            capture_s=0.35 if is_real_hw else 0.12,
                            expected_safety_epoch=_gravity_epoch(ctx) if is_real_hw else None,
                        )
                        if not st_res.get("ok", False):
                            if is_real_hw:
                                if attempt == 0 and str(st_res.get("error", "")) not in ("safety_epoch_changed", "safety_fault_latched", "motors_not_enabled"):
                                    time.sleep(0.25)
                                    continue
                                return PluginResult(ok=False, summary=f"精校位姿 #{p_idx} 启动失败",
                                                    error="safety_aborted", data=_gravity_failure(ctx, p_idx, st_res))
                            missed_probes += 1
                            ctx.log_fn("warn", f"精校位姿 #{p_idx} 启动失败，已跳过: {st_res.get('error')}")
                            probe_res = {}
                            break
                        probe_res = {}
                        try:
                            t_wait0 = time.monotonic()
                            while time.monotonic() - t_wait0 < 6.5:
                                if _gravity_epoch(ctx) is not None and ctx.bridge.get_safety_status().safety_fault_epoch != _gravity_epoch(ctx):
                                    return PluginResult(ok=False, summary="精校期间保护状态已变化，禁止续跑",
                                                        error="safety_aborted", data=_gravity_failure(ctx, p_idx))
                                if ctx.cancel_event.is_set():
                                    ctx.bridge.stop_gravity_trim_probe("cancelled")
                                    return PluginResult(ok=False, summary="自动重力/摩擦辨识已被人工取消", error="cancelled")
                                probe_res = ctx.bridge.get_gravity_trim_probe()
                                if probe_res.get("done"):
                                    break
                                time.sleep(0.05 if is_real_hw else 0.015)
                        finally:
                            if not probe_res.get("done"):
                                ctx.bridge.stop_gravity_trim_probe("timeout_or_interrupted")
                        if probe_res.get("ok") and probe_res.get("done"):
                            break
                        if is_real_hw:
                            if ctx.bridge.get_safety_status().estop_latched or ctx.bridge.get_safety_status().m6_fault_latched:
                                return PluginResult(ok=False, summary=f"精校位姿 #{p_idx} 安全保护触发",
                                                    error="safety_aborted", data=_gravity_failure(ctx, p_idx, probe_res))
                            if attempt == 0:
                                ctx.log_fn("warn", f"精校位姿 #{p_idx} ({'+' if sgn > 0 else '-'}向) 首次未通过 ({probe_res.get('reason')})，重试 1 次…")
                                time.sleep(0.25)
                    if probe_res.get("ok") and probe_res.get("done"):
                        dir_outcomes[sgn] = probe_res
                        prev_p = _measured(ctx, qt_arr)
                    elif is_real_hw:
                        missed_probes += 1
                        ctx.log_fn("warn", f"精校位姿 #{p_idx} ({'+' if sgn > 0 else '-'}向) 采集未通过: {probe_res.get('reason')}")
                        break
                    elif not st_res.get("ok", False):
                        break

                if not (1 in dir_outcomes and -1 in dir_outcomes):
                    break

                rp, rn = dir_outcomes[1], dir_outcomes[-1]
                ff_p = np.asarray(rp["tau_ff_med_nm"][:6], dtype=np.float64)
                ff_n = np.asarray(rn["tau_ff_med_nm"][:6], dtype=np.float64)
                kp_p = np.asarray(rp.get("tau_kp_err_med_nm", [0.0] * 6)[:6], dtype=np.float64)
                kp_n = np.asarray(rn.get("tau_kp_err_med_nm", [0.0] * 6)[:6], dtype=np.float64)
                act_p = np.asarray(rp.get("tau_act_med_nm", [0.0] * 6)[:6], dtype=np.float64)
                act_n = np.asarray(rn.get("tau_act_med_nm", [0.0] * 6)[:6], dtype=np.float64)
                kp_err_avg = 0.5 * (kp_p + kp_n)
                max_kp_err = float(np.max(np.abs(kp_err_avg[1:5])))
                kp_ok = bool(
                    abs(float(kp_err_avg[1])) <= 0.32
                    and abs(float(kp_err_avg[2])) <= 0.32
                    and abs(float(kp_err_avg[3])) <= 0.18
                    and abs(float(kp_err_avg[4])) <= 0.18
                )
                if kp_ok:
                    q_avg = 0.5 * (
                        np.asarray(rp.get("q_act_med_rad", pr["q_rad"])[:6], dtype=np.float64)
                        + np.asarray(rn.get("q_act_med_rad", pr["q_rad"])[:6], dtype=np.float64)
                    )
                    tau_ff_true = 0.5 * (ff_p + ff_n) + kp_err_avg
                    fc_est = 0.5 * (ff_p - ff_n)
                    tau_act_avg = 0.5 * (act_p + act_n)
                    trim_probe_results.append(
                        {
                            "label": pr["label"],
                            "q_rad": q_avg.tolist(),
                            "g_model_nm": dyn.gravity(q_avg).tolist(),
                            "static_regressor": dyn.static_gravity_regressor(q_avg).tolist(),
                            "arm6_static_regressor": dyn.arm6_static_gravity_regressor(q_avg).tolist(),
                            "payload_regressor": dyn.payload_gravity_regressor(q_avg).tolist(),
                            "tau_ff_plus_nm": ff_p.tolist(),
                            "tau_ff_minus_nm": ff_n.tolist(),
                            "tau_ff_true_nm": tau_ff_true.tolist(),
                            "fc_est_nm": fc_est.tolist(),
                            "kp_err_nm": kp_err_avg.tolist(),
                            "tau_act_med_nm": tau_act_avg.tolist(),
                        }
                    )
                    ctx.log_fn(
                        "info",
                        f"[Stage2 精校 {p_idx}/{len(probe_plan)} · {pr['label']}] "
                        f"J2={tau_ff_true[1]:+.2f} (±{abs(fc_est[1]):.2f}, kp残差={kp_err_avg[1]:+.3f}) · "
                        f"J3={tau_ff_true[2]:+.2f} · J4={tau_ff_true[3]:+.2f} · J5={tau_ff_true[4]:+.2f} Nm",
                    )
                    break
                axis_str = (
                    f"J2={kp_err_avg[1]:+.3f}, J3={kp_err_avg[2]:+.3f}, "
                    f"J4={kp_err_avg[3]:+.3f}, J5={kp_err_avg[4]:+.3f}"
                )
                if is_real_hw and pose_attempt == 0:
                    ctx.log_fn(
                        "warn",
                        f"精校位姿 #{p_idx} ({pr['label']}) kp 残差超限 (max={max_kp_err:.3f}; J2/J3<=0.32, J4/J5<=0.18 Nm; {axis_str})，降速重试 1 次…",
                    )
                    time.sleep(0.25)
                else:
                    ctx.log_fn(
                        "warn",
                        f"精校位姿 #{p_idx} ({pr['label']}) kp 残差超限 (max={max_kp_err:.3f}; J2/J3<=0.32, J4/J5<=0.18 Nm; {axis_str})，该点未采纳",
                    )

        if len(trim_probe_results) >= 3:
            torque_source = "two_stage_tau_ff_probe"

    min_required_probes = min(len(probe_plan), max(4, len(probe_plan) - 2))
    if is_real_hw and len(trim_probe_results) < min_required_probes:
        return PluginResult(ok=False, summary=f"双向精校探测通过不足（{len(trim_probe_results)}/{len(probe_plan)}，需至少 {min_required_probes}），禁止保存候选参数",
                            error="incomplete_trim_probes",
                            data={"completed_probes": len(trim_probe_results), "planned_probes": len(probe_plan),
                                  "min_required_probes": min_required_probes, "missed_probes": missed_probes})
    if is_real_hw and len(trim_probe_results) < len(probe_plan):
        ctx.log_fn(
            "warn",
            f"双向精校已完成 {len(trim_probe_results)}/{len(probe_plan)} 个有效位姿（达到门禁 ≥{min_required_probes}），继续拟合与悬停验证",
        )

    # Compute numerical gravity Jacobians dg/dq at Stage 1 poses for read-only zero-offset diagnostic
    distinct_s1 = sorted({int(p) for p in pose_id_arr.tolist() if int(p) >= 0})
    jg_s1: np.ndarray | None = None
    if len(distinct_s1) >= 6:
        jg_list: list[np.ndarray] = []
        eps_j = 1e-4
        for pid in distinct_s1:
            pm = (pose_id_arr == pid) & np.all(np.isfinite(q_arr), axis=1)
            q_med = np.median(q_arr[pm], axis=0)
            Jg_p = np.zeros((6, 6), dtype=np.float64)
            for j in range(6):
                qp = q_med.copy()
                qm = q_med.copy()
                qp[j] += eps_j
                qm[j] -= eps_j
                Jg_p[:, j] = (dyn.gravity(qp) - dyn.gravity(qm)) / (2.0 * eps_j)
            jg_list.append(Jg_p)
        jg_s1 = np.asarray(jg_list, dtype=np.float64)

    fit = fit_gravity_and_friction(
        tau_g,
        tau_arr,
        dq_arr,
        ddq_meas=ddq_arr,
        robot_id=robot.robot_id,
        save_dir=mock_save_dir or (get_assets_root() / "calibrations" / (robot.robot_id + ("_candidate" if is_real_hw else "_mujoco"))),
        prev_gravity_scale=before_scale,
        payload_regressors=payload_reg,
        pose_ids=pose_id_arr,
        static_regressors=static_reg,
        arm6_static_regressors=arm6_static_reg,
        approach_signs=approach_arr,
        q_meas=q_arr,
        static_delta_hash=asset_hash,
        nominal_static_params=dyn.nominal_static_params(),
        hover_eval_regressors=hover_eval_reg,
        tau_act_meas=tau_act_diag,
        tau_cmd_meas=tau_cmd_diag,
        torque_source=torque_source,
        trim_probe_poses=trim_probe_results or None,
        gravity_jacobians=jg_s1,
        write_snapshot=not is_real_hw,
        defer_snapshot=is_real_hw,
        arm6_static_regressor_fn=dyn.arm6_static_gravity_regressor,
        static_regressor_fn=dyn.static_gravity_regressor,
        payload_regressor_fn=dyn.payload_gravity_regressor,
        gravity_fn=dyn.gravity,
    )
    if is_real_hw:
        ctx.gravity_fit_artifact = fit
    fit_quality_ok = bool(math.isfinite(fit.residual_rmse_nm) and fit.residual_rmse_nm <= 1.2)
    applied_scale = compute_applied_gravity_scale(fit, before_scale)
    applied_bias = compute_applied_gravity_bias(fit)
    applied_pdelta = compute_applied_payload_delta(fit)
    applied_sdelta, applied_sdelta_hash = compute_applied_static_delta(fit)
    applied_sbase = compute_applied_static_base(fit)
    static_delta_active = bool(fit.base_delta_accepted and applied_sdelta)
    static_base_active = bool(fit.static_base_accepted and applied_sbase["gravity_model_mode"] == "static_base_v2")
    applied_to_rt = False
    profile_persisted = False
    backup_snapshot_path = ""
    snap_after_path = ""

    if ctx.cancel_event.is_set():
        return PluginResult(ok=False, summary="取消标定", error="cancelled")
    if fit_quality_ok:
        try:
            backup_snapshot_path = str(save_profile_snapshot(ctx.profile, tag="pre_auto_gravity_sysid"))
        except Exception:
            backup_snapshot_path = ""
        robot.mit_v15.gravity_ff_scale = list(applied_scale)
        robot.mit_v15.gravity_ff_bias_nm = list(applied_bias)
        robot.mit_v15.gravity_payload_delta_inertial = list(applied_pdelta)
        robot.mit_v15.gravity_static_delta = list(applied_sdelta)
        robot.mit_v15.gravity_static_delta_hash = applied_sdelta_hash
        robot.mit_v15.gravity_model_mode = applied_sbase["gravity_model_mode"]
        robot.mit_v15.gravity_static_base_cols = list(applied_sbase["gravity_static_base_cols"])
        robot.mit_v15.gravity_static_base_params = list(applied_sbase["gravity_static_base_params"])
        robot.mit_v15.gravity_static_base_offset_nm = list(applied_sbase["gravity_static_base_offset_nm"])
        robot.mit_v15.gravity_static_base_hash = str(applied_sbase["gravity_static_base_hash"])
        robot.calibration_status.gravity_stale = is_real_hw
        robot.calibration_status.gravity_verified_digest = ""
        robot.calibration_status.last_updated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            rt_res = ctx.bridge.set_gravity_scale(
                applied_scale,
                gravity_ff_bias_nm=applied_bias,
                gravity_payload_delta_inertial=applied_pdelta,
                gravity_static_delta=applied_sdelta,
                gravity_static_delta_hash=applied_sdelta_hash,
                gravity_model_mode=applied_sbase["gravity_model_mode"],
                gravity_static_base_cols=applied_sbase["gravity_static_base_cols"],
                gravity_static_base_params=applied_sbase["gravity_static_base_params"],
                gravity_static_base_offset_nm=applied_sbase["gravity_static_base_offset_nm"],
                gravity_static_base_hash=applied_sbase["gravity_static_base_hash"],
                gravity_stale=is_real_hw,
                expected_safety_epoch=_gravity_epoch(ctx) if is_real_hw else None,
            )
            applied_to_rt = bool(isinstance(rt_res, dict) and rt_res.get("ok"))
        except Exception:
            applied_to_rt = False
        if is_real_hw and not applied_to_rt:
            return PluginResult(ok=False, summary="实时重力参数加载失败", error="rt_failed")
        profile_persisted = not is_real_hw and bool(ctx.persist_profile())
        try:
            snap_after_path = "" if is_real_hw else str(save_profile_snapshot(ctx.profile, tag="auto_gravity_sysid"))
        except Exception:
            snap_after_path = ""

    rt_tag = "已热生效至 RT 底层" if applied_to_rt else "RT 未热重载"
    persist_tag = "并已保存 Profile" if profile_persisted else ""
    warn_tag = "" if fit_quality_ok else f"（RMSE={fit.residual_rmse_nm:.3f} Nm 超过 1.2 Nm 阈值，未自动覆盖参数）"
    bias_src_log = applied_sbase["gravity_static_base_offset_nm"] if static_base_active else applied_bias
    bias_tag = (
        f" · 偏置 J2={bias_src_log[1]:+.3f}, J3={bias_src_log[2]:+.3f}"
        if any(abs(b) >= 0.01 for b in bias_src_log[1:5])
        else ""
    )
    cv_tag = "LOO-CV" if fit.cv_method == "loo" else "5折CV"
    if static_base_active:
        model_tag = f" · 精确10维CPQR基底(秩{fit.static_base_rank}/10 · Tukey剔除{fit.tukey_rejected_count}点 · {cv_tag} {fit.cv_rmse_base_nm:.3f} Nm)"
    elif static_delta_active and fit.cv_rmse_legacy_nm is not None and fit.cv_rmse_base_nm is not None:
        model_tag = f" · 全臂基底模型({cv_tag} {fit.cv_rmse_legacy_nm:.3f}→{fit.cv_rmse_base_nm:.3f} Nm)"
    elif fit.payload_delta_accepted:
        model_tag = f" · 负载增量 Δm={applied_pdelta[0]:+.3f} kg"
    else:
        model_tag = ""
    if fit.tau_act_vs_cmd:
        j2_ac = fit.tau_act_vs_cmd[1]
        if abs(float(j2_ac.get("gain", 1.0)) - 1.0) > 0.03 or abs(float(j2_ac.get("offset_nm", 0.0))) > 0.06:
            ctx.log_fn(
                "info",
                f"检测到 J2 电机电流估算偏差 (tau_act={j2_ac['gain']:.4f}*tau_cmd{j2_ac['offset_nm']:+.3f} Nm)，"
                f"本次已直接基于 L0 指令力矩 ({fit.torque_source}) 完成无偏拟合",
            )

    if fit.zero_offset_diag_deg and max(abs(float(fit.zero_offset_diag_deg[1])), abs(float(fit.zero_offset_diag_deg[2]))) >= 3.0:
        ctx.log_fn(
            "info",
            f"[零点诊断] 检测到等效关节零偏 J2={fit.zero_offset_diag_deg[1]:+.1f}°, "
            f"J3={fit.zero_offset_diag_deg[2]:+.1f}°（仅诊断提示，不改动 joint_offset_rad）",
        )
    probe_tag = (
        f" · Stage2精校 {fit.trim_probe_count} 姿 (RMSE {fit.trim_probe_rmse_nm:.3f} Nm)"
        if fit.trim_probe_count and fit.trim_probe_rmse_nm is not None
        else ""
    )

    return PluginResult(
        ok=fit_quality_ok,
        summary=(
            f"自动重力/负载/摩擦辨识完成（{fit.static_pose_count or int(excite_diag.get('pose_count', len(keyframes)))} 位姿 · "
            f"{len(visits)} 次停靠 · {len(q_arr)} 帧 · RMSE {fit.residual_rmse_nm:.4f} Nm · "
            f"J2={applied_scale[1]:.3f}, J3={applied_scale[2]:.3f}, J4={applied_scale[3]:.3f}, J5={applied_scale[4]:.3f}"
            f"{bias_tag}{model_tag}{probe_tag} · {rt_tag}{persist_tag}{warn_tag}）"
        ),
        data={
            "data_source": data_source,
            "torque_source": fit.torque_source,
            "cv_method": fit.cv_method,
            "tau_act_vs_cmd": fit.tau_act_vs_cmd,
            "channel_align": fit.channel_align,
            "zero_offset_diag_deg": fit.zero_offset_diag_deg,
            "trim_probe_count": int(fit.trim_probe_count),
            "trim_probe_rmse_nm": fit.trim_probe_rmse_nm,
            "trim_probe_worst_nm": fit.trim_probe_worst_nm,
            "pose_count": int(excite_diag.get("pose_count", len(keyframes))),
            "visit_count": len(visits),
            "bidirectional": bidirectional,
            "validation_poses": validation_poses,
            "wall_signature": wall.signature,
            "skipped_visits": skipped_visits,
            "static_pose_count": int(fit.static_pose_count),
            "samples_collected": int(len(q_arr)),
            "filtered_samples_per_joint": fit.filtered_samples_per_joint or [],
            "q_spread_rad": round(q_spread, 4),
            "fit_quality_ok": fit_quality_ok,
            "model_type": fit.model_type,
            "base_delta_accepted": bool(fit.base_delta_accepted),
            "static_delta_active": static_delta_active,
            "static_delta_hash": applied_sdelta_hash,
            "static_base_accepted": bool(fit.static_base_accepted),
            "static_base_active": static_base_active,
            "static_base_rank": int(fit.static_base_rank),
            "static_base_hash": str(applied_sbase.get("gravity_static_base_hash", "")),
            "tukey_rejected_count": int(fit.tukey_rejected_count),
            "low_kp_collected": low_kp_applied,
            "static_npz_path": str(fit.static_npz_path or ""),
            "cv_rmse_legacy_nm": fit.cv_rmse_legacy_nm,
            "cv_rmse_base_nm": fit.cv_rmse_base_nm,
            "per_joint_cv_legacy_nm": fit.per_joint_cv_legacy_nm,
            "per_joint_cv_base_nm": fit.per_joint_cv_base_nm,
            "per_joint_rmse_after_nm": fit.per_joint_rmse_after_nm,
            "static_friction_est_nm": fit.static_friction_est_nm,
            "worst_pose_residual_nm": fit.worst_pose_residual_nm,
            "worst_pose": fit.worst_pose_info,
            "gravity_scale": applied_scale if fit_quality_ok else fit.gravity_scale,
            "gravity_scale_before": before_scale,
            "gravity_scale_after": applied_scale,
            "gravity_bias_nm_before": before_bias,
            "gravity_bias_nm_after": applied_bias,
            "payload_delta_inertial": applied_pdelta,
            "payload_delta_before": before_pdelta,
            "payload_delta_accepted": bool(fit.payload_delta_accepted),
            "cv_rmse_before_payload_nm": fit.cv_rmse_before_payload_nm,
            "cv_rmse_after_payload_nm": fit.cv_rmse_after_payload_nm,
            "gravity_excitation_span_nm": fit.gravity_excitation_span_nm or [],
            "excitation_diag": {k: v for k, v in excite_diag.items() if k != "visits"},
            "applied_to_rt": applied_to_rt,
            "profile_persisted": profile_persisted,
            "backup_snapshot_path": backup_snapshot_path,
            "profile_snapshot_path": snap_after_path,
            "torque_bias_nm": fit.torque_bias_nm,
            "coulomb_nm": fit.coulomb_nm,
            "viscous_nms_rad": fit.viscous_nms_rad,
            "residual_rmse_nm": fit.residual_rmse_nm,
            "snapshot_path": str(fit.snapshot_path) if fit.snapshot_path else "",
        },
        error="" if fit_quality_ok else "residual_rmse_too_high",
        shadow_trajectory=full_preview,
    )


def _run_dynamic_sdp_sysid_plugin(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Stage-2 multi-segment C2 Fourier excitation + CAD-free physically feasible SDP identification."""
    robot = ctx.profile.primary_robot()
    phase = str(params.get("phase", "preflight") or "preflight").lower()
    if ctx.execution_mode == ExecutionMode.REAL_DRY_RUN:
        phase = "preflight"
    n_train = int(np.clip(int(params.get("n_train_segments", 6)), 2, 10))
    n_val = int(np.clip(int(params.get("n_val_segments", 2)), 1, 4))
    filter_cutoff_hz = float(params.get("filter_cutoff_hz", 2.5))
    trim_edges = int(np.clip(int(params.get("trim_edges", 80)), 0, 200))
    if not np.isfinite([float(params.get(k, default)) for k, default in (
            ("max_vel_rad_s", 1.), ("max_acc_rad_s2", 3.5), ("amp_scale", .85), ("seg_period_s", 6.))]).all():
        return PluginResult(ok=False, error="invalid_trajectory", summary="轨迹参数必须为有限数值", data={"phase": phase})
    if phase not in {"preflight", "half_speed_test", "full_collect_and_id"}:
        return PluginResult(ok=False, error="invalid_phase", summary="阶段二动作无效", data={"phase": phase})
    speed_scale = .5 if phase == "half_speed_test" else 1.
    if float(params.get("speed_scale", speed_scale)) != speed_scale:
        return PluginResult(ok=False, error="invalid_speed", summary="半速试跑固定为 0.5x，正式采集固定为 1.0x", data={"phase": phase})
    base_vel = float(np.clip(float(params.get("max_vel_rad_s", 1.0)), .25, 1.))
    base_acc = float(np.clip(float(params.get("max_acc_rad_s2", 3.5)), .5, 3.5))
    max_vel = base_vel * speed_scale
    apply_to_rt = bool(params.get("apply_to_rt", True))
    enable_traj_dyn_ff = bool(params.get("enable_traj_dyn_ff", False))
    fric_assist_scale = float(np.clip(float(params.get("free_teach_fric_assist_scale", robot.mit_v15.free_teach_fric_assist_scale)), 0.0, 0.50))

    is_real_hw = ctx.bridge.backend_name == "real"
    if is_real_hw and phase != "preflight":
        if not max_vel <= float(params.get("max_speed_rad_s", 1.)):
            return PluginResult(ok=False, error="speed_limit", summary="任务限速低于预检轨迹，请调整轨迹参数后重新预检", data={"phase": phase})
        if ctx.execution_mode not in (ExecutionMode.REAL_AUTO, ExecutionMode.REAL_STEP):
            return PluginResult(ok=False, error="invalid_execution_mode", summary="动态辨识需要真机执行模式", data={"phase": phase})
        st0 = _measured_state(ctx)
    else:
        st0 = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    q_home = np.asarray(robot.home_joints_rad[:6], dtype=np.float64)
    dyn = _build_pinocchio_model(robot)
    mjcf_path = getattr(getattr(robot, "assets", None), "mjcf", None)
    asset_hash = str(getattr(robot.assets, "compiled_hash", "") or "")

    sig = assembly_gravity_signature(robot)
    options = dict(
        mjcf_path=mjcf_path, safety_cfg=robot.safety_shield, q_home=q_home,
        n_train_segments=n_train, n_val_segments=n_val, sample_dt=.02,
        amp_scale=float(params.get("amp_scale", .85)),
        seg_period_s=float(params.get("seg_period_s", 6.0 if is_real_hw else 4.0)),
        commissioning=True,
    )
    epoch = ctx.bridge.get_safety_status().safety_fault_epoch if is_real_hw else None
    coulomb_v0 = float(params.get("coulomb_v0", .05))
    if (not np.isfinite([filter_cutoff_hz, coulomb_v0]).all() or min(filter_cutoff_hz, coulomb_v0,
            options["amp_scale"], options["seg_period_s"]) <= 0):
        return PluginResult(ok=False, error="invalid_trajectory", summary="激励幅值、周期和辨识参数须为正数", data={"phase": phase})

    def plan_key():
        runtime = ctx.bridge.get_calibration_runtime() if is_real_hw else None
        if is_real_hw and (not runtime.get("ok") or runtime.get("dynamic_tracking") != tracking_config(robot)):
            raise RuntimeError("实时层与阶段二预检的控制版本或参数不一致，禁止执行")
        return (robot.model_dump_json(), runtime, sig,
                epoch, n_train, n_val, base_vel, base_acc, filter_cutoff_hz, trim_edges, coulomb_v0, options["amp_scale"], options["seg_period_s"])

    def prepare(scale, *, preferred_seed: int | None = None):
        fallback: dict[str, Any] | None = None
        last_exc: Exception | None = None
        base_seeds = (42, 43, 44, 45, 46)
        if preferred_seed is not None and preferred_seed in base_seeds:
            seeds = (preferred_seed,) + tuple(s for s in base_seeds if s != preferred_seed)
        else:
            seeds = base_seeds
        for seed in seeds:
            if ctx.cancel_event is not None and ctx.cancel_event.is_set():
                raise RuntimeError("已取消阶段二预检")
            try:
                candidate = generate_fourier_excitation_trajectories(
                    dyn, **options, max_vel=base_vel * scale, max_acc=base_acc * scale, seed=seed)
                report = candidate["preflight_report"]
                if not report["ok"]:
                    raise ValueError("动态轨迹几何或制动余量不足")
                headroom_ok = True
                if is_real_hw:
                    if scale == 1.:
                        quality = excitation_quality(dyn, candidate["train"], filter_cutoff_hz, trim_edges, coulomb_v0)
                        report["excitation"] = quality
                        if not quality["sufficient"] or quality["issues"]:
                            raise ValueError(f"正式轨迹激励不足（{quality['grade']}，{quality['issues']}）")
                        if "min_qdd_rad_s2" in quality and "cond_norm" in quality:
                            min_qdd = float(quality.get("min_qdd_rad_s2", 0.0))
                            cond_n = float(quality.get("cond_norm", 1e9))
                            headroom_ok = bool(min_qdd >= 1.05 and cond_n <= 680.0)
                        else:
                            headroom_ok = True
                        report["headroom_ok"] = headroom_ok
                        if not headroom_ok:
                            report["selected_seed"] = seed
                            if fallback is None:
                                fallback = candidate
                            ctx.log_fn(
                                "info",
                                f"阶段二候选轨迹 seed={seed} 通过硬门禁，但激励余量偏紧 "
                                f"(min_qdd={report['excitation'].get('min_qdd_rad_s2')}, cond={report['excitation'].get('cond_norm')})，继续优选…",
                            )
                            continue
                    report["replay"] = {
                        f"{split}_{jitter}": replay_dynamic(
                            dyn, robot, None, candidate[split]["q"], base_vel * scale, jitter=jitter)
                        for split in ("train", "val") for jitter in (False, True)
                    }
                    report["min_stop_clearance_m"] = None
                report["selected_seed"] = seed
                return candidate
            except (TrackingAbort, ValueError) as exc:
                last_exc = exc
                ctx.log_fn("warning", f"阶段二候选轨迹 {seed} 未通过预检：{exc}")
        if fallback is not None:
            report = fallback["preflight_report"]
            if is_real_hw and "replay" not in report:
                report["replay"] = {
                    f"{split}_{jitter}": replay_dynamic(
                        dyn, robot, None, fallback[split]["q"], base_vel * scale, jitter=jitter)
                    for split in ("train", "val") for jitter in (False, True)
                }
                report["min_stop_clearance_m"] = None
            return fallback
        assert last_exc is not None
        raise last_exc

    key = plan_key()
    session = getattr(ctx.bridge, "dynamic_preflight", None)
    if not is_real_hw:
        bundle = prepare(speed_scale)
    elif phase == "preflight":
        ctx.bridge.dynamic_preflight = None
        bundle = prepare(1.)
        chosen_seed = bundle["preflight_report"].get("selected_seed")
        half = prepare(.5, preferred_seed=chosen_seed)
        bundle["preflight_report"]["half_speed"] = half["preflight_report"]
        sf = ctx.bridge.get_safety_status()
        if (not sf.estop_latched and not sf.m6_fault_latched
                and sf.safety_fault_epoch == epoch and plan_key() == key
                and not (ctx.cancel_event and ctx.cancel_event.is_set())):
            session = dict(key=key, half=half, full=bundle, passed=False)
        else:
            session = None
    elif not session or session["key"] != key:
        return PluginResult(ok=False, error="preflight_required", summary="请按当前装配、控制参数与安全状态重新执行阶段二预检", data={"phase": phase})
    elif phase == "half_speed_test":
        session["passed"] = session["half_complete"] = False
        bundle = session["half"]
    elif not session["passed"]:
        return PluginResult(ok=False, error="half_speed_required", summary="半速试跑尚未成功，禁止正式采集", data={"phase": phase})
    else:
        session["passed"] = session["half_complete"] = False
        bundle = session["full"]
    rep = dict(bundle["preflight_report"])
    train_traj = bundle["train"]
    val_traj = bundle["val"]
    dyn_checker: MuJoCoSelfCollisionChecker | None = None
    if mjcf_path is not None:
        dyn_checker = MuJoCoSelfCollisionChecker(dyn, mjcf_path, safety_cfg=robot.safety_shield, for_runtime=True)
    preview = [[round(float(v), 5) for v in row] for row in train_traj["q"][::4]]

    if phase == "preflight":
        if is_real_hw:
            if session is None or (ctx.cancel_event and ctx.cancel_event.is_set()):
                return PluginResult(ok=False, error="preflight_invalid",
                                    summary="装配或安全状态已变化，请重新预检",
                                    data={"phase": "preflight"})
            ctx.bridge.dynamic_preflight = session
        return PluginResult(
            ok=bool(rep["ok"]),
            summary=(
                f"阶段二动态傅里叶激励离线安全预检{'通过' if rep['ok'] else '发现风险'}"
                f"（训练 {rep['train_duration_s']}s / 验证 {rep['val_duration_s']}s · "
                f"max|qd|={rep['max_vel_rad_s']} rad/s · max|qdd|={rep['max_acc_rad_s2']} rad/s² · "
                f"限位余量={rep['min_margin_rad']} rad · 自碰撞={rep['self_collision_violations']}）"
            ),
            data={
                "dry_run": True,
                "phase": "preflight",
                "preflight_report": rep,
            },
            shadow_trajectory=preview,
        )

    if not rep["ok"]:
        stop_v = int(rep.get("stop_margin_violations", 0) or 0)
        col_v = int(rep.get("self_collision_violations", 0) or 0)
        parts = []
        if col_v:
            parts.append(f"自碰撞 {col_v} 处")
        if stop_v:
            min_clr = rep.get("min_stop_clearance_m")
            clr_txt = f"（最小制动余量 {min_clr * 1000:.1f} mm）" if min_clr is not None else ""
            parts.append(f"右墙动态制动余量违规 {stop_v} 处{clr_txt}")
        detail_txt = "，".join(parts) if parts else f"自碰撞 {col_v} 处"
        return PluginResult(
            ok=False,
            summary=f"阶段二动态激励离线预检未通过（{detail_txt}），已禁止上机执行",
            data={"phase": phase, "preflight_report": rep},
            error="preflight_collision",
        )

    blocked = _check_real_hw_ready(ctx, "阶段二动态 SDP 参数辨识")
    if blocked is not None:
        return blocked

    def _stream_and_record(traj: dict[str, Any], label: str) -> dict[str, Any] | PluginResult:
        q_seq = np.asarray(traj["q"], float).tolist()
        if not q_seq:
            return PluginResult(ok=False, summary=f"{label} 轨迹为空", error="empty_traj", data={"phase": phase})
        st_cur = _measured_state(ctx) if is_real_hw else (ctx.bridge.read_joint_state() or st0)
        q_cur = np.asarray(st_cur.q_act_rad, dtype=np.float64)
        q_entry = np.asarray(q_seq[0], dtype=np.float64)
        if dyn_checker is not None:
            entry_legs = plan_leg(
                None, dyn_checker, q_cur, q_entry, 0.35, allow_via=True, allow_start_at_limit=True
            )
        else:
            entry_legs = [{"q": q_entry.tolist(), "speed": 0.35}]
        q_leg_prev = q_cur
        for leg in entry_legs:
            q_leg_to = np.asarray(leg["q"], dtype=np.float64)
            if is_real_hw and plan_key() != key:
                return PluginResult(ok=False, error="preflight_required", summary="控制参数已变化", data={"phase": phase})
            span = float(np.max(np.abs(q_leg_to - q_leg_prev)))
            for cap in (.14, .10, .07, .05):
                speed = min(cap, float(leg["speed"]), max_vel)
                duration = max(.4, 1.875 * span / speed, math.sqrt(5.774 * span / 1.75))
                u = np.linspace(0., 1., math.ceil(duration / .02) + 1)[:, None]
                entry = q_leg_prev + (10*u**3 - 15*u**4 + 6*u**5) * (q_leg_to - q_leg_prev)
                try:
                    if is_real_hw:
                        for jitter in (False, True):
                            replay_dynamic(dyn, robot, None, entry, speed, jitter=jitter)
                    break
                except TrackingAbort as exc:
                    if cap == .05:
                        return PluginResult(ok=False, error="entry_unsafe", summary=f"起点过渡预检失败（{exc}）", data={"phase": phase})
            mv0 = ctx.bridge.stream_joint_trajectory(
                entry.tolist(), gripper_deg=float(st0.gripper_deg),
                holder="dynamic_sdp_sysid", mode=ControlMode.TRAJ_TRACK,
                max_speed_rad_s=speed, cbf_enabled=False, dt_s=.02,
                dry_run=False, cancel_event=ctx.cancel_event,
                require_arrival=True, wait_for_arrival=True, arrival_tol_rad=.04,
                check_gripper_arrival=False, send_vel_ff=True, expected_safety_epoch=epoch,
            )
            if not mv0.get("ok", False):
                return PluginResult(
                    ok=False,
                    summary=f"过渡至 {label} 起点失败 ({mv0.get('error')})",
                    error=str(mv0.get("error", "entry_failed")),
                    data={"phase": phase, "safety": mv0.get("safety")},
                )
            q_leg_prev = np.asarray(_measured_state(ctx).q_act_rad) if is_real_hw else q_leg_to

        if is_real_hw and plan_key() != key:
            return PluginResult(ok=False, error="preflight_required", summary="进入轨迹前控制参数变化，请重新预检", data={"phase": phase})
        rec_t: list[float] = []
        rec_q: list[list[float]] = []
        rec_dq: list[list[float]] = []
        rec_tau: list[list[float]] = []
        record_out: dict[str, Any] = {}
        rec_stop = threading.Event()
        # The mock plant also runs in wall time. Compressing this 50 Hz trajectory
        # by 10x multiplies feedforward velocity and trips the right-wall predictor.
        dt_stream = 0.02
        will_use_isolated = (
            getattr(ctx.bridge, "rt_daemon", None) is None
            and getattr(ctx.bridge, "_shm_cmd", None) is not None
            and getattr(ctx.bridge, "_shm_state", None) is not None
        )

        def _rec() -> None:
            t0_r: float | None = None
            last_stamp = 0
            while not rec_stop.is_set() and not (ctx.cancel_event and ctx.cancel_event.is_set()):
                st = ctx.bridge.read_joint_state()
                if st is not None and (not is_real_hw or (
                        st.active_mode == ControlMode.TRAJ_TRACK
                        and st.monotonic_ns > last_stamp and st.motors_enabled
                        and not st.estop_latched and not st.m6_fault_latched
                        and 0 <= time.monotonic_ns() - st.monotonic_ns <= 100_000_000)):
                    last_stamp = st.monotonic_ns
                    t_cur = (last_stamp * 1e-9 if is_real_hw else time.monotonic())
                    if t0_r is None:
                        t0_r = t_cur
                    rec_t.append(t_cur - t0_r)
                    rec_q.append(list(st.q_act_rad))
                    rec_dq.append(list(st.dq_act_rad_s))
                    rec_tau.append(list(st.tau_act_nm))
                time.sleep(0.015 if is_real_hw else 0.002)

        th: threading.Thread | None = None
        if not will_use_isolated:
            th = threading.Thread(target=_rec, name=f"dyn-sdp-rec-{label}", daemon=True)
            th.start()
        try:
            res_s = ctx.bridge.stream_joint_trajectory(
                q_seq,
                gripper_deg=float(st0.gripper_deg),
                holder="dynamic_sdp_sysid",
                mode=ControlMode.TRAJ_TRACK,
                max_speed_rad_s=max_vel, expected_safety_epoch=epoch,
                cbf_enabled=False,
                dt_s=dt_stream,
                dry_run=False,
                cancel_event=ctx.cancel_event,
                require_arrival=True, wait_for_arrival=True,
                arrival_tol_rad=0.04,
                check_gripper_arrival=False,
                send_vel_ff=True,
                record_out=record_out,
            )
        finally:
            rec_stop.set()
            if th is not None:
                th.join(timeout=1.0)

        if record_out.get("send_gap_max_ms") is not None:
            ctx.log_fn(
                "info",
                f"阶段二 {label} 独立 50Hz 推流抖动：p99={record_out.get('send_gap_p99_ms', 0):.2f} ms · "
                f"max={record_out.get('send_gap_max_ms', 0):.2f} ms · 采样={record_out.get('recorded_samples', 0)} 帧",
            )

        if not res_s.get("ok", False):
            err = str(res_s.get("error", "stream_aborted"))
            if err == "watchdog_tripped":
                summary_err = f"动态轨迹 {label} 触发 L0 通信看门狗超时，已自动切换安全保位 (watchdog_tripped)"
            elif err == "estop_or_m6_latched":
                reason = str((res_s.get("safety") or {}).get("reason") or err)
                summary_err = f"动态轨迹 {label} 触发安全保护中止 ({reason})"
            else:
                summary_err = f"动态轨迹 {label} 执行中止 ({err})"
            return PluginResult(
                ok=False,
                summary=summary_err,
                error=err,
                data={
                    "phase": phase,
                    "steps": int(res_s.get("steps") or 0),
                    "safety": res_s.get("safety"),
                    "send_gap_max_ms": res_s.get("send_gap_max_ms"),
                    "send_gap_p99_ms": res_s.get("send_gap_p99_ms"),
                },
            )

        if record_out.get("source") == "isolated_shm_streamer" and "time" in record_out:
            t_arr = np.asarray(record_out["time"], dtype=np.float64)
            q_arr = np.asarray(record_out["q"], dtype=np.float64)
            dq_arr = np.asarray(record_out["dq"], dtype=np.float64)
            tau_arr = np.asarray(record_out["tau"], dtype=np.float64)
        else:
            t_arr = np.asarray(rec_t, dtype=np.float64)
            q_arr = np.asarray(rec_q, dtype=np.float64)
            dq_arr = np.asarray(rec_dq, dtype=np.float64)
            tau_arr = np.asarray(rec_tau, dtype=np.float64)

        if is_real_hw and (not res_s.get("arrived") or res_s.get("steps") != len(q_seq)
                           or len(t_arr) < 2 or t_arr[-1] - t_arr[0] < .95 * float(traj["time"][-1])):
            return PluginResult(ok=False, error="incomplete_recording", summary=f"{label} 未确认完整轨迹、到位或采样时长", data={"phase": phase})
        if ctx.bridge.backend_name == "mock" or (not is_real_hw and len(tau_arr) > 0 and float(np.std(tau_arr)) < 1e-4):
            # Synthesize physically consistent dynamic train/val records on headless mock backend
            t_syn = np.asarray(traj["time"], dtype=np.float64)
            q_syn = np.asarray(traj["q"], dtype=np.float64)
            qd_syn = np.asarray(traj["qd"], dtype=np.float64)
            qdd_syn = np.asarray(traj["qdd"], dtype=np.float64)
            arm6 = dyn.arm6_model_copy()
            # Slightly perturb dynamic inertias (+12% inertia/mass scale) + Coulomb/viscous friction
            for jid in range(1, 7):
                iner = arm6.inertias[jid]
                arm6.inertias[jid] = pin.Inertia(iner.mass * 1.08, iner.lever, iner.inertia * 1.12)
            d_syn = arm6.createData()
            fv_true = np.array([0.08, 0.05, 0.06, 0.02, 0.02, 0.015], dtype=np.float64)
            fc_true = np.array([0.55, 0.28, 0.36, 0.14, 0.12, 0.13], dtype=np.float64)
            rng_s = np.random.default_rng(71 if label == "train" else 73)
            tau_syn = np.zeros_like(q_syn)
            for k in range(len(t_syn)):
                tau_r = pin.rnea(arm6, d_syn, q_syn[k], qd_syn[k], qdd_syn[k])
                tau_syn[k] = tau_r + fv_true * qd_syn[k] + fc_true * np.tanh(qd_syn[k] / 0.05)
            tau_syn += rng_s.normal(0.0, 0.015, size=tau_syn.shape)
            return {"time": t_syn, "q": q_syn, "dq": qd_syn, "tau": tau_syn, "data_source": "sim_mock_rnea"}

        return {
            "time": t_arr,
            "q": q_arr,
            "dq": dq_arr,
            "tau": tau_arr,
            "data_source": "real_dynamic_stream" if is_real_hw else "mujoco_dynamic_stream",
        }

    if phase == "half_speed_test":
        ctx.log_fn("info", f"阶段二 0.5x 半速试跑开始 (speed_scale={speed_scale:.2f}, max_vel={max_vel:.2f} rad/s)…")
        half_out = _stream_and_record(train_traj, "half_speed")
        if isinstance(half_out, PluginResult):
            return half_out
        if is_real_hw:
            sf = ctx.bridge.get_safety_status()
            reasons: list[str] = []
            if sf.estop_latched:
                reasons.append(f"estop={sf.estop_source or 'unknown'}")
            if sf.m6_fault_latched:
                reasons.append(f"m6={sf.m6_reason or 'unknown'}")
            if sf.safety_fault_epoch != epoch:
                reasons.append("epoch_changed")
            if ctx.bridge.dynamic_preflight is not session:
                reasons.append("session_cleared")
            if ctx.cancel_event and ctx.cancel_event.is_set():
                reasons.append("cancelled")
            if not len(half_out["time"]):
                reasons.append("empty_recording")
            if not reasons and plan_key() != key:
                reasons.append("plan_changed")
            if reasons:
                detail = ", ".join(reasons)
                return PluginResult(
                    ok=False,
                    error="half_speed_invalid",
                    summary=f"半速试跑状态已失效（{detail}）",
                    data={"phase": phase, "safety": sf.model_dump(mode="json")},
                )
            # The graph engine commits this only after a successful terminal state.
            session["half_complete"] = True
        return PluginResult(
            ok=True,
            summary=f"阶段二 {speed_scale:.2f}x 半速安全试跑通过（采集 {len(half_out['time'])} 帧 · 无碰撞/故障 · 未修改辨识参数）",
            data={
                "phase": "half_speed_test",
                "half_speed_passed": True,
                "speed_scale": speed_scale,
                "samples": int(len(half_out["time"])),
                "preflight_report": rep,
            },
        )

    # full_collect_and_id: train + val collection and Stage-2 SDP optimization
    ctx.log_fn("info", "阶段二正式动力学激励采集：第 1/2 步 采集训练集 (train)…")
    train_ds = _stream_and_record(train_traj, "train")
    if isinstance(train_ds, PluginResult):
        return train_ds
    ctx.log_fn("info", "阶段二正式动力学激励采集：第 2/2 步 采集验证集 (val)…")
    val_ds = _stream_and_record(val_traj, "val")
    if isinstance(val_ds, PluginResult):
        return val_ds

    arm6_model = dyn.arm6_model_copy()
    # Lock Stage-1 calibrated static gravity (static_base_v2 OR legacy base_delta_v1/scale/bias) if active
    static_gravity_ctx: dict[str, Any] | None = None
    if (
        robot.mit_v15.gravity_model_mode == "static_base_v2"
        and robot.mit_v15.gravity_static_base_cols
        and robot.mit_v15.gravity_static_base_params
        and (not asset_hash or not robot.mit_v15.gravity_static_base_hash or robot.mit_v15.gravity_static_base_hash == asset_hash)
        and train_ds.get("data_source") != "sim_mock_rnea"
    ):
        static_gravity_ctx = {
            "mode": "static_base_v2",
            "idx_g": list(robot.mit_v15.gravity_static_base_cols),
            "pi_g": list(robot.mit_v15.gravity_static_base_params),
            "offset": list(robot.mit_v15.gravity_static_base_offset_nm[:6]),
        }
    elif (
        train_ds.get("data_source") != "sim_mock_rnea"
        and hasattr(dyn, "eval_calibrated_static_gravity")
        and dyn.eval_calibrated_static_gravity(q_home, robot.mit_v15) is not None
    ):
        ctx.log_fn("info", "阶段二已锁定阶段一实测重力补偿模型 (base_delta_v1 / legacy_calibrated)")
        static_gravity_ctx = {
            "mode": "legacy_calibrated",
            "eval_fn": lambda qr: dyn.eval_calibrated_static_gravity(qr, robot.mit_v15),
        }
    else:
        # Build matched nominal 10-dim gravity lock if Stage-1 was not yet run (or mock RNEA truth model)
        q_nom_probe = np.asarray(train_ds["q"][::max(1, len(train_ds["q"]) // 40)], dtype=np.float64)
        Yg_nom = np.vstack([dyn.arm6_static_gravity_regressor(qr)[1:6, :] for qr in q_nom_probe])
        idx_g_nom, _, _ = cpqr_select_base_columns(Yg_nom)
        pi_g_nom_vec = np.concatenate([dyn.arm6_nominal_inertial_params()[10 * b : 10 * b + 4] for b in range(6)])
        # For mock RNEA synthetic truth (scaled 1.08), let two-stage solve against single-stage or matched gravity
        if train_ds.get("data_source") == "sim_mock_rnea":
            static_gravity_ctx = None
        else:
            static_gravity_ctx = {
                "idx_g": idx_g_nom.tolist(),
                "pi_g": pi_g_nom_vec[idx_g_nom].tolist(),
                "offset": [0.0] * 6,
            }

    dyn_res = run_two_stage_dynamic_identification(
        arm6_model,
        train_ds,
        val_ds,
        static_gravity_ctx,
        filter_cutoff_hz=filter_cutoff_hz,
        trim_edges=trim_edges,
        coulomb_v0=float(params.get("coulomb_v0", 0.05)),
    )
    spd_info = dyn_res["spd_info"]
    suff = dyn_res["data_sufficiency"]
    val_overall = dyn_res["val_metrics"]["overall"]
    val_r2 = float(val_overall["r2"])
    all_spd = bool(spd_info.get("all_spd", False))
    accepted = bool(all_spd and suff.get("rank", 0) >= suff.get("n_params", 1)
                    and (not is_real_hw or (suff.get("sufficient") and not suff.get("issues")))
                    and val_r2 >= (0.80 if is_real_hw else 0.90))

    fc_clamped = [
        round(float(np.clip(dyn_res["fc"][i], 0.0, HARD_MAX_FRICTION_COULOMB_NM[i])), 4)
        for i in range(6)
    ]
    fv_clamped = [
        round(float(np.clip(dyn_res["fv"][i], 0.0, HARD_MAX_FRICTION_VISCOUS_NMS[i])), 4)
        for i in range(6)
    ]
    pi_phys_list = [round(float(x), 7) for x in dyn_res["pi_phys"].tolist()]

    applied_to_rt = False
    profile_persisted = False
    yaml_path_str = ""
    npz_path_str = ""
    if ctx.cancel_event.is_set():
        return PluginResult(ok=False, summary="已中止动力学拟合", error="cancelled", data={"phase": phase})
    if accepted:
        if is_real_hw:
            _measured(ctx, None)
            if (ctx.bridge.get_safety_status().safety_fault_epoch != epoch
                    or plan_key() != key):
                return PluginResult(ok=False, error="safety_epoch_changed", summary="采集后装配或安全状态变化，未保存候选参数", data={"phase": phase})
        save_dir = (
            (get_assets_root() / "calibrations" / f"{robot.robot_id}_mock")
            if ctx.bridge.backend_name == "mock"
            else (get_assets_root() / "calibrations" / (robot.robot_id + ("_candidate" if is_real_hw else "_mujoco")))
        )
        save_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        exp = export_param_id_npz(
            save_dir,
            robot_id=robot.robot_id,
            compiled_hash=asset_hash,
            urdf_path=str(robot.assets.urdf),
            static_result=static_gravity_ctx,
            dynamic_result=dyn_res,
        )
        npz_path_str = str(exp.get("dynamic_npz_path", ""))
        sdp_payload = {
            "robot_id": robot.robot_id,
            "timestamp_utc": ts,
            "accepted": True,
            "two_stage": bool(dyn_res["two_stage"]),
            "gravity_lock_mode": str((static_gravity_ctx or {}).get("mode") or ("joint" if not dyn_res["two_stage"] else "static_base_v2")),
            "compiled_hash": asset_hash,
            "coulomb_v0": float(params.get("coulomb_v0", 0.05)),
            "free_teach_fric_assist_scale": fric_assist_scale,
            "dynamic_npz_path": npz_path_str,
            "data_sufficiency": suff,
            "spd_info": spd_info,
            "train_metrics": dyn_res["train_metrics"],
            "val_metrics": dyn_res["val_metrics"],
            "val_cad_metrics": dyn_res["val_cad_metrics"],
            "fv_nms_rad": fv_clamped,
            "fc_nm": fc_clamped,
            "pi_phys": pi_phys_list,
        }
        yaml_p = save_dir / "dynamics_sdp_latest.yaml"
        yaml_p.write_text(yaml.safe_dump(sdp_payload, sort_keys=False), encoding="utf-8")
        yaml_path_str = str(yaml_p)

        if is_real_hw:
            archive = _archive_motion(ctx, "dynamic_candidate", sig, speed_scale=speed_scale,
                                      max_speed_rad_s=max_vel, train=train_traj, validation=val_traj,
                                      preflight=rep, metrics=val_overall)
            return PluginResult(
                ok=True,
                summary=(
                    f"阶段二物理可行性 SDP 全动力学辨识通过并已暂存候选模型"
                    f"（cond={suff['cond_norm']} · 验证 RMSE={val_overall['rmse_nm']:.4f} Nm · R²={val_r2:.4f} · "
                    f"M(q)正定={spd_info['n_spd']}/{spd_info['n_poses']}，请点击「④ 验证并应用候选模型」生效）"
                ),
                data={
                    "phase": "full_collect_and_id",
                    "accepted": True,
                    "two_stage": bool(dyn_res["two_stage"]),
                    "applied_to_rt": False,
                    "profile_persisted": False,
                    "requires_hover_validation": True,
                    "candidate_ready": True,
                    "motion_archive": archive,
                    "data_sufficiency": suff,
                    "spd_info": spd_info,
                    "train_metrics": dyn_res["train_metrics"],
                    "val_metrics": dyn_res["val_metrics"],
                    "val_cad_metrics": dyn_res["val_cad_metrics"],
                    "fv_nms_rad": fv_clamped,
                    "fc_nm": fc_clamped,
                    "pi_phys_len": len(pi_phys_list),
                    "yaml_path": yaml_path_str,
                    "dynamic_npz_path": npz_path_str,
                },
            )
        robot.mit_v15.dynamics_identified_enable = True
        robot.mit_v15.dynamics_pi_phys = pi_phys_list
        robot.mit_v15.dynamics_pi_phys_hash = asset_hash
        robot.mit_v15.dynamics_coulomb_nm = fc_clamped
        robot.mit_v15.dynamics_viscous_nms_rad = fv_clamped
        robot.mit_v15.free_teach_fric_assist_scale = fric_assist_scale
        robot.mit_v15.traj_dyn_ff_enable = enable_traj_dyn_ff
        if apply_to_rt:
            try:
                rt_r = ctx.bridge.set_dynamics_model(
                    dynamics_identified_enable=True,
                    dynamics_pi_phys=pi_phys_list,
                    dynamics_pi_phys_hash=asset_hash,
                    dynamics_coulomb_nm=fc_clamped,
                    dynamics_viscous_nms_rad=fv_clamped,
                    free_teach_fric_assist_scale=fric_assist_scale,
                    traj_dyn_ff_enable=enable_traj_dyn_ff,
                )
                applied_to_rt = bool(rt_r.get("ok"))
            except Exception:
                applied_to_rt = False
        profile_persisted = bool(ctx.persist_profile())

    return PluginResult(
        ok=accepted,
        summary=(
            f"阶段二物理可行性 SDP 全动力学辨识{'完成' if accepted else '未通过验收'}"
            f"（{'两阶段锁定重力' if dyn_res['two_stage'] else '联合全动力学'} · cond={suff['cond_norm']} · "
            f"验证 RMSE={val_overall['rmse_nm']:.4f} Nm · R²={val_r2:.4f} · "
            f"M(q)正定={spd_info['n_spd']}/{spd_info['n_poses']} · fc={fc_clamped}）"
        ),
        data={
            "phase": "full_collect_and_id",
            "accepted": accepted,
            "two_stage": bool(dyn_res["two_stage"]),
            "applied_to_rt": applied_to_rt,
            "profile_persisted": profile_persisted,
            "data_sufficiency": suff,
            "spd_info": spd_info,
            "train_metrics": dyn_res["train_metrics"],
            "val_metrics": dyn_res["val_metrics"],
            "val_cad_metrics": dyn_res["val_cad_metrics"],
            "fv_nms_rad": fv_clamped,
            "fc_nm": fc_clamped,
            "pi_phys_len": len(pi_phys_list),
            "yaml_path": yaml_path_str,
            "dynamic_npz_path": npz_path_str,
        },
        error="" if accepted else "dynamic_sdp_gate_failed",
    )


def _run_gravity_comp_test_plugin(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Automated multi-pose zero-stiffness gravity-compensation hover test verifying sag/rise with anti-drop lock."""
    robot = ctx.profile.primary_robot()
    dry_run = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN
    has_single_override = bool(params.get("test_pose_rad"))
    default_hover_s = 5.0 if has_single_override else 3.5
    hover_duration_s = float(np.clip(float(params.get("hover_duration_s", default_hover_s)), 0.3, 10.0))
    pass_sag_deg = float(params.get("pass_sag_deg", 2.5))
    pass_drop_mm = float(params.get("pass_drop_mm", 15.0))
    pass_rise_mm = float(params.get("pass_rise_mm", max(pass_drop_mm, 20.0)))
    abort_sag_deg = float(params.get("abort_sag_deg", 8.0))
    abort_drop_mm = float(params.get("abort_drop_mm", 40.0))
    max_speed = min(float(params.get("max_speed_rad_s", 0.30)), 0.35)

    dyn = _build_pinocchio_model(robot)
    if ctx.bridge.backend_name == "real":
        pass_sag_deg, pass_drop_mm = min(2.5, pass_sag_deg), min(15., pass_drop_mm)
        pass_rise_mm = min(20.0, pass_rise_mm)
        abort_sag_deg, abort_drop_mm = min(8., abort_sag_deg), min(40., abort_drop_mm)
    if not all(math.isfinite(x) and x > 0 for x in (pass_sag_deg, pass_drop_mm, pass_rise_mm, abort_sag_deg, abort_drop_mm, hover_duration_s, max_speed)):
        raise ValueError("无效悬停测试阈值")
    if has_single_override:
        candidates = [("自定义测试位", params["test_pose_rad"])]
    else:
        raw_list = params.get("test_poses_rad")
        if isinstance(raw_list, list) and raw_list:
            candidates: list[tuple[str, list[float] | np.ndarray]] = [
                (f"姿态 {i + 1}", row) for i, row in enumerate(raw_list)
            ]
        else:
            candidates = list(HOVER_TEST_DEFAULT_POSES)
    if params.get("_planned_legs") is not None:
        test_poses = [validate_hover_poses(dyn, [c], safety_cfg=robot.safety_shield)[0] for c in candidates]
    else:
        test_poses = validate_hover_poses(dyn, candidates, safety_cfg=robot.safety_shield)
    if len(test_poses) != len(candidates) and (has_single_override or params.get("test_poses_rad")):
        return PluginResult(ok=False, summary="验证姿态或过渡路径不安全", error="invalid_hover_plan")

    st0 = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    q_start = np.asarray(st0.q_act_rad[:6], dtype=np.float64)
    preview: list[list[float]] = []
    prev_p = q_start
    for _, q_target in test_poses:
        preview.extend(_smooth_interp(prev_p, q_target, steps=18))
        prev_p = q_target

    is_real_hw = ctx.bridge.backend_name == "real"
    planned_legs = params.get("_planned_legs")
    live_checker = None
    if is_real_hw and not dry_run:
        live_checker = MuJoCoSelfCollisionChecker(dyn, robot.assets.mjcf, safety_cfg=robot.safety_shield, for_runtime=True)
    if is_real_hw and not dry_run and planned_legs is None:
        planned_legs = []
        prev = q_start
        for idx_t, (_, target) in enumerate(test_poses):
            planned_legs.append(plan_leg(None, live_checker, prev, target, max_speed, allow_start_at_limit=(idx_t == 0)))
            prev = target
    active_scales = [round(float(x), 4) for x in robot.mit_v15.gravity_ff_scale[:6]]
    active_bias = [round(float(x), 4) for x in robot.mit_v15.gravity_ff_bias_nm[:6]]
    active_pdelta = [round(float(x), 5) for x in robot.mit_v15.gravity_payload_delta_inertial[:4]]
    active_sdelta = [round(float(x), 6) for x in getattr(robot.mit_v15, "gravity_static_delta", [])]
    active_sdelta_hash = str(getattr(robot.mit_v15, "gravity_static_delta_hash", "") or "")
    sd_vec_active = dyn.resolve_static_delta(active_sdelta, active_sdelta_hash) if hasattr(dyn, "resolve_static_delta") else None
    sdelta_active_flag = sd_vec_active is not None

    if dry_run:
        return PluginResult(
            ok=True,
            summary=(
                f"重力补偿 {len(test_poses)} 姿态悬停自测轨迹已生成影子预演（每姿悬停 {hover_duration_s:.1f}s，"
                f"防摔/防上飘门槛 {abort_sag_deg:.1f}°）"
            ),
            data={
                "dry_run": True,
                "poses_planned": len(test_poses),
                "test_poses": [{"label": lbl, "q_rad": [round(float(x), 4) for x in q]} for lbl, q in test_poses],
                "test_pose_rad": [round(float(x), 4) for x in test_poses[0][1]],
                "hover_duration_s": hover_duration_s,
                "pass_sag_deg": pass_sag_deg,
                "abort_sag_deg": abort_sag_deg,
                "active_gravity_ff_scale": active_scales,
                "active_gravity_ff_bias_nm": active_bias,
                "active_gravity_payload_delta_inertial": active_pdelta,
                "active_gravity_static_delta_active": sdelta_active_flag,
                "active_gravity_model_mode": str(getattr(robot.mit_v15, "gravity_model_mode", "legacy")),
            },
            shadow_trajectory=preview,
        )

    blocked = _check_real_hw_ready(ctx, "重力补偿悬停自测")
    if blocked is not None:
        return blocked

    seg_steps = 24 if is_real_hw else 6
    # Mock and hardware must honour the same ceiling. Raising mock to .95 rad/s
    # made the wrist exceed the predicted stopping envelope under CPU load.
    move_speed = max_speed
    rt_daemon = getattr(ctx.bridge, "rt_daemon", None)
    mock_backend = getattr(rt_daemon, "backend", None) if rt_daemon is not None else None
    use_mock_grav_load = bool(
        ctx.bridge.backend_name == "mock"
        and mock_backend is not None
        and hasattr(mock_backend, "inject_external_torque")
    )
    pdelta_vec = np.clip(
        np.asarray(active_pdelta, dtype=np.float64),
        -np.asarray(HARD_MAX_PAYLOAD_DELTA_INERTIAL, dtype=np.float64),
        np.asarray(HARD_MAX_PAYLOAD_DELTA_INERTIAL, dtype=np.float64),
    )
    has_pdelta = bool(np.any(np.abs(pdelta_vec) > 1e-6))
    scale_vec = np.asarray(active_scales, dtype=np.float64)
    bias_vec = np.clip(
        np.asarray(active_bias, dtype=np.float64),
        -np.asarray(HARD_MAX_GRAVITY_BIAS_NM, dtype=np.float64),
        np.asarray(HARD_MAX_GRAVITY_BIAS_NM, dtype=np.float64),
    )
    bias_vec[0] = 0.0
    tau_cap_vec = np.minimum(
        np.asarray(robot.mit_v15.gravity_ff_max_nm, dtype=np.float64),
        np.asarray(HARD_MAX_GRAVITY_TAU_NM, dtype=np.float64),
    )

    pose_results: list[dict[str, Any]] = []
    overall_peak_signed_deg = [0.0] * 6
    overall_max_sag_deg = 0.0
    overall_worst_idx = 1
    overall_worst_pose_label = test_poses[0][0]
    overall_max_drop_mm = 0.0
    overall_max_rise_mm = 0.0
    overall_peak_dz_mm = 0.0
    total_hover_elapsed_s = 0.0
    total_samples = 0
    any_early_aborted = False
    first_abort_reason = ""
    cancelled = False

    prev_q = q_start
    for p_idx, (pose_label, q_test) in enumerate(test_poses, start=1):
        if ctx.cancel_event.is_set():
            cancelled = True
            break
        ctx.log_fn("info", f"正在平滑移动至悬停自测位 [{p_idx}/{len(test_poses)} · {pose_label}]…")
        legs = planned_legs[p_idx - 1] if is_real_hw else [{"q": q_test, "speed": move_speed}]
        for leg in legs:
            actual = _measured(ctx, prev_q)
            if live_checker is not None and not calibration_segment_safe(live_checker, actual, leg["q"]):
                return PluginResult(ok=False, summary=f"悬停 {p_idx} 实测路径不安全",
                                    error="unsafe_measured_path", data=_gravity_failure(ctx, f"悬停 {p_idx}"))
            seg = _smooth_interp(actual, np.asarray(leg["q"], float), steps=seg_steps)
            move_res = ctx.bridge.stream_joint_trajectory(
                seg, gripper_deg=float(st0.gripper_deg), holder="gravity_comp_test",
                mode=ControlMode.TRAJ_TRACK, max_speed_rad_s=leg["speed"], cbf_enabled=False,
                dt_s=0.02, dry_run=False, cancel_event=ctx.cancel_event,
                require_arrival=is_real_hw, wait_for_arrival=True,
                arrival_tol_rad=0.032 if is_real_hw else 0.05, wait_in_mock=True,
                check_gripper_arrival=False,
                send_vel_ff=is_real_hw,
                validate_stop_preview=is_real_hw,
                expected_safety_epoch=_gravity_epoch(ctx) if is_real_hw else None,
            )
            if not move_res.get("ok", False):
                return PluginResult(ok=False,
                    summary=f"移动至悬停测试位 [{pose_label}] 失败: {move_res.get('error', 'unknown')}",
                    error=str(move_res.get("error", "move_failed")),
                    data=_gravity_failure(ctx, p_idx, move_res))
            prev_q = np.asarray(leg["q"], float)
        prev_q = q_test
        if is_real_hw:
            settle0 = time.monotonic()
            q_quiet = 0.0
            q_prev_h: np.ndarray | None = None
            q_win_h: np.ndarray | None = None
            while time.monotonic() - settle0 < 2.5 and not ctx.cancel_event.is_set():
                st_chk = ctx.bridge.read_joint_state()
                if st_chk is not None:
                    q_now_h = np.asarray(st_chk.q_act_rad, dtype=np.float64)
                    dq_ok = float(np.max(np.abs(st_chk.dq_act_rad_s))) <= 0.30
                    step_ok = q_prev_h is not None and float(np.max(np.abs(q_now_h - q_prev_h))) <= 0.003
                    win_ok = q_win_h is None or float(np.max(np.abs(q_now_h - q_win_h))) <= 0.004
                    q_prev_h = q_now_h
                    if dq_ok and step_ok and win_ok:
                        if q_quiet <= 0.0:
                            q_quiet = time.monotonic()
                            q_win_h = q_now_h
                        elif time.monotonic() - q_quiet >= 0.15:
                            break
                    else:
                        q_quiet = 0.0
                        q_win_h = None
                time.sleep(0.03)
            else:
                return PluginResult(ok=False, summary="悬停测试位未稳定", error="settle_timeout")
        else:
            time.sleep(0.06)

        st_ref = ctx.bridge.read_joint_state() or ctx.belief.joint_state
        q_ref = np.asarray(st_ref.q_act_rad[:6], dtype=np.float64)
        if is_real_hw and np.max(np.abs(_measured(ctx, None)-q_test)) > .055:
            return PluginResult(ok=False, summary="悬停起点实测偏差过大", error="position_error")
        tcp_ref_z = float(st_ref.tcp_pos_m[2])

        # Pre-release holding torque vs live feedforward torque diagnostic while settled in HOLD_GRAVITY
        hold_tau_cmd_samples: list[np.ndarray] = []
        hold_tau_act_samples: list[np.ndarray] = []
        hold_tau_ff_samples: list[np.ndarray] = []
        n_hold_samples = 10 if is_real_hw else 3
        max_hold_polls = 16 if is_real_hw else 3
        min_hold_samples = 8 if is_real_hw else 1
        for hs_i in range(max_hold_polls):
            st_h = ctx.bridge.read_joint_state()
            if st_h is not None:
                if len(getattr(st_h, "tau_cmd_nm", [])) >= 6:
                    hold_tau_cmd_samples.append(np.asarray(st_h.tau_cmd_nm[:6], dtype=np.float64))
                if len(getattr(st_h, "tau_act_nm", [])) >= 6:
                    hold_tau_act_samples.append(np.asarray(st_h.tau_act_nm[:6], dtype=np.float64))
                if len(getattr(st_h, "tau_ff_nm", [])) >= 6:
                    hold_tau_ff_samples.append(np.asarray(st_h.tau_ff_nm[:6], dtype=np.float64))
            if len(hold_tau_act_samples) >= n_hold_samples:
                break
            if hs_i + 1 < max_hold_polls:
                time.sleep(0.04 if is_real_hw else 0.004)
        tau_cmd_med = (
            np.median(np.asarray(hold_tau_cmd_samples, dtype=np.float64), axis=0)
            if hold_tau_cmd_samples
            else np.zeros(6, dtype=np.float64)
        )
        tau_act_med = (
            np.median(np.asarray(hold_tau_act_samples, dtype=np.float64), axis=0)
            if hold_tau_act_samples
            else np.zeros(6, dtype=np.float64)
        )
        tau_ff_live_med = (
            np.median(np.asarray(hold_tau_ff_samples, dtype=np.float64), axis=0)
            if hold_tau_ff_samples
            else np.zeros(6, dtype=np.float64)
        )
        tau_sb_ref = (
            dyn.eval_static_base_gravity(q_ref, robot.mit_v15)
            if hasattr(dyn, "eval_static_base_gravity")
            else None
        )
        if tau_sb_ref is not None:
            tau_ff_exp = tau_sb_ref.copy()
        else:
            tau_static_ref = (
                dyn.static_delta_tau(q_ref, sd_vec_active) if sd_vec_active is not None else np.zeros(6, dtype=np.float64)
            )
            tau_ff_exp = (dyn.gravity(q_ref) + tau_static_ref) * scale_vec + bias_vec
            if has_pdelta:
                tau_ff_exp = tau_ff_exp + dyn.payload_gravity_regressor(q_ref) @ pdelta_vec
        tau_ff_exp = np.clip(tau_ff_exp, -tau_cap_vec, tau_cap_vec)
        tau_ff_exp[0] = 0.0
        if float(np.max(np.abs(tau_ff_live_med[1:5]))) > 0.05:
            tau_ff_exp = tau_ff_live_med.copy()
            tau_ff_exp[0] = 0.0

        # Prefer tau_act_nm for kp=216 pre-release warning (avoids quantization error on J2/J3), fallback to tau_cmd_nm
        if float(np.max(np.abs(tau_act_med[1:5]))) > 0.05:
            tau_hold_med = tau_act_med
            hold_torque_source = "tau_act_nm"
        else:
            tau_hold_med = tau_cmd_med
            hold_torque_source = "tau_cmd_nm"

        hold_err_vec = tau_ff_exp - tau_hold_med
        hold_vs_ff_err_nm = [round(float(hold_err_vec[j]), 3) for j in range(6)]
        worst_pitch_idx = 1 + int(np.argmax(np.abs(hold_err_vec[1:4])))
        ctx.log_fn(
            "info",
            f"[释放前校验 · {pose_label}] 源={hold_torque_source} · J2={hold_err_vec[1]:+.2f} "
            f"(act={tau_act_med[1]:+.2f}, cmd={tau_cmd_med[1]:+.2f}, ff={tau_ff_exp[1]:+.2f}) · "
            f"J3={hold_err_vec[2]:+.2f} · J4={hold_err_vec[3]:+.2f} · J5={hold_err_vec[4]:+.2f} Nm",
        )
        predicted_drift = "balanced"
        if float(abs(hold_err_vec[worst_pitch_idx])) > 0.25 and (is_real_hw or float(np.max(np.abs(tau_hold_med[1:5]))) > 0.05):
            _, _, J_ref = dyn.fk_and_jacobian(q_ref)
            dz_pred = float(J_ref[2, worst_pitch_idx]) * float(hold_err_vec[worst_pitch_idx])
            predicted_drift = "upward" if dz_pred > 0.0 else "downward"
            dir_zh = "上飘" if dz_pred > 0.0 else "下坠"
            ctx.log_fn(
                "warn",
                f"[预检预警 · {pose_label}] J{worst_pitch_idx + 1} 保位实测({hold_torque_source}) {tau_hold_med[worst_pitch_idx]:+.2f} Nm "
                f"vs 前馈 {tau_ff_exp[worst_pitch_idx]:+.2f} Nm（偏差 {hold_err_vec[worst_pitch_idx]:+.2f} Nm，预计{dir_zh}）",
            )

        if is_real_hw:
            pre_pos_err = float(np.max(np.abs(_measured(ctx, q_test) - q_test)))
            pre_tau_err = float(np.max(np.abs(hold_err_vec[1:5])))
            pre_fail_reasons: list[str] = []
            if len(hold_tau_act_samples) < min_hold_samples:
                pre_fail_reasons.append(f"samples={len(hold_tau_act_samples)}<{min_hold_samples}")
            if pre_tau_err > 1.35:
                pre_fail_reasons.append(f"hold_err={pre_tau_err:.2f}Nm>1.35Nm")
            if pre_pos_err > 0.055:
                pre_fail_reasons.append(f"pos_err={pre_pos_err:.3f}rad>0.055rad")
            if pre_fail_reasons:
                reason_str = ", ".join(pre_fail_reasons)
                ctx.log_fn("warn", f"[悬停预检拦截 · {pose_label}] {reason_str}")
                return PluginResult(
                    ok=False,
                    summary=f"悬停前位置或保位力矩偏差过大，禁止释放 ({reason_str})",
                    error="hover_precheck",
                )
        ctx.log_fn(
            "info",
            f"切换至零刚度重力补偿悬停 [{p_idx}/{len(test_poses)} · {pose_label}]（{hover_duration_s:.1f}s），请勿触碰机械臂…",
        )

        pose_peak_deg = [0.0] * 6
        pose_max_sag = 0.0
        pose_worst_idx = 1
        pose_drop_mm = 0.0
        pose_rise_mm = 0.0
        pose_peak_dz_mm = 0.0
        pose_aborted = False
        pose_abort_reason = ""
        pose_elapsed = 0.0
        pose_samples = 0

        def _apply_mock_grav(q_eval: np.ndarray) -> None:
            if not use_mock_grav_load or mock_backend is None:
                return
            g_sb = (
                dyn.eval_static_base_gravity(q_eval, robot.mit_v15, scale_override=[0.0, 1.0, 1.0, 1.0, 1.0, 0.0])
                if hasattr(dyn, "eval_static_base_gravity")
                else None
            )
            if g_sb is not None:
                g_cur = g_sb.copy()
            else:
                g_cur = dyn.gravity(q_eval)
                if has_pdelta:
                    g_cur = g_cur + dyn.payload_gravity_regressor(q_eval) @ pdelta_vec
                if sd_vec_active is not None:
                    g_cur = g_cur + dyn.static_delta_tau(q_eval, sd_vec_active)
            g_cur[0] = 0.0
            mock_backend.inject_external_torque = -g_cur

        _apply_mock_grav(q_ref)
        if is_real_hw:
            ctx.bridge.set_free_teach(True, holder="gravity_comp_test", require_enabled=True,
                                      expected_safety_epoch=_gravity_epoch(ctx))
        else:
            ctx.bridge.set_free_teach(True, holder="gravity_comp_test")
        last_hover_ns = 0
        try:
            t_start = time.monotonic()
            next_log_s = 1.0
            while True:
                pose_elapsed = time.monotonic() - t_start
                if ctx.cancel_event.is_set():
                    cancelled = True
                    break
                sf = ctx.bridge.get_safety_status()
                if is_real_hw and _gravity_epoch(ctx) is not None and sf.safety_fault_epoch != _gravity_epoch(ctx):
                    pose_aborted = True
                    pose_abort_reason = "悬停期间保护状态已变化，禁止续跑"
                    break
                if sf.estop_latched or sf.m6_fault_latched:
                    pose_aborted = True
                    pose_abort_reason = f"[{pose_label}] 安全保护触发（E-Stop={sf.estop_latched}, M6={sf.m6_reason}），已立即锁定保位"
                    ctx.log_fn("warn", pose_abort_reason)
                    break

                st_now = ctx.bridge.read_joint_state()
                if is_real_hw and (sf.active_mode != ControlMode.FREE_TEACH or st_now is None or
                        not st_now.motors_enabled or st_now.monotonic_ns <= last_hover_ns or
                        not 0 <= time.monotonic_ns()-st_now.monotonic_ns < 100_000_000):
                    pose_aborted = True
                    pose_abort_reason = "悬停已中止或关节反馈过期"
                    break
                st_now = st_now or ctx.belief.joint_state
                last_hover_ns = st_now.monotonic_ns
                _apply_mock_grav(np.asarray(st_now.q_act_rad[:6], dtype=np.float64))
                dq_deg = np.rad2deg(np.asarray(st_now.q_act_rad[:6], dtype=np.float64) - q_ref)
                pose_samples += 1
                for j in range(6):
                    dj = float(dq_deg[j])
                    if abs(dj) > abs(pose_peak_deg[j]):
                        pose_peak_deg[j] = round(dj, 3)
                    if abs(dj) > abs(overall_peak_signed_deg[j]):
                        overall_peak_signed_deg[j] = round(dj, 3)

                abs_dq = np.abs(dq_deg)
                cur_max_idx = int(np.argmax(abs_dq))
                cur_max_deg = float(abs_dq[cur_max_idx])
                if cur_max_deg >= pose_max_sag:
                    pose_max_sag = cur_max_deg
                    pose_worst_idx = cur_max_idx
                if cur_max_deg >= overall_max_sag_deg:
                    overall_max_sag_deg = cur_max_deg
                    overall_worst_idx = cur_max_idx
                    overall_worst_pose_label = pose_label

                cur_dz_mm = (float(st_now.tcp_pos_m[2]) - tcp_ref_z) * 1000.0
                cur_drop_mm = max(0.0, -cur_dz_mm)
                cur_rise_mm = max(0.0, cur_dz_mm)
                pose_drop_mm = max(pose_drop_mm, cur_drop_mm)
                pose_rise_mm = max(pose_rise_mm, cur_rise_mm)
                if abs(cur_dz_mm) >= abs(pose_peak_dz_mm):
                    pose_peak_dz_mm = cur_dz_mm
                overall_max_drop_mm = max(overall_max_drop_mm, cur_drop_mm)
                overall_max_rise_mm = max(overall_max_rise_mm, cur_rise_mm)
                if abs(cur_dz_mm) >= abs(overall_peak_dz_mm):
                    overall_peak_dz_mm = cur_dz_mm

                if cur_max_deg >= abort_sag_deg or cur_drop_mm >= abort_drop_mm or cur_rise_mm >= abort_drop_mm:
                    pose_aborted = True
                    signed_j = float(dq_deg[cur_max_idx])
                    if cur_rise_mm > cur_drop_mm or (cur_drop_mm < 2.0 and cur_max_deg >= abort_sag_deg):
                        pose_abort_reason = (
                            f"[{pose_label}] 过补偿上飘超安全阈值（J{cur_max_idx + 1} 偏移 {signed_j:+.2f}° / TCP 上飘 +{cur_rise_mm:.1f} mm），"
                            "已立即切回高刚度保位"
                        )
                    else:
                        pose_abort_reason = (
                            f"[{pose_label}] 下坠超安全阈值（J{cur_max_idx + 1} 偏移 {signed_j:+.2f}° / TCP 垂降 {cur_drop_mm:.1f} mm），"
                            "已立即切回高刚度保位防摔"
                        )
                    ctx.log_fn("warn", pose_abort_reason)
                    break

                if pose_elapsed >= next_log_s:
                    dz_label = (
                        f"TCP 上飘 +{pose_rise_mm:.1f} mm"
                        if pose_rise_mm > pose_drop_mm
                        else f"TCP 垂降 {pose_drop_mm:.1f} mm"
                    )
                    ctx.log_fn(
                        "info",
                        f"悬停自测 [{pose_label}] {min(pose_elapsed, hover_duration_s):.1f}/{hover_duration_s:.1f}s · "
                        f"最大漂移 {pose_max_sag:.2f}° (J{pose_worst_idx + 1}) · {dz_label}",
                    )
                    next_log_s += 1.0

                if pose_elapsed >= hover_duration_s:
                    break
                time.sleep(0.04)
        finally:
            if use_mock_grav_load and mock_backend is not None:
                mock_backend.inject_external_torque = np.zeros(6, dtype=np.float64)
            try:
                ctx.bridge.set_free_teach(False)
            except Exception:
                ctx.bridge.trigger_estop("hover_release_failed")
                raise

        total_hover_elapsed_s += pose_elapsed
        total_samples += pose_samples
        pose_passed = (
            (not cancelled)
            and pose_samples > 0
            and (not pose_aborted)
            and (pose_max_sag <= pass_sag_deg)
            and (pose_drop_mm <= pass_drop_mm)
            and (pose_rise_mm <= pass_rise_mm)
        )
        pose_results.append(
            {
                "pose_idx": p_idx,
                "label": pose_label,
                "q_target_rad": [round(float(x), 4) for x in q_test],
                "hover_elapsed_s": round(pose_elapsed, 2),
                "max_sag_deg": round(pose_max_sag, 3),
                "worst_joint": f"J{pose_worst_idx + 1}",
                "per_joint_drift_deg": pose_peak_deg,
                "tcp_drop_mm": round(pose_drop_mm, 2),
                "tcp_rise_mm": round(pose_rise_mm, 2),
                "peak_tcp_dz_mm": round(pose_peak_dz_mm, 2),
                "hold_vs_ff_err_nm": hold_vs_ff_err_nm,
                "hold_torque_source": hold_torque_source,
                "tau_hold_med_nm": [round(float(v), 3) for v in tau_hold_med],
                "tau_hold_act_med_nm": [round(float(v), 3) for v in tau_act_med],
                "tau_ff_expected_nm": [round(float(v), 3) for v in tau_ff_exp],
                "predicted_drift": predicted_drift,
                "passed": pose_passed,
                "early_aborted": pose_aborted,
                "early_abort_reason": pose_abort_reason,
            }
        )
        if pose_aborted:
            any_early_aborted = True
            if not first_abort_reason:
                first_abort_reason = pose_abort_reason
            break
        if cancelled or not pose_passed:
            break

    max_sag_deg = round(overall_max_sag_deg, 3)
    max_tcp_drop_mm = round(overall_max_drop_mm, 2)
    max_tcp_rise_mm = round(overall_max_rise_mm, 2)
    peak_tcp_dz_mm = round(overall_peak_dz_mm, 2)
    hover_elapsed_s = round(total_hover_elapsed_s, 2)
    worst_joint = f"J{overall_worst_idx + 1}"
    poses_tested = len(pose_results)
    poses_passed = sum(1 for pr in pose_results if pr["passed"])

    base_data = {
        "dry_run": False,
        "poses_planned": len(test_poses),
        "poses_tested": poses_tested,
        "poses_passed": poses_passed,
        "worst_pose_label": overall_worst_pose_label,
        "pose_results": pose_results,
        "hover_elapsed_s": hover_elapsed_s,
        "hover_duration_s": hover_duration_s,
        "samples": total_samples,
        "max_sag_deg": max_sag_deg,
        "worst_joint": worst_joint,
        "per_joint_drift_deg": overall_peak_signed_deg,
        "tcp_drop_mm": max_tcp_drop_mm,
        "tcp_rise_mm": max_tcp_rise_mm,
        "peak_tcp_dz_mm": peak_tcp_dz_mm,
        "pass_sag_deg": pass_sag_deg,
        "pass_drop_mm": pass_drop_mm,
        "abort_sag_deg": abort_sag_deg,
        "early_aborted": any_early_aborted,
        "early_abort_reason": first_abort_reason,
        "active_gravity_ff_scale": active_scales,
        "active_gravity_ff_bias_nm": active_bias,
        "active_gravity_payload_delta_inertial": active_pdelta,
        "active_gravity_static_delta_active": sdelta_active_flag,
        "test_pose_rad": [round(float(x), 4) for x in test_poses[0][1]],
    }

    # Only mark gravity stale on an actual hover failure/abort, never on benign user cancellation.
    if is_real_hw and (not cancelled) and (any_early_aborted or poses_passed != len(test_poses)):
        robot.calibration_status.gravity_stale = True
        robot.calibration_status.gravity_verified_digest = ""
        if params.get("_field_check"):
            runtime = _gravity_runtime_snapshot(ctx)
            changed = ctx.bridge.set_gravity_scale(**runtime["gravity"], gravity_stale=True,
                                                  gravity_verified_digest="")
            if not changed.get("ok"):
                ctx.bridge.trigger_estop("gravity_field_invalidation_failed")
                raise RuntimeError("无法锁定未通过悬停检查的重力参数")
        else:
            _apply_gravity(ctx, robot.mit_v15, True, verified_digest="")
    if cancelled:
        return PluginResult(
            ok=False,
            summary="重力补偿悬停自测已取消，机械臂已安全恢复高刚度 HOLD_GRAVITY 保位",
            error="cancelled",
            data={**base_data, "passed": False, "diagnosis": "人工取消测试，已安全锁定当前位置。"},
            shadow_trajectory=preview,
        )

    passed = (
        (not any_early_aborted)
        and (poses_tested == len(test_poses))
        and (poses_passed == len(test_poses))
    )
    aborted_pose_res = next((pr for pr in pose_results if pr.get("early_aborted")), None)
    abort_direction = ""
    upward_dominant = max_tcp_rise_mm > max_tcp_drop_mm and max_tcp_rise_mm >= 2.0
    worst_pose_res = next((pr for pr in reversed(pose_results) if pr["label"] == overall_worst_pose_label), pose_results[-1] if pose_results else None)
    hold_err_desc = ""
    if worst_pose_res and isinstance(worst_pose_res.get("hold_vs_ff_err_nm"), list):
        herr = worst_pose_res["hold_vs_ff_err_nm"]
        if len(herr) > overall_worst_idx:
            hold_err_desc = f"，释放前 {worst_joint} 前馈偏差 {float(herr[overall_worst_idx]):+.2f} Nm"

    if passed:
        diagnosis = (
            f"全部 {poses_passed}/{len(test_poses)} 个姿态悬停自测通过（总计 {hover_elapsed_s:.1f}s），"
            f"最差姿态「{overall_worst_pose_label}」最大漂移仅 {max_sag_deg:.2f}° ({worst_joint})、"
            f"TCP 垂降 {max_tcp_drop_mm:.1f} mm / 上飘 +{max_tcp_rise_mm:.1f} mm{hold_err_desc}，全工作区平衡良好。"
        )
        summary = (
            f"重力补偿 {poses_passed}/{len(test_poses)} 姿态悬停自测通过（最差「{overall_worst_pose_label}」"
            f"{max_sag_deg:.2f}° @ {worst_joint}，TCP 垂降 {max_tcp_drop_mm:.1f} mm）"
        )
    elif any_early_aborted:
        ref_pr = aborted_pose_res or worst_pose_res or {}
        ref_label = str(ref_pr.get("label", overall_worst_pose_label))
        ref_worst_j = str(ref_pr.get("worst_joint", worst_joint))
        ref_worst_idx = (
            max(0, min(5, int(ref_worst_j[1:]) - 1))
            if ref_worst_j.startswith("J") and ref_worst_j[1:].isdigit()
            else overall_worst_idx
        )
        ref_rise_mm = float(ref_pr.get("tcp_rise_mm", max_tcp_rise_mm))
        ref_drop_mm = float(ref_pr.get("tcp_drop_mm", max_tcp_drop_mm))
        ref_max_sag = float(ref_pr.get("max_sag_deg", max_sag_deg))
        ref_drift_arr = ref_pr.get("per_joint_drift_deg") or overall_peak_signed_deg
        ref_signed_deg = float(ref_drift_arr[ref_worst_idx]) if len(ref_drift_arr) > ref_worst_idx else overall_peak_signed_deg[overall_worst_idx]
        ref_herr_desc = hold_err_desc
        if isinstance(ref_pr.get("hold_vs_ff_err_nm"), list) and len(ref_pr["hold_vs_ff_err_nm"]) > ref_worst_idx:
            ref_herr_desc = f"，释放前 {ref_worst_j} 前馈偏差 {float(ref_pr['hold_vs_ff_err_nm'][ref_worst_idx]):+.2f} Nm"
        is_upward_abort = bool(
            (ref_rise_mm > ref_drop_mm and ref_rise_mm >= 2.0)
            or ("上飘" in first_abort_reason)
            or (ref_drop_mm < 2.0 and ref_rise_mm > 0.5)
        )
        upward_dominant = is_upward_abort
        abort_direction = "upward" if is_upward_abort else "downward"
        if is_upward_abort:
            diagnosis = (
                f"{first_abort_reason}。说明「{ref_label}」下 {ref_worst_j} 存在过补偿{ref_herr_desc}"
                f"（请重跑 16 姿态双向自动辨识或在手动拖拽测试中将 {ref_worst_j} 下调 -0.02），已中止后续姿态。"
            )
            summary = f"重力补偿悬停自测在「{ref_label}」触发防上飘保护（{ref_worst_j} 偏移 {ref_signed_deg:+.2f}°，TCP 上飘 +{ref_rise_mm:.1f} mm）"
        else:
            diagnosis = (
                f"{first_abort_reason}{ref_herr_desc}。请检查 {ref_worst_j} 对应补偿或重跑 16 姿态双向重力/负载辨识，已中止后续姿态。"
            )
            summary = f"重力补偿悬停自测在「{ref_label}」触发防摔保护（{ref_worst_j} 漂移 {ref_max_sag:.2f}° / TCP 垂降 {ref_drop_mm:.1f} mm）"
    else:
        dz_desc = f"TCP 上飘 +{max_tcp_rise_mm:.1f} mm" if upward_dominant else f"TCP 垂降 {max_tcp_drop_mm:.1f} mm"
        diagnosis = (
            f"{poses_passed}/{poses_tested} 个姿态达标，最差姿态「{overall_worst_pose_label}」"
            f"最大漂移 {max_sag_deg:.2f}° ({worst_joint}，偏移 {overall_peak_signed_deg[overall_worst_idx]:+.2f}°) / {dz_desc}{hold_err_desc} "
            f"超出门槛（≤{pass_sag_deg:.1f}° / ≤{pass_drop_mm:.0f} mm），建议重新执行 16 姿态双向重力与负载辨识。"
        )
        summary = f"重力补偿悬停自测 {poses_passed}/{poses_tested} 通过（最差「{overall_worst_pose_label}」{max_sag_deg:.2f}° @ {worst_joint}，{dz_desc}）"

    base_data["abort_direction"] = abort_direction

    return PluginResult(
        ok=passed,
        error="" if passed else "hover_protection" if any_early_aborted else "hover_failed",
        summary=summary,
        data={**base_data, "passed": passed, "diagnosis": diagnosis},
        shadow_trajectory=preview,
    )


_HANDEYE_HOOKS_LOCK = threading.RLock()
_HANDEYE_RUNTIME_HOOKS: dict[str, Any] = {
    "on_progress": None,
    "on_sample": None,
    "on_result": None,
}


def set_handeye_runtime_hooks(
    *,
    on_progress: Any = None,
    on_sample: Any = None,
    on_result: Any = None,
) -> None:
    """Register Gateway callbacks so autonomous hand-eye calibration streams live progress & samples."""
    with _HANDEYE_HOOKS_LOCK:
        _HANDEYE_RUNTIME_HOOKS["on_progress"] = on_progress
        _HANDEYE_RUNTIME_HOOKS["on_sample"] = on_sample
        _HANDEYE_RUNTIME_HOOKS["on_result"] = on_result


def _notify_handeye_hook(key: str, payload: dict[str, Any]) -> None:
    with _HANDEYE_HOOKS_LOCK:
        fn = _HANDEYE_RUNTIME_HOOKS.get(key)
    if callable(fn):
        try:
            fn(payload)
        except Exception:
            pass


def _fk_check_handeye_pose(
    dyn: Any,
    q: np.ndarray,
    *,
    min_tcp_z_m: float = 0.06,
    max_radius_m: float = 0.41,
    min_manipulability: float = 0.0025,
) -> bool:
    """Verify joint limits, safe tabletop TCP height, reach radius, and manipulability via Pinocchio FK."""
    q_arr = np.asarray(q, dtype=np.float64).reshape(6)
    if np.any(q_arr < _SAFE_Q_MIN - 1e-4) or np.any(q_arr > _SAFE_Q_MAX + 1e-4):
        return False
    if dyn is None:
        return True
    try:
        jac = None
        if hasattr(dyn, "fk_and_jacobian"):
            tcp_pos, _, jac = dyn.fk_and_jacobian(q_arr)
        elif hasattr(dyn, "forward_kinematics"):
            tcp_pos, _ = dyn.forward_kinematics(q_arr)
        else:
            return True
        if float(tcp_pos[2]) < float(min_tcp_z_m):
            return False
        if math.hypot(float(tcp_pos[0]), float(tcp_pos[1])) > float(max_radius_m):
            return False
        if jac is not None:
            manip = math.sqrt(max(0.0, float(np.linalg.det(jac @ jac.T))))
            if manip < float(min_manipulability):
                return False
        return True
    except Exception:
        return False


def _run_auto_handeye_plugin(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Autonomous anchor-based multi-view ArUco hand-eye calibration (supports both Eye-in-Hand and Eye-to-Hand)."""
    robot = ctx.profile.primary_robot()
    mode_raw = str(params.get("mode", "eye_in_hand")).strip().lower()
    mode: Literal["eye_in_hand", "eye_to_hand"] = "eye_to_hand" if mode_raw in ("eye_to_hand", "eth") else "eye_in_hand"
    cam_id = str(params.get("cam_id", "")).strip() or ("front_rgb" if mode == "eye_to_hand" else "wrist_rgbd")
    marker_size_m = float(params.get("marker_size_m", 0.05))
    aruco_dict = str(params.get("aruco_dict", "DICT_4X4_50"))
    max_speed = min(float(params.get("max_speed_rad_s", 0.35)), 0.45)
    dry_run = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN
    force_save = bool(params.get("force_save", False)) and ctx.bridge.backend_name != "real"

    st0 = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    q_start = np.asarray(st0.q_act_rad, dtype=np.float64)

    # Default elevated observation poses:
    # - EIH: pitched down (-j4) with same-sign (j1, j5) inward orbit looking at ~40cm front workbench
    # - ETH: elevated arm presentation with diverse wrist orientations avoiding near-singularities
    if mode == "eye_in_hand":
        q_obs_default = _clamp_safe_q(np.array([0.0, 0.72, 0.90, -0.96, 0.0, 0.0]))
        candidate_offsets = [
            [0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
            [0.24, 0.04, -0.02, -0.04, 0.26, 0.42],
            [-0.24, 0.04, -0.02, -0.04, -0.26, -0.42],
            [0.00, -0.14, 0.10, -0.14, 0.00, 0.55],
            [0.00, 0.16, -0.10, 0.14, 0.00, -0.55],
            [0.28, -0.08, 0.08, -0.10, 0.30, -0.38],
            [-0.28, -0.08, 0.08, -0.10, -0.30, 0.38],
            [0.20, 0.14, -0.08, 0.08, 0.22, 0.60],
            [-0.20, 0.14, -0.08, 0.08, -0.22, -0.60],
            [-0.14, -0.06, 0.06, -0.06, -0.16, 0.25],
        ]
    else:
        q_obs_default = _clamp_safe_q(np.array([0.0, 0.60, 0.80, -0.22, 0.0, 0.0]))
        candidate_offsets = [
            [0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
            [-0.25, -0.04, 0.04, 0.18, -0.25, 0.35],
            [0.25, -0.04, 0.04, -0.22, 0.25, -0.35],
            [-0.20, 0.12, -0.12, -0.24, 0.28, 0.42],
            [0.20, 0.12, -0.12, 0.22, -0.28, -0.42],
            [0.00, -0.06, 0.06, 0.20, 0.30, 0.15],
            [-0.30, 0.04, -0.04, 0.22, -0.18, -0.28],
            [0.30, 0.04, -0.04, -0.24, 0.18, 0.28],
            [-0.16, 0.08, -0.08, -0.28, -0.24, 0.48],
            [0.16, 0.08, -0.08, 0.26, 0.24, -0.48],
        ]

    # Anchor around current pose if arm is already lifted above fold-zero and currently sees the ArUco board
    from .camera_calibration import physical_camera, check_capture
    real = ctx.bridge.backend_name == "real"
    anchor = getattr(ctx.bridge, "handeye_anchor", None) if real else None
    intr = locked_id = None
    q_anchor = q_obs_default
    if real and (anchor or not dry_run):
        cam, intr = physical_camera(ctx.profile, cam_id, mode)
        if (not anchor or anchor["id"] != params.get("anchor_id")
                or anchor["key"] != (mode, cam_id, marker_size_m, aruco_dict, cam.serial, intr)
                or anchor["expires"] < time.monotonic()
                or np.max(np.abs(q_start - anchor["q"])) > .015
                or abs(st0.gripper_deg-anchor["grip"]) > 3 or ctx.bridge.mock_sensors):
            return PluginResult(ok=False, summary="初始位置或相机参数已变化，请重新拖动记录", error="anchor_required")
        q_anchor = np.asarray(anchor["q"])
        locked_id = anchor["marker_id"]
        frm = ctx.bridge.read_camera(cam_id, max_age_s=.2)
        if not frm:
            raise ValueError("当前相机无新鲜图像")
        det = detect_aruco_marker_pose(*frm, marker_size_m=marker_size_m, dict_name=aruco_dict,
                                       intrinsics=intr, marker_id=locked_id)
        check_capture(det, ctx.bridge.read_joint_state(), frm[2], locked_id)
    elif float(np.linalg.norm(q_start[:4])) > 0.25:
        frm0 = ctx.bridge.read_camera(cam_id, max_age_s=None if ctx.bridge.mock_sensors else 1.5)
        if frm0 is not None:
            try:
                det0 = detect_aruco_marker_pose(
                    frm0[0], frm0[1], frm0[2], marker_size_m=marker_size_m, dict_name=aruco_dict
                )
                if det0 and det0.get("detected"):
                    q_anchor = _clamp_safe_q(q_start)
            except Exception:
                pass

    try:
        dyn = _build_pinocchio_model(robot)
    except Exception:
        dyn = None

    min_tcp_z = float(robot.safety_shield.table_z_m) + float(robot.safety_shield.table_clearance_m) + 0.04
    max_radius_m = max(0.35, float(robot.safety_shield.workspace_max_radius_m) - 0.01)
    min_manip = max(0.002, float(robot.safety_shield.manipulability_threshold))
    safe_poses: list[np.ndarray] = []
    for off in candidate_offsets:
        cand = _clamp_safe_q(q_anchor + np.asarray(off, dtype=np.float64))
        if _fk_check_handeye_pose(
            dyn,
            cand,
            min_tcp_z_m=min_tcp_z,
            max_radius_m=max_radius_m,
            min_manipulability=min_manip,
        ):
            safe_poses.append(cand)
    if len(safe_poses) < 4:
        return PluginResult(ok=False, summary="安全手眼标定姿态不足", error="insufficient_safe_poses")

    num_poses = max(4, min(len(safe_poses), int(params.get("num_poses", 8))))
    target_poses = safe_poses[:num_poses]

    full_preview: list[list[float]] = []
    prev_q = q_start
    for tp in [*target_poses, q_anchor]:
        full_preview.extend(_smooth_interp(prev_q, tp, steps=18))
        prev_q = tp

    if anchor:
        if dyn is None or not np.isfinite(q_anchor).all() or not np.allclose(q_anchor, target_poses[0]):
            raise ValueError("拖动起点不满足 FK 安全检查，请调整姿势")
        if len(target_poses) < 6 or any(not _fk_check_handeye_pose(dyn, q, min_tcp_z_m=min_tcp_z,
                max_radius_m=max_radius_m, min_manipulability=min_manip) for q in full_preview):
            raise ValueError("路径或安全视角不足，请调整拖动起点")
        signature = (np.asarray(target_poses).tolist(), max_speed, robot.assets.compiled_hash)
        if dry_run:
            anchor["preview"] = signature
        elif anchor["preview"] != signature:
            raise ValueError("轨迹或配置已变化，请重新预演")
        else:
            ctx.bridge.handeye_anchor = None
    if dry_run:
        _notify_handeye_hook(
            "on_progress",
            {
                "active": False,
                "status": "preview",
                "mode": mode,
                "cam_id": cam_id,
                "current": num_poses,
                "total": num_poses,
                "message": f"已完成 3D 预演轨迹生成（{num_poses} 个视角），可在「3D 数字孪生」查看",
            },
        )
        return PluginResult(
            ok=True,
            summary=(
                f"自动{'眼在手外 (ETH)' if mode == 'eye_to_hand' else '眼在手上 (EIH)'}手眼标定 ({cam_id}) "
                f"FK 预检多视角轨迹已预演（{num_poses} 个非共面位姿，ArUco {aruco_dict} {marker_size_m*1000:.0f}mm）"
            ),
            data={
                "dry_run": True,
                "mode": mode,
                "cam_id": cam_id,
                "num_poses": num_poses,
                "marker_size_m": marker_size_m,
                "aruco_dict": aruco_dict,
            },
            shadow_trajectory=full_preview,
        )

    terminal_sent = False
    try:
        blocked = _check_real_hw_ready(ctx, "自动手眼标定")
        if blocked is not None:
            _notify_handeye_hook(
                "on_progress",
                {
                    "active": False,
                    "status": "failed",
                    "mode": mode,
                    "cam_id": cam_id,
                    "current": 0,
                    "total": num_poses,
                    "error": blocked.error,
                    "message": blocked.summary,
                },
            )
            terminal_sent = True
            return blocked

        cam_cfg = next((c for c in ctx.profile.cameras if c.cam_id == cam_id), None)
        cam_model = str(getattr(cam_cfg, "product_name", "") or "")
        cam_serial = str(getattr(cam_cfg, "serial", "") or "")
        t_l6_g = None
        if dyn is not None and hasattr(dyn, "model") and dyn.model.existFrame("link6") and dyn.model.existFrame("gripper_end"):
            try:
                import pinocchio as pin

                with dyn._lock:
                    q_z = pin.neutral(dyn.model)
                    pin.forwardKinematics(dyn.model, dyn.data, q_z)
                    pin.updateFramePlacements(dyn.model, dyn.data)
                    oMf_l6 = dyn.data.oMf[dyn.model.getFrameId("link6")]
                    oMf_tcp = dyn.data.oMf[dyn.model.getFrameId("gripper_end")]
                    t_l6_g = np.asarray((oMf_l6.inverse() * oMf_tcp).homogeneous, dtype=np.float64)
            except Exception:
                t_l6_g = None

        aruco_samples: list[dict[str, Any]] = []
        visited_tcp: list[list[float]] = []
        prev = q_start
        _notify_handeye_hook(
            "on_progress",
            {
                "active": True,
                "status": "running",
                "mode": mode,
                "cam_id": cam_id,
                "current": 0,
                "total": num_poses,
                "message": "已启动 FK 预检多视角手眼扫描，正在移动至第 1 个视角…",
            },
        )

        for idx, tp in enumerate(target_poses, start=1):
            if ctx.cancel_event.is_set():
                _notify_handeye_hook(
                    "on_progress",
                    {
                        "active": False,
                        "status": "cancelled",
                        "mode": mode,
                        "cam_id": cam_id,
                        "current": idx - 1,
                        "total": num_poses,
                        "message": "已被人工取消",
                    },
                )
                terminal_sent = True
                return PluginResult(ok=False, summary="自动手眼标定已被人工取消", error="cancelled")
            sf = ctx.bridge.get_safety_status()
            if sf.estop_latched or sf.m6_fault_latched:
                err_msg = f"安全保护触发（E-Stop={sf.estop_latched}, M6={sf.m6_reason}），已中止自动手眼标定"
                _notify_handeye_hook(
                    "on_progress",
                    {
                        "active": False,
                        "status": "failed",
                        "mode": mode,
                        "cam_id": cam_id,
                        "current": idx - 1,
                        "total": num_poses,
                        "error": "safety_aborted",
                        "message": err_msg,
                    },
                )
                terminal_sent = True
                return PluginResult(ok=False, summary=err_msg, error="safety_aborted")
            seg = _smooth_interp(prev, tp, steps=20)
            res = ctx.bridge.stream_joint_trajectory(
                seg,
                gripper_deg=float(st0.gripper_deg),
                holder="auto_handeye_calib",
                mode=ControlMode.TRAJ_TRACK,
                max_speed_rad_s=max_speed,
                cbf_enabled=False,
                dt_s=0.02,
                dry_run=False,
                cancel_event=ctx.cancel_event,
                require_arrival=ctx.bridge.backend_name == "real", wait_for_arrival=True,
            )
            if not res.get("ok", False):
                err_str = str(res.get("error", "stream_failed"))
                err_msg = f"手眼标定位姿 {idx}/{num_poses} 运动失败: {err_str}"
                _notify_handeye_hook(
                    "on_progress",
                    {
                        "active": False,
                        "status": "failed",
                        "mode": mode,
                        "cam_id": cam_id,
                        "current": idx - 1,
                        "total": num_poses,
                        "error": err_str,
                        "message": err_msg,
                    },
                )
                terminal_sent = True
                return PluginResult(ok=False, summary=err_msg, error=err_str)
            prev = tp
            # Settle vibration before capturing crisp ArUco frame
            time.sleep(0.45 if ctx.bridge.backend_name == "real" else 0.05)

            st_now = ctx.bridge.read_joint_state() or ctx.belief.joint_state
            visited_tcp.append(list(st_now.tcp_pos_m))
            det = None
            for _ in range(5):
                frm = ctx.bridge.read_camera(cam_id, max_age_s=None if ctx.bridge.mock_sensors else 1.5)
                if frm is not None:
                    rgb, depth_m, meta = frm
                    try:
                        det = detect_aruco_marker_pose(
                            rgb,
                            depth_m,
                            meta,
                            marker_size_m=marker_size_m,
                            dict_name=aruco_dict, marker_id=locked_id, intrinsics=intr,
                        )
                        if real:
                            st_now = ctx.bridge.read_joint_state()
                            check_capture(det, st_now, meta, locked_id, aruco_samples)
                    except Exception as exc:
                        ctx.log_fn("warn", f"视角 {idx} 补采：{exc}")
                        det = None
                    if det is not None and det.get("detected"):
                        break
                time.sleep(0.08)

            if det is not None and det.get("detected"):
                aligned_idx = len(aruco_samples) + 1
                sample_item = {
                    "sample_idx": aligned_idx,
                    "pose_idx": idx,
                    "q_act_rad": list(st_now.q_act_rad),
                    "tcp_pos_m": list(st_now.tcp_pos_m),
                    "tcp_quat_wxyz": list(st_now.tcp_quat_wxyz),
                    "marker_detected": True,
                    "marker_id": det.get("marker_id"),
                    "marker_cam_xyz": det["marker_cam_xyz"],
                    "marker_cam_quat_wxyz": det["marker_cam_quat_wxyz"],
                    "depth_refined": bool(det.get("depth_refined", False)),
                    "sharpness": float(det.get("sharpness", 0.0)),
                    "area_ratio": float(det.get("area_ratio", 0.0)),
                    "marker_size_m": marker_size_m,
                    "dict_name": aruco_dict,
                }
                aruco_samples.append(sample_item)
                _notify_handeye_hook(
                    "on_sample",
                    {
                        "cam_id": cam_id,
                        "mode": mode,
                        "label": f"auto_{aligned_idx}",
                        "marker_info": det,
                        "source": "auto",
                        "q_act_rad": list(st_now.q_act_rad),
                        "tcp_pos_m": list(st_now.tcp_pos_m),
                        "tcp_quat_wxyz": list(st_now.tcp_quat_wxyz),
                    },
                )
                ctx.log_fn(
                    "info",
                    f"手眼标定位姿 {idx}/{num_poses}: ArUco ID={det.get('marker_id')} 检出 ✓ (累计 {len(aruco_samples)} 组)",
                )
            else:
                ctx.log_fn("warn", f"手眼标定位姿 {idx}/{num_poses}: 未检测到 ArUco ({aruco_dict}) 标定板")
            _notify_handeye_hook(
                "on_progress",
                {
                    "active": True,
                    "status": "running",
                    "mode": mode,
                    "cam_id": cam_id,
                    "current": idx,
                    "total": num_poses,
                    "message": f"已完成视角 {idx}/{num_poses} · 有效 ArUco {len(aruco_samples)} 组",
                },
            )

        # Return smoothly to anchor observation pose
        if not ctx.cancel_event.is_set():
            ret = ctx.bridge.stream_joint_trajectory(
                _smooth_interp(_measured(ctx, prev), q_anchor, steps=18),
                gripper_deg=float(st0.gripper_deg),
                holder="auto_handeye_calib",
                mode=ControlMode.TRAJ_TRACK,
                max_speed_rad_s=max_speed,
                cbf_enabled=False,
                dt_s=0.02,
                dry_run=False,
                cancel_event=ctx.cancel_event,
                require_arrival=ctx.bridge.backend_name == "real", wait_for_arrival=True,
            )

            if not ret.get("ok"):
                err_msg = str(ret.get("error"))
                _notify_handeye_hook(
                    "on_progress",
                    {"active": False, "status": "failed", "mode": mode, "cam_id": cam_id, "current": num_poses, "total": num_poses, "error": err_msg, "message": "手眼标定返回失败"},
                )
                terminal_sent = True
                return PluginResult(ok=False, summary="手眼标定返回失败", error=err_msg)
        else:
            _notify_handeye_hook(
                "on_progress",
                {"active": False, "status": "cancelled", "mode": mode, "cam_id": cam_id, "current": len(aruco_samples), "total": num_poses, "error": "cancelled", "message": "手眼标定已取消"},
            )
            terminal_sent = True
            return PluginResult(ok=False, summary="已取消", error="cancelled")
        is_real_mode = (ctx.bridge.backend_name == "real") or (not ctx.bridge.mock_sensors)
        if len(aruco_samples) >= (6 if real else 4):
            data_source = "real_aruco_3d" if real else "sim_synthetic"
            if mode == "eye_in_hand":
                he_res = solve_handeye_eih_axxb(
                    aruco_samples,
                    cam_id=cam_id,
                    data_source=data_source,
                    force_save=force_save,
                    t_link6_to_tcp_4x4=t_l6_g,
                    camera_model=cam_model,
                    camera_serial=cam_serial,
                    marker_size_m=marker_size_m,
                    aruco_dict=aruco_dict,
                )
            else:
                he_res = solve_handeye_eth_axxb(
                    aruco_samples, intrinsics=intr,
                    cam_id=cam_id,
                    data_source=data_source,
                    force_save=force_save,
                    camera_model=cam_model,
                    camera_serial=cam_serial,
                    marker_size_m=marker_size_m,
                    aruco_dict=aruco_dict,
                )
        elif not is_real_mode:
            # Simulation/mock mode without physical printed ArUco board in virtual RGB frame
            rng = np.random.default_rng(23 if mode == "eye_to_hand" else 11)
            pts_t = np.asarray(visited_tcp, dtype=np.float64)
            offset = np.array([-0.55, 0.0, -0.35]) if mode == "eye_to_hand" else np.array([0.045, 0.0, 0.065])
            pts_c = pts_t + offset + rng.normal(0.0, 0.001, size=pts_t.shape)
            data_source = "sim_synthetic"
            he_res = solve_handeye_rigid(
                pts_c,
                pts_t,
                cam_id=cam_id,
                mode=mode,
                data_source=data_source,
                force_save=force_save,
                camera_model=cam_model,
                camera_serial=cam_serial,
                marker_size_m=marker_size_m,
                aruco_dict=aruco_dict,
            )
        else:
            insuff_msg = (
                f"已完成 {num_poses} 个自动视角扫描，但仅在 {len(aruco_samples)}/{num_poses} 帧中检测到 ArUco ({aruco_dict}) 标定板（至少需 4 组）。"
                f"请确认{'把标定板放到机械臂正前方约 40cm 桌面且无反光' if mode == 'eye_in_hand' else '标定板固定在夹爪上并正对外部相机'}后重试。"
            )
            _notify_handeye_hook(
                "on_progress",
                {
                    "active": False,
                    "status": "failed",
                    "mode": mode,
                    "cam_id": cam_id,
                    "current": num_poses,
                    "total": num_poses,
                    "error": "insufficient_aruco_detections",
                    "message": insuff_msg,
                },
            )
            terminal_sent = True
            return PluginResult(
                ok=False,
                summary=insuff_msg,
                data={
                    "mode": mode,
                    "cam_id": cam_id,
                    "poses_visited": num_poses,
                    "aruco_detected_count": len(aruco_samples),
                },
                error="insufficient_aruco_detections",
                shadow_trajectory=full_preview,
            )

        if he_res.saved_to_shared or (he_res.calibrated and data_source == "sim_synthetic"):
            if data_source == "sim_synthetic":
                if ctx.bridge.backend_name != "real":
                    robot.calibration_status.handeye_stale = False
            elif not bind_handeye(ctx.profile, he_res):
                if he_res.mode == "eye_in_hand":
                    robot.calibration_status.handeye_stale = True
            elif he_res.mode == "eye_in_hand":
                robot.calibration_status.handeye_stale = False
            try:
                ctx.bridge.reload_handeye(cam_id)
            except Exception:
                pass
            save_profile_snapshot(ctx.profile, tag=f"auto_handeye_{mode}_{cam_id}")
            try:
                ctx.persist_profile()
            except Exception:
                pass

        t_mat = he_res.transform_4x4
        eval_dict = he_res.evaluation or {}
        res_payload = {
            "ok": bool(he_res.calibrated),
            "calibrated": bool(he_res.calibrated),
            "mode": mode,
            "cam_id": cam_id,
            "transform_name": he_res.transform_name,
            "data_source": data_source,
            "poses_visited": num_poses,
            "aruco_detected_count": len(aruco_samples),
            "samples_used": len(aruco_samples) if len(aruco_samples) >= 4 else num_poses,
            "residual_pos_rmse_m": round(he_res.residual_pos_rmse_m, 6),
            "residual_rot_rmse_deg": round(he_res.residual_rot_rmse_deg, 4),
            "grade": he_res.grade,
            "verdict_label": str(eval_dict.get("verdict_label") or ""),
            "evaluation": eval_dict,
            "saved_to_shared": he_res.saved_to_shared,
            "protected_existing": he_res.protected_existing,
            "shared_file_path": str(he_res.shared_file_path) if he_res.shared_file_path else "",
            "registry_path": str(he_res.registry_path) if he_res.registry_path else "",
            "transform_4x4": [[round(float(v), 5) for v in row] for row in t_mat.tolist()],
            "t_cam2tcp_4x4": [[round(float(v), 5) for v in row] for row in he_res.t_cam2tcp_4x4.tolist()],
            "t_cam2link6_4x4": [[round(float(v), 5) for v in row] for row in he_res.t_cam2link6_4x4.tolist()] if he_res.t_cam2link6_4x4 is not None else None,
            "t_cam2base_4x4": [[round(float(v), 5) for v in row] for row in he_res.t_cam2base_4x4.tolist()] if he_res.t_cam2base_4x4 is not None else None,
            "snapshot_path": str(he_res.snapshot_path) if he_res.snapshot_path else "",
        }
        _notify_handeye_hook("on_result", res_payload)
        _notify_handeye_hook(
            "on_progress",
            {
                "active": False,
                "status": "succeeded",
                "mode": mode,
                "cam_id": cam_id,
                "current": num_poses,
                "total": num_poses,
                "message": f"已完成 · 评判 {he_res.grade} · 位置 RMSE {he_res.residual_pos_rmse_m * 1000.0:.2f} mm",
            },
        )
        terminal_sent = True

        save_note = (
            f"已写入共享标定库 ({he_res.shared_file_path}) 并热生效"
            if he_res.saved_to_shared
            else "本次评判不合格，未覆盖已有共享标定，请剔除异常样本或重拍"
        )
        return PluginResult(
            ok=bool(he_res.calibrated),
            summary=(
                f"自动{'眼在手外 (ETH)' if mode == 'eye_to_hand' else '眼在手上 (EIH)'}手眼标定完成 "
                f"({cam_id} · 评判 {he_res.grade} · 位置 RMSE {he_res.residual_pos_rmse_m * 1000.0:.2f} mm · "
                f"旋转 {he_res.residual_rot_rmse_deg:.2f}°) · {save_note}"
            ),
            data=res_payload,
            shadow_trajectory=full_preview,
        )
    except Exception as exc:
        _notify_handeye_hook(
            "on_progress",
            {
                "active": False,
                "status": "failed",
                "mode": mode,
                "cam_id": cam_id,
                "current": 0,
                "total": num_poses,
                "error": str(exc),
                "message": f"自动手眼标定执行异常: {exc}",
            },
        )
        terminal_sent = True
        raise
    finally:
        if not terminal_sent:
            _notify_handeye_hook(
                "on_progress",
                {
                    "active": False,
                    "status": "failed",
                    "mode": mode,
                    "cam_id": cam_id,
                    "current": 0,
                    "total": num_poses,
                    "message": "自动手眼标定意外中断",
                },
            )


def _run_tactile_zero_plugin(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    from .tactile_calib import run_tactile_check
    if ctx.execution_mode == ExecutionMode.REAL_DRY_RUN:
        return PluginResult(ok=True, summary="仅预览触觉归零流程")
    try:
        result = run_tactile_check(ctx, params.get("step", "tare"))
    except (ValueError, RuntimeError) as exc:
        return PluginResult(ok=False, summary=str(exc), error="tactile_check_failed")
    return PluginResult(ok=True, summary=("空载归零完成。保持张爪，仅轻按左指尖并点击「左指核验」，松开后再核验右指。两侧均通过才生效。" if result["next_step"] == "left" else "松开左指，仅轻按右指尖并点击「右指核验」。") if result["next_step"] != "done"
                        else "触觉核验完成", data=result)


def register_plugins(registry: PluginRegistry) -> list[str]:
    specs = [
        (
            PluginManifest(
                id="calibration.doctor",
                version="0.1.0",
                domain="calibration",
                archetype=PluginArchetype.SYNC_TOOL,
                description="Run full ReBot Hub workstation, ROS isolation, CAN0, udev, and zero-AI env diagnostics.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["probe_mit"],
                outputs=["counts", "items"],
                risk_tier=RiskTier.L0_READONLY,
            ),
            _run_doctor_plugin,
        ),
        (
            PluginManifest(
                id="calibration.mit_gain_autotuner",
                version="0.1.0",
                domain="calibration",
                archetype=PluginArchetype.WIZARD,
                description="Run 4-stage physics-constrained closed-loop MIT kp/kd auto-tuner with oscillation rollback.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["style", "step_deg", "backend", "apply_immediately"],
                outputs=["accepted", "kp_after", "kd_near_after", "kd_far_after", "snapshot_path"],
                risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                requires_lease=True,
            ),
            _run_autotuner_plugin,
        ),
        (
            PluginManifest(
                id="calibration.auto_gravity_friction",
                version="0.1.0",
                domain="calibration",
                archetype=PluginArchetype.WIZARD,
                description="Stage-1 MuJoCo-checked wide-workspace bidirectional SysID (10-dim CPQR static_base_v2 + Tukey robust_wls + low-Kp + pure tau_ff anchor).",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["max_speed_rad_s", "num_poses", "preset", "bidirectional", "use_low_kp_collect"],
                outputs=[
                    "pose_count",
                    "visit_count",
                    "static_pose_count",
                    "gravity_scale",
                    "gravity_scale_before",
                    "gravity_scale_after",
                    "static_base_accepted",
                    "static_base_active",
                    "static_base_rank",
                    "tukey_rejected_count",
                    "payload_delta_inertial",
                    "payload_delta_accepted",
                    "cv_rmse_before_payload_nm",
                    "cv_rmse_after_payload_nm",
                    "applied_to_rt",
                    "profile_persisted",
                    "torque_bias_nm",
                    "coulomb_nm",
                    "viscous_nms_rad",
                    "residual_rmse_nm",
                    "static_npz_path",
                ],
                risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                requires_lease=True,
            ),
            _run_auto_gravity_friction_plugin,
        ),
        (
            PluginManifest(
                id="calibration.dynamic_sdp_sysid",
                version="0.1.0",
                domain="calibration",
                archetype=PluginArchetype.WIZARD,
                description="Stage-2 C2 Fourier excitation (preflight / 0.5x test / 1.0x collect) + CAD-free physically feasible SDP identification (60-dim pi_phys + nonneg friction).",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=[
                    "phase",
                    "speed_scale",
                    "max_vel_rad_s",
                    "max_acc_rad_s2",
                    "filter_cutoff_hz",
                    "trim_edges",
                    "n_train_segments",
                    "n_val_segments",
                    "apply_to_rt",
                    "enable_traj_dyn_ff",
                    "free_teach_fric_assist_scale",
                ],
                outputs=[
                    "phase",
                    "accepted",
                    "two_stage",
                    "applied_to_rt",
                    "profile_persisted",
                    "data_sufficiency",
                    "spd_info",
                    "val_metrics",
                    "fv_nms_rad",
                    "fc_nm",
                    "dynamic_npz_path",
                ],
                risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                requires_lease=True,
            ),
            _run_dynamic_sdp_sysid_plugin,
        ),
        (
            PluginManifest(
                id="calibration.gravity_comp_test",
                version="0.1.0",
                domain="calibration",
                archetype=PluginArchetype.WIZARD,
                description="Automated 4-pose zero-stiffness gravity-compensation hover test monitoring 6-axis sag/rise with anti-drop early abort and automatic restore to HOLD_GRAVITY.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["hover_duration_s", "pass_sag_deg", "pass_drop_mm", "abort_sag_deg", "max_speed_rad_s", "test_pose_rad", "test_poses_rad"],
                outputs=["passed", "poses_tested", "poses_passed", "worst_pose_label", "pose_results", "early_aborted", "hover_elapsed_s", "max_sag_deg", "worst_joint", "per_joint_drift_deg", "tcp_drop_mm", "tcp_rise_mm", "diagnosis"],
                risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                requires_lease=True,
            ),
            _run_gravity_comp_test_plugin,
        ),
        (
            PluginManifest(
                id="calibration.auto_handeye",
                version="0.1.0",
                domain="calibration",
                archetype=PluginArchetype.WIZARD,
                description="Autonomously sweep 8 non-coplanar poses, detect ArUco (DICT_4X4_50) markers live, solve Eye-in-Hand (AX=XB) or Eye-to-Hand (Kabsch SVD), and hot-reload camera extrinsics.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["mode", "cam_id", "marker_size_m", "aruco_dict", "num_poses", "max_speed_rad_s"],
                outputs=["mode", "cam_id", "calibrated", "residual_pos_rmse_m", "transform_4x4"],
                risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                requires_lease=True,
            ),
            _run_auto_handeye_plugin,
        ),
        (
            PluginManifest(
                id="calibration.tactile_zero",
                version="0.1.0",
                domain="calibration",
                archetype=PluginArchetype.SYNC_TOOL,
                description="Zero-load tare and L1-L6 force-tier calibration for dual SEN0705 tactile sensor pads.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=[],
                outputs=["noise_floor_adc", "tiers"],
                risk_tier=RiskTier.L1_SIM_OR_FILTER,
            ),
            _run_tactile_zero_plugin,
        ),
        (
            PluginManifest(
                id="calibration.gripper_tactile_self_check",
                version="2.0.0",
                domain="calibration",
                archetype=PluginArchetype.WIZARD,
                description="Closed-loop gripper stroke, arrival error, latency, torque stall & SEN0705 tactile noise/false-preload self-check.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["err_tol_deg", "stage_timeout_s"],
                outputs=["ok", "stages", "tactile_check", "summary_zh", "diagnosis_zh"],
                risk_tier=RiskTier.L2_REAL_MOTION,
            ),
            __import__("rebot_calib_plugins.gripper_check", fromlist=["run_gripper_tactile_self_check"]).run_gripper_tactile_self_check,
        ),
    ]
    ids: list[str] = []
    for manifest, fn in specs:
        plugin = CallablePlugin(manifest, fn)
        if manifest.id == "calibration.auto_gravity_friction":
            plugin.prepare = _prepare_gravity_graph
        registry.register(plugin)
        ids.append(manifest.id)
    return ids
