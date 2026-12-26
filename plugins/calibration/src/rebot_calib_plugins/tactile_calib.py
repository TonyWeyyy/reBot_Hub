"""SEN0705 dual-finger 4x8 zero-drift and L1-L6 calibrated threshold persistence."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from rebot_contracts import get_assets_root
from rebot_rt_daemon.tactile_guard import FORCE_TIER_SPECS


class TactileCalibError(ValueError):
    """Structured tactile calibration error carrying measured values, thresholds, and criteria."""

    def __init__(self, message: str, *, reason_code: str = "tactile_calib_failed", diag: dict | None = None) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.diag = dict(diag or {})


@dataclass(frozen=True)
class TactileCalibResult:
    baseline_left_4x8: list[list[float]]
    baseline_right_4x8: list[list[float]]
    noise_floor_adc: float
    tier_table: dict[str, dict[str, float]]
    snapshot_path: Path


def calibrate_tactile_thresholds(
    idle_left_samples: np.ndarray,
    idle_right_samples: np.ndarray,
    *,
    robot_id: str = "b601_rs_primary",
    save_dir: str | Path | None = None,
    use_v13: bool = False,
    raw_baseline_left_4x8: np.ndarray | None = None,
    raw_baseline_right_4x8: np.ndarray | None = None,
) -> TactileCalibResult:
    """Compute per-taxel zero baseline & noise-scaled L1-L6 force thresholds."""
    l_s = np.asarray(idle_left_samples, dtype=np.float64)
    r_s = np.asarray(idle_right_samples, dtype=np.float64)
    # Compute noise from raw (un-zeroed) baseline when supplied so zero-clamped subtracted frames never read 0.0
    if raw_baseline_left_4x8 is not None and raw_baseline_right_4x8 is not None:
        rl = np.asarray(raw_baseline_left_4x8, dtype=np.float64)
        rr = np.asarray(raw_baseline_right_4x8, dtype=np.float64)
        if rl.shape == (4, 8) and rr.shape == (4, 8) and np.isfinite(rl).all() and np.isfinite(rr).all():
            base_l = rl.copy()
            base_r = rr.copy()
            noise_l = float(np.std(l_s))
            noise_r = float(np.std(r_s))
            noise = max(noise_l, noise_r, 0.0)
        else:
            base_l = np.mean(l_s, axis=0).reshape(4, 8)
            base_r = np.mean(r_s, axis=0).reshape(4, 8)
            noise = float(max(np.std(l_s - base_l), np.std(r_s - base_r)))
    else:
        base_l = np.mean(l_s, axis=0).reshape(4, 8)
        base_r = np.mean(r_s, axis=0).reshape(4, 8)
        noise = float(max(np.std(l_s - base_l), np.std(r_s - base_r)))

    tiers: dict[str, dict[str, float]] = {}
    for name, spec in FORCE_TIER_SPECS.items():
        tiers[name] = {
            "target_total_adc": round(max(spec.target_total_adc, noise * 12.0), 2),
            "single_cell_crush_cap_adc": round(spec.single_cell_crush_cap_adc, 2),
            "kp_scale": spec.kp_scale,
            "max_gripper_torque_nm": spec.max_gripper_torque_nm,
        }

    if use_v13:
        from rebot_contracts.v13 import LEVELS
        tiers = {name: dict(target_total_adc=r["effective"][0], single_cell_crush_cap_adc=r["effective"][1],
                            max_hold_force_adc=r["effective"][2], touch_adc=r["touch"],
                            kp_scale=r["kp"], max_gripper_torque_nm=r["torque"])
                 for name, r in LEVELS.items()}
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    d = Path(save_dir) if save_dir else (get_assets_root() / "calibrations" / robot_id)
    d.mkdir(parents=True, exist_ok=True)
    snap = d / f"tactile_l1_l6_{ts}.yaml"
    payload = {
        "robot_id": robot_id,
        "timestamp_utc": ts,
        "noise_floor_adc": round(noise, 4),
        "baseline_left_4x8": base_l.round(3).tolist(),
        "baseline_right_4x8": base_r.round(3).tolist(),
        "tiers": tiers,
    }
    if use_v13:
        from rebot_contracts.v13 import DIGEST, SERIALS, GAINS, VERSION
        payload.update(model="V13.1", report_sha256=DIGEST, calibration_version=VERSION, serials=list(SERIALS), gains=list(GAINS))
    for key, arr in (
        ("raw_baseline_left_4x8", raw_baseline_left_4x8),
        ("raw_baseline_right_4x8", raw_baseline_right_4x8),
    ):
        if arr is not None:
            raw = np.asarray(arr, dtype=np.float64)
            if raw.shape == (4, 8) and np.isfinite(raw).all():
                payload[key] = raw.round(3).tolist()
    snap.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    (d / "tactile_l1_l6_latest.yaml").write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return TactileCalibResult(base_l.tolist(), base_r.tolist(), noise, tiers, snap)


def _settle_error(js, safety, open_deg, now_ns, previous=None):
    if js is None or not 0 <= now_ns-js.monotonic_ns < 150_000_000:
        return "关节反馈缺失或过期"
    if not np.isfinite([*js.q_act_rad, *js.dq_act_rad_s, js.gripper_deg]).all():
        return "关节反馈无效"
    if abs(js.gripper_deg-open_deg) >= 8:
        return f"夹爪未张到位，实测 {js.gripper_deg:.1f}°，目标 {open_deg:.1f}°"
    speed = max(map(abs, js.dq_act_rad_s))
    # The RT flag combines raw velocity, its low-pass value and a displacement window.
    # Older bridges have no such flag and must pass the conservative raw velocity test.
    still = getattr(safety, "arm_motionless", None)
    if speed > .30 or not (still if still is not None else speed <= .08):
        return f"机械臂未停稳，瞬时关节速度 {speed:.3f} rad/s"
    if previous is not None and abs(js.gripper_deg-previous) >= .5:
        return f"夹爪仍在移动，实测 {js.gripper_deg:.1f}°"
    return ""


def run_tactile_check(ctx, step="tare"):
    """One calibration path for REST, graph and voice. No out-of-band serial reads."""
    from rebot_contracts import (
        IncidentManager,
        log_hub_event,
        log_operation,
        v13,
    )
    import time

    t_op0 = time.perf_counter()
    bridge, robot = ctx.bridge, ctx.profile.primary_robot()
    if not robot.end_effector.tactile_sensor:
        raise TactileCalibError("当前夹爪不支持触觉标定", reason_code="tactile_not_supported", diag={"step": step})
    sd = bridge.sensor_daemon
    mock = bridge.mock_sensors
    use_v13 = v13.installed(ctx.profile)
    strict = use_v13 and not mock
    required_count = 15 if step == "tare" else 5
    thresholds = {
        "tare_max_total_adc": 40.0,
        "target_min_adc": 80.0,
        "other_max_adc": 40.0,
        "cop_max_col": 3.0,
        "open_tol_deg": 8.0,
        "max_dq_rad_s": 0.30,
    }
    diag: dict = {
        "step": step,
        "strict": strict,
        "mock_sensors": mock,
        "required_samples": required_count,
        "valid_samples": 0,
        "thresholds": thresholds,
        "calibration_version": getattr(v13, "VERSION", ""),
        "sensor_online": None,
        "pair_valid": None,
        "left_adc": None,
        "right_adc": None,
        "total_adc": None,
        "peak_adc": None,
        "cop_left_rc": None,
        "cop_right_rc": None,
        "feedback_age_ms": None,
        "pair_skew_ms": None,
        "gripper_deg": None,
        "target_open_deg": round(float(robot.end_effector.open_deg), 2),
        "calibration_updated": False,
        "preserved_previous_calibration": True,
    }
    sample_buf: list[dict] = []

    def _snap_tactile(f) -> None:
        if f is None:
            diag["sensor_online"] = False
            diag["pair_valid"] = False
            return
        now_ns = time.monotonic_ns()
        age_ms = round((now_ns - int(f.monotonic_ns)) / 1e6, 2) if getattr(f, "monotonic_ns", 0) else None
        l_adc = round(float(f.left_force_adc), 2) if np.isfinite(getattr(f, "left_force_adc", np.nan)) else None
        r_adc = round(float(f.right_force_adc), 2) if np.isfinite(getattr(f, "right_force_adc", np.nan)) else None
        t_adc = round(float(f.total_force_adc), 2) if np.isfinite(getattr(f, "total_force_adc", np.nan)) else None
        p_adc = round(float(f.peak_cell_adc), 2) if np.isfinite(getattr(f, "peak_cell_adc", np.nan)) else None
        skew = round(float(f.pair_skew_ms), 2) if np.isfinite(getattr(f, "pair_skew_ms", np.nan)) else None
        cop_l = [round(float(x), 2) for x in f.cop_left_rc] if getattr(f, "cop_left_rc", None) is not None else None
        cop_r = [round(float(x), 2) for x in f.cop_right_rc] if getattr(f, "cop_right_rc", None) is not None else None
        diag.update({
            "sensor_online": bool(getattr(f, "sensor_ok", False)),
            "pair_valid": bool(getattr(f, "pair_valid", False)),
            "sample_fresh": bool(getattr(f, "sample_fresh", False)),
            "left_adc": l_adc,
            "right_adc": r_adc,
            "total_adc": t_adc,
            "peak_adc": p_adc,
            "cop_left_rc": cop_l,
            "cop_right_rc": cop_r,
            "feedback_age_ms": age_ms,
            "pair_skew_ms": skew,
            "slip_detected": bool(getattr(f, "slip_detected", False)),
        })
        sample_buf.append({
            "stream": "tactile",
            "monotonic_ns": now_ns,
            "left_adc": l_adc,
            "right_adc": r_adc,
            "total_adc": t_adc,
            "peak_adc": p_adc,
            "age_ms": age_ms,
            "pair_skew_ms": skew,
            "valid": bool(getattr(f, "sensor_ok", False) and getattr(f, "pair_valid", False)),
        })

    def _fail(msg: str, reason_code: str) -> None:
        dur_ms = round((time.perf_counter() - t_op0) * 1000.0, 2)
        diag["duration_ms"] = dur_ms
        diag["reason_code"] = reason_code
        step_zh = {"tare": "空载归零", "left": "左指尖核验", "right": "右指尖核验"}.get(step, step)
        if not hasattr(ctx, "_tactile_incident_mgr"):
            ctx._tactile_incident_mgr = IncidentManager(pre_s=5.0, post_s=0.5)
        inc_id = ""
        try:
            inc_id = ctx._tactile_incident_mgr.trigger_incident(
                reason_code=reason_code,
                subsystem="calibration.tactile",
                summary=f"触觉标定失败（{step_zh}）: {msg}",
                severity="WARNING",
                details=diag,
                pre_samples=sample_buf,
                post_s=0.0,
                flush_now=True,
            )
        except Exception:
            pass
        log_hub_event(
            "calibration.tactile",
            "tactile_calib_failed",
            level="WARNING",
            summary=f"触觉标定失败 [{step_zh}/{reason_code}]: {msg} (L={diag['left_adc']} R={diag['right_adc']} ADC, samples={diag['valid_samples']}/{required_count}, age={diag['feedback_age_ms']}ms)",
            reason_code=reason_code,
            incident_id=inc_id,
            duration_ms=dur_ms,
            data=diag,
        )
        log_operation(
            f"tactile_calib:{step}",
            status="failed",
            subsystem="calibration.tactile",
            reason_code=reason_code,
            duration_ms=dur_ms,
            summary=msg,
            params={"step": step},
            result=diag,
            incident_id=inc_id,
        )
        raise TactileCalibError(msg, reason_code=reason_code, diag=diag)

    if not mock and hasattr(bridge,"get_tactile_guard_status"):
        status=bridge.get_tactile_guard_status()
        if status.get("session_id") or status.get("v13_held"):
            _fail("持物时禁止标定", "object_held_during_calib")
    if step not in ("tare", "left", "right") or (not strict and step != "tare"):
        _fail("无效核验步骤", "invalid_calib_step")
    if sd is None or not sd._calibration_lock.acquire(blocking=False):
        _fail("触觉采集服务不可用或正在标定", "sensor_daemon_busy")
    sd.tare_status = dict(stage=step, detail="检查双指反馈", samples=0)
    initial_epoch = sd._pair_epoch
    enabled = False
    last_deg = None
    try:
        if not mock:
            tf = bridge.read_tactile()
            if (not tf or not tf.sensor_ok or not tf.sample_fresh or not tf.pair_valid
                    or not 0 <= time.monotonic_ns()-tf.monotonic_ns < 200_000_000):
                raise ValueError("SEN0705 触觉传感器离线 (sensor_ok=false)")
            if strict and step=="tare" and (tf.slip_detected or not 0 <= tf.total_force_adc < 40):
                raise ValueError("双指仍有负载，请移开物品、检查指垫并确认空载")
            enabled = bridge.get_safety_status().motors_enabled
            if enabled:
                deadline = time.monotonic() + 4.
                stable_since = None
                window_deg = None
                last_deg = None
                while True:
                    sf = bridge.get_safety_status()
                    if (not sf.motors_enabled or getattr(sf, "estop_latched", False) or
                        getattr(sf, "m6_fault_latched", False) or
                        (getattr(ctx, "cancel_event", None) and ctx.cancel_event.is_set())):
                        raise ValueError("触觉标定已中止，请检查使能和保护状态")
                    st = bridge.read_joint_state()
                    now = time.monotonic()
                    detail = _settle_error(st, sf, robot.end_effector.open_deg, time.monotonic_ns(), last_deg)
                    last_deg = st.gripper_deg if st is not None else None
                    if initial_epoch != sd._pair_epoch:
                        raise ValueError("等待停稳期间传感器已重连，请重新归零")
                    if not detail and window_deg is not None and abs(last_deg-window_deg) >= .5:
                        detail = f"夹爪未停稳，窗口位移 {abs(last_deg-window_deg):.2f}°"
                    if not detail and stable_since is None:
                        window_deg = last_deg
                    stable_since = None if detail else (stable_since or now)
                    if detail:
                        window_deg = None
                    sd.tare_status.update(detail=detail or "确认连续静止", measured_deg=last_deg,
                                          stable_ms=round(1000*(now-(stable_since or now))))
                    if now > deadline:
                        raise ValueError("停稳确认超时，" + (detail or "连续静止不足 250 ms，检查关节与夹爪反馈"))
                    if stable_since is not None and now-stable_since >= .25:
                        break
                    time.sleep(.02)
        if step == "tare":
            if not mock:
                tf = bridge.read_tactile()
                if (not tf or not tf.sensor_ok or not tf.pair_valid or not tf.sample_fresh
                    or not 0 <= time.monotonic_ns()-tf.monotonic_ns < 200_000_000
                    or (strict and (tf.slip_detected or not 0 <= tf.total_force_adc < 40))):
                    raise ValueError("归零前双指数据异常或仍有负载")
            if initial_epoch != sd._pair_epoch:
                raise ValueError("归零前设备已重连，请重试")
            if strict:
                robot.calibration_status.tactile_stale = True
            sd.tare_status.update(detail="采集空载基线")
            sd.request_tare()
        elif sd._pair_stage != step:
            raise ValueError("请依次执行空载归零、左指尖、右指尖核验")
        epoch = sd._pair_epoch
        start = time.monotonic_ns()
        frames = []
        polls = valid_pairs = 0
        count = 15 if step == "tare" else 5
        while time.monotonic_ns()-start < 2_000_000_000 and len(frames) < count:
            time.sleep(.008)
            f = bridge.read_tactile()
            polls += 1
            valid_pairs += int(bool(f and f.sensor_ok and f.pair_valid and f.sample_fresh
                                    and 0 <= time.monotonic_ns()-f.monotonic_ns < 200_000_000))
            sd.tare_status.update(pair_valid_pct=round(100*valid_pairs/polls, 1),
                                  total_adc=f.total_force_adc if f and np.isfinite(f.total_force_adc) else None)
            if f is None or f.monotonic_ns <= start or (frames and (
                    f.seq <= frames[-1].seq or f.monotonic_ns <= frames[-1].monotonic_ns)):
                continue
            if getattr(ctx, "cancel_event", None) and ctx.cancel_event.is_set():
                raise ValueError("已取消触觉标定")
            if not mock:
                sf = bridge.get_safety_status()
                if (sf.motors_enabled != enabled or getattr(sf,"estop_latched",False)
                        or getattr(sf,"m6_fault_latched",False)):
                    raise ValueError("核验期间使能或安全状态发生变化")
                if enabled:
                    js = bridge.read_joint_state()
                    reason = _settle_error(js, sf, robot.end_effector.open_deg, time.monotonic_ns(), last_deg)
                    if reason:
                        raise ValueError("核验中止，" + reason)
                    last_deg = js.gripper_deg
            if (not f.sensor_ok or not f.pair_valid or not f.sample_fresh or not 0 <= time.monotonic_ns()-f.monotonic_ns < 200_000_000
                    or not np.isfinite([f.left_4x8, f.right_4x8]).all()):
                raise ValueError("双指数据不完整或过期")
            if strict:
                if step == "tare" and (f.slip_detected or not 0 <= f.total_force_adc < 40):
                    _snap_tactile(f)
                    _fail(
                        f"归零后负载过高（实测总力 {f.total_force_adc:.1f} ADC >= 40 ADC，滑移={bool(f.slip_detected)}），请移除接触物",
                        "tare_load_too_high",
                    )
                if step != "tare":
                    other = "left" if step == "right" else "right"
                    target_val = float(getattr(f, step + "_force_adc"))
                    other_val = float(getattr(f, other + "_force_adc"))
                    cop_col = float(getattr(f, "cop_" + step + "_rc")[1])
                    _snap_tactile(f)
                    if target_val < 80:
                        _fail(
                            f"指定侧({step})压力不足：实测 {target_val:.1f} ADC < 阈值 80.0 ADC（对侧 {other_val:.1f} ADC）",
                            f"{step}_pressure_insufficient",
                        )
                    if other_val >= 40:
                        _fail(
                            f"对侧({other})压力过大：实测 {other_val:.1f} ADC >= 上限 40.0 ADC（请勿同时按压双指或核对左右接线）",
                            f"{step}_opposite_side_pressed",
                        )
                    if cop_col > 3:
                        _fail(
                            f"按压位置不在指尖区域：中心列 {cop_col:.2f} > 上限 3（请轻按指尖前端）",
                            f"{step}_cop_off_tip",
                        )
            _snap_tactile(f)
            frames.append(f)
            diag["valid_samples"] = len(frames)
            sd.tare_status.update(detail="核验独立样本", samples=len(frames), total_adc=f.total_force_adc)
        if len(frames) != count or epoch != sd._pair_epoch or sd.robot_cfg is not robot:
            _fail(
                f"样本不足、设备重连或装配已改变，已采集 {len(frames)}/{count}，请重新归零",
                "insufficient_samples",
            )
        if enabled:
            reason = _settle_error(bridge.read_joint_state(), bridge.get_safety_status(),
                                   robot.end_effector.open_deg, time.monotonic_ns(), last_deg)
            if reason:
                raise ValueError("核验中止，" + reason)
        if step == "tare":
            folder = get_assets_root() / "calibrations" / (robot.robot_id + ("_mock" if mock else "_candidate" if strict else ""))
            driver = getattr(sd, "tactile_driver", None)
            sd._tare_result = calibrate_tactile_thresholds(
                np.asarray([f.left_4x8 for f in frames]), np.asarray([f.right_4x8 for f in frames]),
                robot_id=robot.robot_id, save_dir=folder, use_v13=use_v13,
                raw_baseline_left_4x8=getattr(driver, "_baseline_l", None),
                raw_baseline_right_4x8=getattr(driver, "_baseline_r", None))
        res = sd._tare_result
        next_step = {"tare":"left", "left":"right","right":"done"}[step] if strict else "done"
        sd._pair_stage = next_step
        verified = next_step == "done"
        if not (mock and use_v13):
            robot.calibration_status.tactile_stale = not verified
        persisted = False
        snapshot = res.snapshot_path
        if strict and verified:
            profile_persisted_flag = False
            staged = None
            published = False
            try:
                folder = get_assets_root() / "calibrations" / robot.robot_id
                folder.mkdir(parents=True, exist_ok=True)
                snapshot = folder / res.snapshot_path.name
                snapshot.write_bytes(res.snapshot_path.read_bytes())
                if sd._pair_epoch != epoch or sd.robot_cfg is not robot:
                    raise ValueError("核验过程中设备发生变化")
                latest = folder / "tactile_l1_l6_latest.yaml"
                previous = latest.read_bytes() if latest.exists() else None
                staged = latest.with_suffix(".tmp")
                staged.write_bytes(snapshot.read_bytes())
                staged.replace(latest)
                published = True
                staged = None
                if not ctx.persist_profile():
                    raise ValueError("触觉核验结果未持久化")
                profile_persisted_flag = True
                if sd._pair_epoch != epoch or sd.robot_cfg is not robot:
                    raise ValueError("触觉已掉线，请重新归零")
                sd._verified_pair = True
                persisted = True
            except Exception:
                if staged is not None:
                    try:
                        staged.unlink(missing_ok=True)
                    except OSError:
                        pass
                sd._verified_pair = False
                if published:
                    if previous is None:
                        latest.unlink(missing_ok=True)
                    else:
                        restore = latest.with_suffix(".restore")
                        restore.write_bytes(previous)
                        restore.replace(latest)
                sd._pair_stage = "tare"
                robot.calibration_status.tactile_stale = True
                if profile_persisted_flag:
                    try:
                        ctx.persist_profile()
                    except Exception:
                        pass
                raise
        elif verified and not (use_v13 and mock):
            persisted = bool(ctx.persist_profile())
        sd.tare_status.update(stage=next_step, detail="本步核验通过")
        dur_ms = round((time.perf_counter() - t_op0) * 1000.0, 2)
        diag.update({
            "duration_ms": dur_ms,
            "calibration_updated": bool(verified and persisted),
            "preserved_previous_calibration": not bool(verified and persisted),
            "next_step": next_step,
            "noise_floor_adc": res.noise_floor_adc,
        })
        log_hub_event(
            "calibration.tactile",
            "tactile_calib_step_ok",
            level="INFO",
            summary=f"触觉标定步骤通过: step={step} -> next={next_step} (samples={len(frames)}/{count}, noise={res.noise_floor_adc:.3f} ADC, updated={bool(verified and persisted)})",
            duration_ms=dur_ms,
            data=diag,
        )
        return dict(ok=True, next_step=next_step, noise_floor_adc=res.noise_floor_adc, tiers=res.tier_table,
                    data_source="sim_tactile" if mock else "real_sen0705", snapshot_path=str(snapshot),
                    profile_persisted=persisted, calibration_status=robot.calibration_status.model_dump(mode="json"))
    except TactileCalibError:
        sd.tare_status.update(detail=diag.get("reason_code", "failed"), failed=True)
        raise
    except Exception as exc:
        sd.tare_status.update(detail=str(exc), failed=True)
        dur_ms = round((time.perf_counter() - t_op0) * 1000.0, 2)
        diag["duration_ms"] = dur_ms
        diag["reason_code"] = type(exc).__name__
        log_hub_event(
            "calibration.tactile",
            "tactile_calib_failed",
            level="WARNING",
            summary=f"触觉标定失败 [{step}]: {exc}",
            reason_code=type(exc).__name__,
            duration_ms=dur_ms,
            data=diag,
        )
        raise
    finally:
        sd._calibration_lock.release()


def compute_balance_gains(
    left_adc: float,
    right_adc: float,
    *,
    min_gain: float = 0.5,
    max_gain: float = 2.0,
) -> tuple[float, float]:
    """Compute symmetric left/right gain multipliers from an equal-force pinch measurement."""
    import math

    fl = float(left_adc)
    fr = float(right_adc)
    if not (math.isfinite(fl) and math.isfinite(fr) and fl > 1e-3 and fr > 1e-3):
        raise ValueError(f"左右指读数均须大于 0 才能配平 (L={fl:.1f}, R={fr:.1f})")
    target = math.sqrt(fl * fr)
    g_left = float(np.clip(target / fl, min_gain, max_gain))
    g_right = float(np.clip(target / fr, min_gain, max_gain))
    return round(g_left, 4), round(g_right, 4)


def interpolate_six_level_targets(
    fragile_force: float,
    standard_force: float,
    firm_force: float,
    *,
    fragile_peak: float = 140.0,
    standard_peak: float = 750.0,
    firm_peak: float = 1200.0,
) -> dict[str, dict[str, float]]:
    """Interpolate a complete 6-level preset table from 3 anchor measurements (soft/medium/hard)."""
    import math

    f_frag = max(80.0, float(fragile_force))
    f_std = max(f_frag * 1.6, float(standard_force))
    f_firm = max(f_std * 1.6, float(firm_force))

    p_frag = max(60.0, float(fragile_peak))
    p_std = max(p_frag * 1.4, float(standard_peak))
    p_firm = max(p_std * 1.2, float(firm_peak))

    def _geom(a: float, b: float) -> float:
        return math.sqrt(a * b)

    def _r10(v: float) -> float:
        return float(max(20.0, round(v / 10.0) * 10.0))

    ultra_f = _r10(f_frag * 0.49)
    soft_f = _r10(_geom(f_frag, f_std))
    heavy_f = _r10(_geom(f_std, f_firm))

    ultra_p = _r10(p_frag * 0.52)
    soft_p = _r10(_geom(p_frag, p_std))
    heavy_p = _r10(_geom(p_std, p_firm))

    return {
        "ultra_fragile": {"target_force": ultra_f, "max_peak_taxel": ultra_p, "max_hold_force": _r10(ultra_f * 1.9)},
        "fragile": {"target_force": _r10(f_frag), "max_peak_taxel": _r10(p_frag), "max_hold_force": _r10(f_frag * 1.9)},
        "soft": {"target_force": soft_f, "max_peak_taxel": soft_p, "max_hold_force": _r10(soft_f * 2.1)},
        "standard": {"target_force": _r10(f_std), "max_peak_taxel": _r10(p_std), "max_hold_force": _r10(f_std * 2.5)},
        "heavy": {"target_force": heavy_f, "max_peak_taxel": heavy_p, "max_hold_force": _r10(heavy_f * 2.1)},
        "firm": {"target_force": _r10(f_firm), "max_peak_taxel": _r10(p_firm), "max_hold_force": _r10(f_firm * 1.9)},
    }


def collect_tactile_window(bridge, *, duration_s: float = 1.2, min_frames: int = 5) -> dict[str, float | int | None]:
    """Collect fresh valid V13 tactile frames over `duration_s` and compute summary stats."""
    import time
    from rebot_contracts import v13

    t0 = time.monotonic()
    deadline = t0 + max(0.25, float(duration_s))
    frames = []
    last_seq = -1
    last_ns = 0
    while time.monotonic() < deadline:
        f = bridge.read_tactile()
        if f is not None and v13.ready(f) and (f.seq > last_seq or f.monotonic_ns > last_ns):
            last_seq = int(f.seq)
            last_ns = int(f.monotonic_ns)
            frames.append(f)
        time.sleep(0.012)
    if len(frames) < min_frames:
        raise ValueError(f"有效触觉采样帧不足（{len(frames)}/{min_frames}），请确认 SEN0705 在线且已完成双指核验")
    totals = np.asarray([float(f.total_force_adc) for f in frames], dtype=np.float64)
    lefts = np.asarray([float(f.left_force_adc) for f in frames], dtype=np.float64)
    rights = np.asarray([float(f.right_force_adc) for f in frames], dtype=np.float64)
    peaks = np.asarray([float(f.peak_cell_adc) for f in frames], dtype=np.float64)
    bals = (rights - lefts) / np.maximum(lefts + rights, 1.0)
    cop_ls = [float(f.cop_left_rc[1]) for f in frames if float(f.left_force_adc) >= 40.0]
    cop_rs = [float(f.cop_right_rc[1]) for f in frames if float(f.right_force_adc) >= 40.0]
    return {
        "frames": int(len(frames)),
        "f_total_median": round(float(np.median(totals)), 1),
        "f_left_median": round(float(np.median(lefts)), 1),
        "f_right_median": round(float(np.median(rights)), 1),
        "peak_median": round(float(np.median(peaks)), 1),
        "peak_p95": round(float(np.percentile(peaks, 95)), 1),
        "balance_median": round(float(np.median(bals)), 3),
        "cop_l_left": round(float(np.median(cop_ls)), 2) if cop_ls else None,
        "cop_l_right": round(float(np.median(cop_rs)), 2) if cop_rs else None,
    }


def _commit_v13_report_patch(ctx, patch_dict: dict, *, require_unloaded: bool = True) -> str:
    """Atomically patch tactile_v13_calib.json + latest YAML and hot-reload sensor + RT daemon."""
    import copy
    import json
    from rebot_contracts import v13

    bridge = ctx.bridge
    sd = bridge.sensor_daemon
    if bridge.mock_sensors or not sd or not sd._calibration_lock.acquire(False):
        raise ValueError("需要已核验的真机双指传感器且未在标定中")
    try:
        frame = bridge.read_tactile()
        status = bridge.get_tactile_guard_status()
        sf = bridge.get_safety_status()
        if (
            getattr(sf, "estop_latched", False)
            or getattr(sf, "m6_fault_latched", False)
            or not v13.ready(frame)
            or (require_unloaded and frame.total_force_adc >= 40)
            or not sd._verified_pair
            or status.get("session_id")
            or status.get("v13_held")
            or status.get("calibration_version") != v13.VERSION
        ):
            raise ValueError("请保持空载静止并先完成双指核验，确认无持物且各进程标定版本一致")
        folder = get_assets_root() / "calibrations" / ctx.profile.primary_robot().robot_id
        folder.mkdir(parents=True, exist_ok=True)
        report = folder / "tactile_v13_calib.json"
        latest = folder / "tactile_l1_l6_latest.yaml"
        old_report, old_path, old_version = v13.REPORT, v13.ACTIVE_CALIB_PATH, v13.VERSION
        candidate = copy.deepcopy(old_report)
        candidate.update(patch_dict)
        version = v13.version(candidate)
        raw = latest.read_bytes()
        info = yaml.safe_load(raw) or {}
        if (
            info.get("serials") != list(v13.SERIALS)
            or info.get("calibration_version", old_version) != old_version
        ):
            raise ValueError("标定与传感器不匹配")
        if "gain_balance" in patch_dict:
            gb = patch_dict["gain_balance"]
            info["gains"] = [float(gb["left_gain"]), float(gb["right_gain"])]
        if "recommended_six_levels" in patch_dict:
            tiers = {}
            for name, r in patch_dict["recommended_six_levels"].items():
                lvl_key = next((k for k in v13.LEVELS if k.endswith(name)), None)
                if lvl_key:
                    tiers[lvl_key] = {
                        "target_total_adc": float(r["target_force"]),
                        "single_cell_crush_cap_adc": float(r["max_peak_taxel"]),
                        "max_hold_force_adc": float(r["max_hold_force"]),
                        "touch_adc": float(v13.LEVELS[lvl_key]["touch"]),
                        "kp_scale": float(v13.LEVELS[lvl_key]["kp"]),
                        "max_gripper_torque_nm": float(v13.LEVELS[lvl_key]["torque"]),
                    }
            if tiers:
                info["tiers"] = tiers
        info["calibration_version"] = version
        previous = report.read_bytes() if report.exists() else None
        epoch = sd._pair_epoch

        def publish(path: Path, content: bytes) -> None:
            staged = path.with_suffix(".staged")
            staged.write_bytes(content)
            staged.replace(path)

        sd._verified_pair = False
        try:
            publish(report, json.dumps(candidate, allow_nan=False, indent=2).encode())
            publish(latest, yaml.safe_dump(info, sort_keys=False).encode())
            reply = bridge.reload_tactile_calibration(version)
            if reply.get("calibration_version") != version or epoch != sd._pair_epoch:
                raise RuntimeError("实时进程未确认标定或设备重连")
            v13._apply_report(candidate, str(report))
            reload_sd = getattr(sd, "reload_v13_calibration", None)
            if callable(reload_sd):
                reload_sd()
            sd._verified_pair = True
            return str(report)
        except Exception:
            publish(latest, raw)
            if previous is None:
                report.unlink(missing_ok=True)
            else:
                publish(report, previous)
            v13._apply_report(old_report, old_path)
            reload_sd = getattr(sd, "reload_v13_calibration", None)
            if callable(reload_sd):
                try:
                    reload_sd()
                except Exception:
                    pass
            reply = bridge.reload_tactile_calibration(old_version)
            sd._verified_pair = epoch == sd._pair_epoch and reply.get("calibration_version") == old_version
            raise
    finally:
        sd._calibration_lock.release()


def activate_gain_balance(ctx, left_gain: float, right_gain: float) -> str:
    """Persist and hot-reload balanced left/right SEN0705 gains."""
    return _commit_v13_report_patch(
        ctx,
        {"gain_balance": {"left_gain": round(float(left_gain), 4), "right_gain": round(float(right_gain), 4)}},
        require_unloaded=True,
    )


def activate_six_levels(ctx, six_levels: dict) -> str:
    """Persist and hot-reload interpolated L1-L6 tactile force tiers."""
    from rebot_contracts import v13

    merged = {}
    for tier_key, meta in v13.LEVELS.items():
        short = tier_key[3:]
        row = six_levels.get(short) or {}
        merged[short] = {
            "target_force": float(row.get("target_force", meta["raw"][0])),
            "max_peak_taxel": float(row.get("max_peak_taxel", meta["raw"][1])),
            "max_hold_force": float(row.get("max_hold_force", meta["raw"][2])),
            "touch": float(meta["touch"]),
            "kp": float(meta["kp"]),
            "torque": float(meta["torque"]),
        }
    return _commit_v13_report_patch(ctx, {"recommended_six_levels": merged}, require_unloaded=True)


def activate_slip_thresholds(ctx, *, cop_shift: float, cop_width_shift: float, force_drop_ratio: float) -> str:
    """Persist and hot-reload calibrated 2D slip thresholds."""
    return _commit_v13_report_patch(
        ctx,
        {
            "slip_thresholds": {
                "cop_shift": round(float(np.clip(cop_shift, 0.15, 1.2)), 3),
                "cop_width_shift": round(float(np.clip(cop_width_shift, 0.15, 1.2)), 3),
                "force_drop_ratio": round(float(np.clip(force_drop_ratio, 0.10, 0.50)), 3),
            }
        },
        require_unloaded=True,
    )


def activate_force_curve(ctx, data):
    """Replace only the N conversion. Keep the verified pair, gains and pressure envelope."""
    from rebot_contracts import ForceCalibrationCurve

    curve = ForceCalibrationCurve.model_validate(data)
    return _commit_v13_report_patch(
        ctx,
        {"force_calibration": curve.model_dump(mode="json")},
        require_unloaded=True,
    )
