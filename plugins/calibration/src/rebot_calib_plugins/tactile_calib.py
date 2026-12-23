"""SEN0705 dual-finger 4x8 zero-drift and L1-L6 calibrated threshold persistence."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from rebot_contracts import get_assets_root
from rebot_rt_daemon.tactile_guard import FORCE_TIER_SPECS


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
        from rebot_contracts.v13 import DIGEST, SERIALS, GAINS
        payload.update(model="V13.1", report_sha256=DIGEST, serials=list(SERIALS), gains=list(GAINS))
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


def run_tactile_check(ctx, step="tare"):
    """One calibration path for REST, graph and voice. No out-of-band serial reads."""
    from rebot_contracts import v13
    import time

    bridge, robot = ctx.bridge, ctx.profile.primary_robot()
    if not robot.end_effector.tactile_sensor:
        raise ValueError("当前夹爪不支持触觉标定")
    sd = bridge.sensor_daemon
    mock = bridge.mock_sensors
    use_v13 = v13.installed(ctx.profile)
    strict = use_v13 and not mock
    if step not in ("tare", "left", "right") or (not strict and step != "tare"):
        raise ValueError("无效核验步骤")
    if sd is None or not sd._calibration_lock.acquire(blocking=False):
        raise ValueError("触觉采集服务不可用或正在标定")
    try:
        if not mock:
            tf = bridge.read_tactile()
            if not tf or not tf.sensor_ok:
                raise ValueError("SEN0705 触觉传感器离线 (sensor_ok=false)")
            if bridge.get_safety_status().motors_enabled:
                # v2.0 fix: avoid deadlock with preceding open_jaw step — verify arm/gripper are stationary instead of requiring disable.
                st_cur = bridge.read_joint_state()
                if st_cur is not None and max(abs(float(v)) for v in st_cur.dq_act_rad_s) > 0.08:
                    raise ValueError("机械臂仍在运动中，请等待停稳后再进行触觉归零与核验")
        if step == "tare":
            if strict:
                robot.calibration_status.tactile_stale = True
            sd.request_tare()
        elif sd._pair_stage != step:
            raise ValueError("请依次执行空载归零、左指尖、右指尖核验")
        epoch = sd._pair_epoch
        start = time.monotonic_ns()
        frames = []
        count = 15 if step == "tare" else 5
        while time.monotonic_ns()-start < 2_000_000_000 and len(frames) < count:
            time.sleep(.008)
            f = bridge.read_tactile()
            if f is None or f.monotonic_ns <= start or (frames and f.seq <= frames[-1].seq):
                continue
            if (not f.sensor_ok or not 0 <= time.monotonic_ns()-f.monotonic_ns < 200_000_000
                    or not np.isfinite([f.left_4x8, f.right_4x8]).all()):
                raise ValueError("双指数据不完整或过期")
            if strict:
                if step == "tare" and f.total_force_adc >= 40:
                    raise ValueError("归零后负载过高，请移除接触物")
                if step != "tare":
                    other = "left" if step == "right" else "right"
                    if not (getattr(f, step+"_force_adc") >= 80 and getattr(f, other+"_force_adc") < 40
                            and getattr(f, "cop_"+step+"_rc")[1] <= 3):
                        raise ValueError("请只轻按指定侧指尖并保持，检查左右接线和指尖方向")
            frames.append(f)
        if len(frames) != count or epoch != sd._pair_epoch or sd.robot_cfg is not robot:
            raise ValueError("样本不足、设备重连或装配已改变，请重新归零")
        if not mock and bridge.get_safety_status().motors_enabled:
            st_chk = bridge.read_joint_state()
            if st_chk is not None and max(abs(float(v)) for v in st_chk.dq_act_rad_s) > 0.12:
                raise ValueError("核验期间检测到机械臂运动，核验中止")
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
            try:
                folder = get_assets_root() / "calibrations" / robot.robot_id
                folder.mkdir(parents=True, exist_ok=True)
                snapshot = folder / res.snapshot_path.name
                snapshot.write_bytes(res.snapshot_path.read_bytes())
                if sd._pair_epoch != epoch or sd.robot_cfg is not robot:
                    raise ValueError("核验过程中设备发生变化")
                latest = folder / "tactile_l1_l6_latest.yaml"
                staged = latest.with_suffix(".tmp")
                staged.write_bytes(snapshot.read_bytes())
                staged.replace(latest)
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
        return dict(ok=True, next_step=next_step, noise_floor_adc=res.noise_floor_adc, tiers=res.tier_table,
                    data_source="sim_tactile" if mock else "real_sen0705", snapshot_path=str(snapshot),
                    profile_persisted=persisted, calibration_status=robot.calibration_status.model_dump(mode="json"))
    finally:
        sd._calibration_lock.release()
