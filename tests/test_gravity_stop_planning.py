"""Offline regression tests for gravity planning and release. No CAN access."""
from types import SimpleNamespace
from pathlib import Path
import json

import numpy as np
import pytest
import threading
from unittest.mock import Mock

from rebot_contracts import get_hub_root, load_profile
from rebot_contracts.gravity_commissioning import (
    gravity_options, gravity_release, save_gravity_release, planner_config_digest, invalidate_gravity_release,
)
from rebot_contracts.workspace import RightWall
from rebot_calib_plugins.gravity_safety import calibration_segment_safe, plan_leg, prepare_gravity_motion
from rebot_calib_plugins.plugin_entry import _build_pinocchio_model


@pytest.fixture(scope="module")
def robot():
    return load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml").primary_robot()


def test_recorded_stop_prediction_is_more_conservative_than_geometry(robot):
    wall = RightWall.from_robot(robot)
    wall.margin, wall.delay, wall.decel = .04, .05, 2.8
    # 20:36:40 real incident, final TRAJ_TRACK frame.
    q = np.array([1.029716, .745537, .353209, 1.063849, 1.207280, .916199])
    target = np.array([1.048653, .742801, .368372, 1.098043, 1.163203, .936679])
    dq = np.array([.308239, .018311, -.384533, .041290, -.070498, .117832])
    cmd_dq = np.array([.113616, .113274, -.212932, .119911, -.074444, .168351])
    current, _, predicted, link = wall.predict(q, dq, target, cmd_dq, .005)
    assert current == pytest.approx(.155, abs=.001)
    assert predicted < wall.margin and link == "gripper_end"
    assert wall.predict(q, np.zeros(6), target, cmd_dq, .005)[2] > wall.margin
    assert not wall.preview_calibration_segment(q, target, .28)["ok"]


def test_incident_trace_replay(robot):
    trace = json.loads((Path(__file__).parent / "fixtures/gravity_right_wall_incident.json").read_text())
    wall = RightWall.from_robot(robot)
    wall.margin, wall.delay, wall.decel = .04, .05, 2.8
    predicted = []
    for frame in trace["samples"]:
        current, _, stop, _ = wall.predict(np.array(frame["q"]), np.array(frame["dq"]),
                                          np.array(frame["target"]), np.array(frame["target_dq"]), .005)
        predicted.append((frame, current, stop))
    event, current, stop = next(row for row in predicted if row[0]["wall"][3] == trace["reason"])
    assert event["relative_ms"] == 0 and event["mode"] == "TRAJ_TRACK"
    assert current > .15 and stop < wall.margin
    assert any(frame["mode"] == "ESTOP_LATCHED" for frame, _, _ in predicted)


def test_release_is_bound_to_assembly_version_and_settings(robot, tmp_path, monkeypatch):
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    signature = RightWall.from_robot(robot).signature
    wall_record = RightWall.acceptance_path(robot)
    wall_record.parent.mkdir(parents=True)
    wall_record.write_text(json.dumps(dict(signature=signature, minus_y_confirmed=True,
        envelope_confirmed=True, loaded_stop_verified=True, margin_m=.04,
        latency_s=.05, min_decel_rad_s2=2.8)))
    assert not gravity_release(robot, signature, {"num_poses": 40})[0]
    preview_ev = dict(mode="preview_only", step_count=0, spot_checked=0, hover_count=0,
                      min_clearance_m=.12, min_prediction_m=.07, max_velocity_rad_s=.28)
    evidence = dict(step_count=100, min_clearance_m=.12, min_prediction_m=.07, max_velocity_rad_s=.3,
                    hover_count=3, max_hover_sag_deg=1., max_hover_drop_mm=4., max_hover_rise_mm=3.)
    save_gravity_release(robot, signature, 40, "a" * 64, field_verified=True, field_evidence=preview_ev)
    assert gravity_release(robot, signature, {"num_poses": 40})[0]
    save_gravity_release(robot, signature, 40, "a" * 64, field_verified=True, field_evidence=evidence)
    assert gravity_release(robot, signature, {"num_poses": 40})[0]
    assert not gravity_release(robot, "assembly-b", {"num_poses": 40})[0]
    assert not gravity_release(robot, signature, {"num_poses": 20})[0]
    assert not gravity_release(robot, signature, {"num_poses": 40, "bidirectional": False})[0]
    assert not gravity_release(robot, signature, {"num_poses": 40, "max_speed_rad_s": float("nan")})[0]
    with pytest.raises(ValueError):
        save_gravity_release(robot, "assembly-a", 20, "a" * 64, field_verified=False, field_evidence=evidence)
    changed = robot.model_copy(deep=True)
    changed.home_joints_rad[0] += .01
    assert planner_config_digest(changed) != planner_config_digest(robot)
    assert not gravity_release(changed, signature, {"num_poses": 40})[0]
    with pytest.raises(ValueError):
        gravity_options({"enable_trim_probe": False})
    for n in (20, 80):
        save_gravity_release(robot, signature, n, "a" * 64, field_verified=True, field_evidence=preview_ev)
    with pytest.raises(ValueError):
        save_gravity_release(robot, signature, 40, "a" * 64, field_verified=True,
                             field_evidence=preview_ev | {"min_prediction_m": .03})
    with pytest.raises(ValueError):
        save_gravity_release(robot, signature, 40, "a" * 64, field_verified=True,
                             field_evidence=preview_ev | {"max_velocity_rad_s": .7})
    with pytest.raises(ValueError):
        save_gravity_release(robot, signature, 40, "a" * 64, field_verified=True,
                             field_evidence=evidence | {"max_hover_sag_deg": 4.0})
    invalidate_gravity_release(robot, signature, None, "safety_aborted")
    assert all(not gravity_release(robot, signature, {"num_poses": n})[0] for n in (20, 40, 80))


def test_route_tries_via_before_slowing():
    class Wall:
        def preview_calibration_segment(self, a, b, speed):
            direct = a[0] == 1 and b[0] == 2
            return {"ok": not direct}
    checker = SimpleNamespace(q_lo=np.full(6, -3.), q_hi=np.full(6, 3.),
                              segment_safe=lambda a, b, **kwargs: True)
    legs = plan_leg(Wall(), checker, [1, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0], .28)
    assert len(legs) == 2 and legs[0]["speed"] == .28 and legs[1]["q"][0] == 2


def test_collision_sampling_scales_with_joint_displacement():
    checker = SimpleNamespace(segment_safe=Mock(return_value=True))
    assert calibration_segment_safe(checker, np.zeros(6), [2., 0, 0, 0, 0, 0])
    assert checker.segment_safe.call_args.kwargs["steps"] >= 120
    assert not calibration_segment_safe(checker, np.zeros(6), [float("nan")] * 6)


def test_standard_full_plan_offline(robot):
    wall = RightWall.from_robot(robot)
    # Use the recorded acceptance when present, otherwise conservative defaults.
    wall.check_acceptance(robot)
    plan = prepare_gravity_motion(_build_pinocchio_model(robot), robot, wall, robot.home_joints_rad)
    assert len(plan["visits"]) == 80 and len(plan["probes"]) == 6 and len(plan["validation"]) == 3
    assert plan["diag"]["base_regressor_rank"] == 10
    assert plan["diag"]["base_regressor_cond"] <= 800
    assert all(.05 <= v["target_speed"] <= .28 for v in plan["visits"])
    assert all(v["transit"] for v in plan["visits"])
    assert all(len(p["transit"]) == 2 for p in plan["probes"])


def test_failed_hover_restores_original_gravity_without_saving(robot, tmp_path, monkeypatch):
    from rebot_calib_plugins import plugin_entry as mod
    from rebot_core import PluginResult
    from rebot_contracts import ExecutionMode

    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    profile = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    r = profile.primary_robot()
    original = r.mit_v15.model_dump(mode="json")
    from rebot_contracts.gravity_commissioning import GRAVITY_RUNTIME_FIELDS
    runtime = dict(ok=True, gravity={k: original[k] for k in GRAVITY_RUNTIME_FIELDS},
                   gravity_stale=True, gravity_verified_digest="", kp=[50.] * 6,
                   kd_near=[2.] * 6, kd_far=[2.] * 6)
    runtime["gravity"]["gravity_ff_scale"] = list(original["gravity_ff_scale"])
    runtime["gravity"]["gravity_ff_scale"][1] += .05
    ctx = SimpleNamespace(profile=profile, bridge=SimpleNamespace(backend_name="real", trigger_estop=Mock(),
                          get_calibration_runtime=lambda: runtime),
                          execution_mode=ExecutionMode.REAL_AUTO, cancel_event=threading.Event(),
                          prepared_gravity_plan={"plan": {"validation_legs": []}},
                          gravity_fit_artifact=None, persist_profile=Mock())
    monkeypatch.setattr(mod, "gravity_release", lambda *args: (True, ""))
    monkeypatch.setattr(mod, "save_profile_snapshot", Mock())
    def collect(*args):
        r.mit_v15.gravity_ff_scale[1] += .1
        r.calibration_status.gravity_stale = True
        return PluginResult(ok=True, summary="fit", data={"validation_poses": []})
    monkeypatch.setattr(mod, "_collect_gravity", collect)
    monkeypatch.setattr(mod, "_run_gravity_comp_test_plugin", lambda *args: PluginResult(ok=False, summary="failed"))
    apply = Mock()
    monkeypatch.setattr(mod, "_apply_gravity", apply)
    result = mod._run_auto_gravity_friction_plugin(ctx, {})
    assert not result.ok and result.error == "hover_validation_failed"
    assert r.mit_v15.model_dump(mode="json") == original
    assert apply.call_count == 1
    assert apply.call_args.args[1].gravity_ff_scale == runtime["gravity"]["gravity_ff_scale"]
    ctx.persist_profile.assert_not_called()


def test_fault_during_profile_commit_restores_persisted_parameters(tmp_path, monkeypatch):
    from rebot_calib_plugins import plugin_entry as mod
    from rebot_core import PluginResult
    from rebot_contracts import ExecutionMode
    from rebot_contracts.gravity_commissioning import GRAVITY_RUNTIME_FIELDS

    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    profile = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    r = profile.primary_robot()
    original = r.mit_v15.model_dump(mode="json")
    runtime = dict(ok=True, gravity={k: original[k] for k in GRAVITY_RUNTIME_FIELDS},
                   gravity_stale=True, gravity_verified_digest="", kp=[50.] * 6,
                   kd_near=[2.] * 6, kd_far=[2.] * 6)
    saved = []
    def persist():
        saved.append(r.mit_v15.gravity_ff_scale[1])
        return True
    bridge = SimpleNamespace(backend_name="real", trigger_estop=Mock(),
        get_calibration_runtime=lambda: runtime,
        get_safety_status=lambda: SimpleNamespace(estop_latched=False, m6_fault_latched=False))
    ctx = SimpleNamespace(profile=profile, bridge=bridge, execution_mode=ExecutionMode.REAL_AUTO,
        cancel_event=threading.Event(), prepared_gravity_plan={"plan": {"validation_legs": []}},
        gravity_fit_artifact=None, persist_profile=persist)
    signature = RightWall.from_robot(r).signature
    monkeypatch.setattr(mod, "gravity_release", lambda *args: (True, ""))
    monkeypatch.setattr(RightWall, "check_acceptance", lambda *args: True)
    monkeypatch.setattr(mod, "save_profile_snapshot", Mock())
    monkeypatch.setattr(mod, "_apply_gravity", Mock())
    monkeypatch.setattr(mod, "_measured", Mock(side_effect=[None, None, RuntimeError("fault epoch changed")]))
    def collect(*args):
        r.mit_v15.gravity_ff_scale[1] += .1
        ctx.gravity_fit_artifact = SimpleNamespace()
        return PluginResult(ok=True, summary="fit", data={"validation_poses": [], "wall_signature": signature})
    monkeypatch.setattr(mod, "_collect_gravity", collect)
    monkeypatch.setattr(mod, "_run_gravity_comp_test_plugin", lambda *args: PluginResult(ok=True, summary="passed"))
    def snapshot(_, folder):
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "verified.yaml"
        path.write_text("verified")
        return path
    monkeypatch.setattr(mod, "save_deferred_dynamics_snapshot", snapshot)
    with pytest.raises(RuntimeError, match="fault epoch changed"):
        mod._run_auto_gravity_friction_plugin(ctx, {})
    assert saved == pytest.approx([original["gravity_ff_scale"][1] + .1, original["gravity_ff_scale"][1]])
    assert r.mit_v15.model_dump(mode="json") == original
    assert not list(tmp_path.rglob("dynamics_latest.yaml"))
    assert not list(tmp_path.rglob("dynamics_latest.tmp"))


def test_deferred_fit_writes_only_when_explicitly_saved(tmp_path):
    from rebot_calib_plugins.gravity_friction_sysid import fit_gravity_and_friction, save_deferred_dynamics_snapshot

    t = np.linspace(0, 2 * np.pi, 80)
    gravity = np.column_stack([np.sin(t + j) for j in range(6)])
    velocity = np.column_stack([.2 * np.cos(t + j) for j in range(6)])
    fit = fit_gravity_and_friction(gravity, gravity + .1 * np.tanh(velocity / .03), velocity,
                                   save_dir=tmp_path, write_snapshot=False, defer_snapshot=True)
    assert fit.snapshot_path is None and not list(tmp_path.iterdir())
    path = save_deferred_dynamics_snapshot(fit, tmp_path)
    assert path.exists()


@pytest.mark.parametrize("feedback_ok", [True, False])
def test_field_step_aborts_on_stale_feedback(feedback_ok):
    import time
    from rebot_contracts import JointState, SafetyStatus
    from rebot_calib_plugins.gravity_field_check import run_field_step

    q = [0.] * 6
    bridge = SimpleNamespace(
        read_joint_state=lambda: JointState(q_act_rad=q, q_cmd_rad=q, motors_enabled=True,
                                             monotonic_ns=time.monotonic_ns()),
        get_safety_status=lambda: SafetyStatus(motors_enabled=True, can_feedback_fresh=feedback_ok,
                                               can_feedback_count=7),
        trigger_estop=Mock(),
    )
    def move(*args, **kwargs):
        time.sleep(.08)
        return {"ok": True}
    bridge.stream_joint_trajectory = move
    wall = SimpleNamespace(margin=.04, predict=lambda *args: (.15, "link", .10, "link"),
                           clearances=lambda q: np.array([.15]))
    checker = SimpleNamespace(segment_safe=lambda *args, **kwargs: True)
    step = dict(q=q, speed=.1, hover=False)
    if feedback_ok:
        evidence = run_field_step(bridge, None, None, None, step, threading.Event(), wall, checker)
        assert evidence["count"] > 0 and evidence["min_prediction_m"] == .10
        bridge.trigger_estop.assert_not_called()
    else:
        with pytest.raises(RuntimeError):
            run_field_step(bridge, None, None, None, step, threading.Event(), wall, checker)
        bridge.trigger_estop.assert_called_once()


def test_offline_plan_evidence_and_spot_checks(robot):
    from rebot_calib_plugins.gravity_field_check import offline_plan_evidence, spot_check_steps

    wall = RightWall.from_robot(robot)
    wall.check_acceptance(robot)
    plan = prepare_gravity_motion(_build_pinocchio_model(robot), robot, wall, robot.home_joints_rad, num_poses=20)
    ev = offline_plan_evidence(plan, wall, robot.home_joints_rad)
    assert ev["mode"] == "preview_only" and ev["step_count"] == 0 and ev["hover_count"] == 0
    assert ev["min_prediction_m"] > wall.margin and ev["min_clearance_m"] > wall.margin
    assert 0 < ev["max_velocity_rad_s"] <= .28
    spots = spot_check_steps(plan, wall, max_spots=3)
    assert 1 <= len(spots) <= 3
    assert all(not s["hover"] and "clearance_mm" in s for s in spots)
    clearances = [s["clearance_mm"] for s in spots]
    assert clearances == sorted(clearances)


def test_plan_leg_tolerates_zero_stop_encoder_jitter_and_rejects_real_overlimit(robot):
    from rebot_calib_plugins.two_stage_sysid import MuJoCoSelfCollisionChecker

    dyn = _build_pinocchio_model(robot)
    wall = RightWall.from_robot(robot)
    wall.check_acceptance(robot)
    q_init = np.array([-0.0242, -0.0004, -0.0058, -0.0019, 0.0073, -0.0157])
    q_home = np.asarray(robot.home_joints_rad, float)
    checker = MuJoCoSelfCollisionChecker(dyn, robot.assets.mjcf, safety_cfg=robot.safety_shield, for_runtime=True)
    checker.wall.margin = wall.margin
    legs = plan_leg(wall, checker, q_init, q_home, 0.28, allow_start_at_limit=True)
    assert legs and legs[-1]["q"] == pytest.approx(q_home.tolist())
    # Subsequent small encoder jitter (-0.003 rad) still passes measured-path check.
    q_jitter = q_init.copy()
    q_jitter[2] -= 0.003
    assert calibration_segment_safe(checker, q_jitter, legs[0]["q"])
    # Genuine out-of-limit start pose must still be rejected.
    q_bad = q_init.copy()
    q_bad[1] = -0.20
    with pytest.raises(ValueError, match="就绪起点超出关节硬限位"):
        plan_leg(wall, checker, q_bad, q_home, 0.28, allow_start_at_limit=True)


def test_full_plan_maintains_soft_brake_headroom_and_runtime_checker_tolerates_low_kp_sag(robot):
    from rebot_calib_plugins.gravity_field_check import offline_plan_evidence
    from rebot_calib_plugins.two_stage_sysid import MuJoCoSelfCollisionChecker

    dyn = _build_pinocchio_model(robot)
    wall = RightWall.from_robot(robot)
    wall.check_acceptance(robot)
    q_home = np.asarray(robot.home_joints_rad, float)
    plan = prepare_gravity_motion(dyn, robot, wall, q_home, num_poses=40, speed=0.28)
    ev = offline_plan_evidence(plan, wall, q_home)
    assert ev["min_prediction_m"] >= wall.margin + 0.035

    live = MuJoCoSelfCollisionChecker(dyn, robot.assets.mjcf, safety_cfg=robot.safety_shield, for_runtime=True)
    live.wall.margin = wall.margin
    kp_low = np.array([50.0, 50.0, 50.0, 25.0, 20.0, 15.0])
    scale = np.asarray(robot.mit_v15.gravity_ff_scale[:6], float)
    false_violations = []
    for i, v in enumerate(plan["visits"], 1):
        for key in ("pre_q", "target_q"):
            q = v.get(key)
            if q is None:
                continue
            q = np.asarray(q, float)
            g = dyn.gravity(q)
            ff = g * scale
            ff[0] = 0.0
            q_act = q - (g - ff) / kp_low
            q_act[0] = q[0]
            viol = live.violation(q_act)
            if viol is not None:
                false_violations.append((i, key, viol))
    assert not false_violations, f"Unexpected runtime checker violations: {false_violations[:5]}"
    # Genuine hard-limit violation is still rejected.
    q_hard_bad = q_home.copy()
    q_hard_bad[1] = -0.15
    assert live.violation(q_hard_bad) == "joint_limit"


def test_compute_applied_static_base_matches_rt_clamping_for_digest(robot):
    from rebot_contracts import HARD_MAX_GRAVITY_BIAS_NM, HARD_MAX_STATIC_BASE_PARAM
    from rebot_contracts.workspace import gravity_digest
    from rebot_calib_plugins.gravity_friction_sysid import DynamicsCalibResult, compute_applied_static_base

    fit = DynamicsCalibResult(
        gravity_scale=[0.0, 1.0, 1.0, 1.0, 1.0, 0.0],
        torque_bias_nm=[0.0] * 6,
        coulomb_nm=[0.0] * 6,
        viscous_nms_rad=[0.0] * 6,
        residual_rmse_nm=0.1,
        static_base_accepted=True,
        static_base_cols=[1, 2, 3],
        static_base_params=[float(HARD_MAX_STATIC_BASE_PARAM) * 2.0, -float(HARD_MAX_STATIC_BASE_PARAM) * 2.0, 0.1234567],
        static_base_offset_nm=[0.5, float(HARD_MAX_GRAVITY_BIAS_NM[1]) * 2.0, -float(HARD_MAX_GRAVITY_BIAS_NM[2]) * 2.0, 0.0, 0.0, 0.0],
        static_base_hash="abc123",
    )
    applied = compute_applied_static_base(fit)
    assert applied["gravity_static_base_params"][0] == pytest.approx(HARD_MAX_STATIC_BASE_PARAM)
    assert applied["gravity_static_base_params"][1] == pytest.approx(-HARD_MAX_STATIC_BASE_PARAM)
    assert applied["gravity_static_base_offset_nm"][0] == 0.0
    assert applied["gravity_static_base_offset_nm"][1] == pytest.approx(HARD_MAX_GRAVITY_BIAS_NM[1])
    assert applied["gravity_static_base_offset_nm"][2] == pytest.approx(-HARD_MAX_GRAVITY_BIAS_NM[2])

    cfg_hub = robot.mit_v15.model_copy(update=applied, deep=True)
    # Simulate RT daemon's identical clamping.
    cfg_rt = cfg_hub.model_copy(deep=True)
    cfg_rt.gravity_static_base_params = [
        round(max(-float(HARD_MAX_STATIC_BASE_PARAM), min(float(HARD_MAX_STATIC_BASE_PARAM), float(p))), 6)
        for p in cfg_rt.gravity_static_base_params
    ]
    cfg_rt.gravity_static_base_offset_nm = [
        0.0 if i == 0 else round(max(-float(HARD_MAX_GRAVITY_BIAS_NM[i]), min(float(HARD_MAX_GRAVITY_BIAS_NM[i]), float(x))), 4)
        for i, x in enumerate(cfg_rt.gravity_static_base_offset_nm)
    ]
    assert gravity_digest("sig", cfg_hub) == gravity_digest("sig", cfg_rt)
