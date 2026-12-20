"""Unit & integration tests for PolicyIK-style TCP Fixed-Point Multi-Pose Motion (`TCP_PIVOT`)."""

from __future__ import annotations

import math
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from rebot_agent import SkillLoader
from rebot_contracts import (
    ControlMode,
    ExecutionMode,
    RTCommandPacket,
    SafetyStatus,
    get_hub_root,
    load_profile,
    resolve_asset_path,
)
from rebot_core import BeliefStore, PluginExecutionContext, PluginRegistry, VramSlotManager
from rebot_gateway import ReBotGatewayContext, create_gateway_app
from rebot_rt_daemon import ReBotRTDaemon
from rebot_rt_daemon.backends import MockArmBackend
from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel
from rebot_rt_daemon.tcp_pivot import TcpPivotController, virtual_tcp_fk_and_jacobian_3d
from rebot_teleop_plugins.tcp_pivot_controller import (
    TcpPivotIKSolver,
    _rpy_local_to_rot,
    plan_tcp_pivot_orbit,
    virtual_tcp_fk_and_jacobian,
)


def _profile_path() -> Path:
    return get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"


def test_virtual_tcp_fk_and_jacobian_matches_finite_difference() -> None:
    prof = load_profile(_profile_path())
    robot = prof.primary_robot()
    dyn = PinocchioDynamicsModel(
        resolve_asset_path(robot.assets.urdf),
        tcp_frame=robot.assets.tcp_frame,
        joint_offset_rad=robot.joint_offset_rad,
    )
    q = np.array(robot.home_joints_rad, dtype=np.float64)
    eps = 1e-6

    for offset_m in (0.0, 0.05):
        _, _, J_v = virtual_tcp_fk_and_jacobian(dyn.fk_and_jacobian, q, tcp_offset_m=offset_m)
        J_fd = np.zeros((3, 6), dtype=np.float64)
        for i in range(6):
            dq = np.zeros(6, dtype=np.float64)
            dq[i] = eps
            p_plus, _, _ = virtual_tcp_fk_and_jacobian(dyn.fk_and_jacobian, q + dq, tcp_offset_m=offset_m)
            p_minus, _, _ = virtual_tcp_fk_and_jacobian(dyn.fk_and_jacobian, q - dq, tcp_offset_m=offset_m)
            J_fd[:, i] = (p_plus - p_minus) / (2.0 * eps)
        assert np.allclose(J_v[:3, :], J_fd, atol=1e-5)


def test_tcp_pivot_ik_solver_accuracy_and_offset() -> None:
    prof = load_profile(_profile_path())
    robot = prof.primary_robot()
    dyn = PinocchioDynamicsModel(
        resolve_asset_path(robot.assets.urdf),
        tcp_frame=robot.assets.tcp_frame,
        joint_offset_rad=robot.joint_offset_rad,
    )
    solver = TcpPivotIKSolver(
        dyn.fk_and_jacobian,
        dyn.q_min,
        dyn.q_max,
        joint_margin_rad=robot.safety_shield.ik_limit_margin_rad,
    )
    q_seed = np.array(robot.home_joints_rad, dtype=np.float64)

    for offset_m in (0.0, 0.04):
        p_anchor, R_anchor, _ = virtual_tcp_fk_and_jacobian(dyn.fk_and_jacobian, q_seed, offset_m)
        q_cur = q_seed.copy()
        for roll_d, pitch_d, yaw_d in (
            (18.0, 0.0, 0.0),
            (35.0, 15.0, -12.0),
            (-25.0, -18.0, 16.0),
            (0.0, 0.0, 0.0),
        ):
            R_des = R_anchor @ _rpy_local_to_rot(
                math.radians(roll_d),
                math.radians(pitch_d),
                math.radians(yaw_d),
            )
            res = solver.solve(p_anchor, R_des, q_cur, tcp_offset_m=offset_m)
            assert res.pos_err_mm < 1.0, (offset_m, roll_d, pitch_d, yaw_d, res)
            assert res.rot_err_deg < 1.0, (offset_m, roll_d, pitch_d, yaw_d, res)
            q_cur = res.q_sol


def test_plan_tcp_pivot_orbit_all_patterns_and_auto_scale() -> None:
    prof = load_profile(_profile_path())
    q0 = prof.primary_robot().home_joints_rad

    for pat in (
        "multi_pose_medley",
        "spiral_cone",
        "sway_twist",
        "clover_star",
        "hemisphere_wander",
        "cone_roll",
        "cone_sweep",
        "figure8",
        "axis_demo",
    ):
        plan = plan_tcp_pivot_orbit(
            prof,
            q0,
            pattern=pat,  # type: ignore[arg-type]
            pitch_amp_deg=24.0,
            yaw_amp_deg=24.0,
            roll_amp_deg=50.0,
            cycles=1,
            steps_per_cycle=60,
        )
        assert plan.ok is True, (pat, plan.error)
        assert plan.max_pos_err_mm < 2.0, (pat, plan.max_pos_err_mm)
        assert plan.max_joint_jump_rad <= 0.30, (pat, plan.max_joint_jump_rad)
        if pat == "multi_pose_medley":
            assert len(plan.q_traj) == 301
        else:
            assert len(plan.q_traj) == 61
        assert plan.rpy_traj_deg[0] == [0.0, 0.0, 0.0]
        assert plan.rpy_traj_deg[-1] == [0.0, 0.0, 0.0]
        assert np.allclose(plan.q_traj[0], plan.q_traj[-1], atol=2e-3)

    # Oversized requested amplitude triggers auto-scaling into feasible range
    scaled = plan_tcp_pivot_orbit(
        prof,
        q0,
        pattern="cone_roll",
        pitch_amp_deg=45.0,
        yaw_amp_deg=45.0,
        roll_amp_deg=85.0,
        auto_scale_amplitude=True,
    )
    assert scaled.ok is True
    assert 0.0 < scaled.applied_scale <= 1.0
    assert scaled.max_pos_err_mm < 3.0

    # Without auto-scaling, extreme infeasible amplitude rejects cleanly
    unscaled_fail = plan_tcp_pivot_orbit(
        prof,
        q0,
        pattern="cone_roll",
        pitch_amp_deg=80.0,
        yaw_amp_deg=80.0,
        roll_amp_deg=110.0,
        auto_scale_amplitude=False,
    )
    assert unscaled_fail.ok is False
    assert unscaled_fail.error != ""


def test_teleop_tcp_pivot_orbit_plugin_and_safety_guards(tmp_path: Path) -> None:
    prof = load_profile(_profile_path())
    belief = BeliefStore()
    vram = VramSlotManager()
    reg = PluginRegistry()
    reg.discover_builtin_plugins()
    assert reg.get("teleop.tcp_pivot_orbit") is not None

    # 1. REAL_DRY_RUN shadow preview
    class _DryBridge:
        backend_name = "mock"
        robot_id = "b601_rs_primary"

        def read_joint_state(self) -> Any:
            return belief.joint_state

    dry_ctx = PluginExecutionContext(
        bridge=_DryBridge(),
        belief=belief,
        profile=prof,
        vram=vram,
        execution_mode=ExecutionMode.REAL_DRY_RUN,
    )
    r_dry = reg.execute_plugin("teleop.tcp_pivot_orbit", dry_ctx, {"pattern": "cone_roll"})
    assert r_dry.ok is True
    assert r_dry.data["dry_run"] is True
    assert len(r_dry.shadow_trajectory) >= 30
    assert len(r_dry.shadow_tcp_path) == len(r_dry.shadow_trajectory)

    # 2. Central real-hardware motor & E-Stop guards
    class _RealStubBridge:
        backend_name = "real"
        robot_id = "b601_rs_primary"

        def __init__(self) -> None:
            self.safety = SafetyStatus(robot_id="b601_rs_primary", motors_enabled=False, estop_latched=False)

        def get_safety_status(self) -> SafetyStatus:
            return self.safety

        def read_joint_state(self) -> Any:
            return belief.joint_state

    stub = _RealStubBridge()
    real_ctx = PluginExecutionContext(
        bridge=stub,
        belief=belief,
        profile=prof,
        vram=vram,
        execution_mode=ExecutionMode.REAL_STEP,
    )
    r_disabled = reg.execute_plugin("teleop.tcp_pivot_orbit", real_ctx, {"pattern": "cone_roll"})
    assert r_disabled.ok is False and r_disabled.error == "real_motors_disabled"

    stub.safety = SafetyStatus(robot_id="b601_rs_primary", motors_enabled=True, estop_latched=True)
    r_estop = reg.execute_plugin("teleop.tcp_pivot_orbit", real_ctx, {"pattern": "cone_roll"})
    assert r_estop.ok is False and r_estop.error == "estop_or_m6_latched"

    # 3. SIM_RUN end-to-end execution on Gateway mock backend
    tag = uuid.uuid4().hex[:6]
    gw_ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"t_tp_{tag}",
        socket_path=tmp_path / f"rt_tp_{tag}.sock",
    )
    gw_ctx.start()
    try:
        sim_ctx = PluginExecutionContext(
            bridge=gw_ctx.bridge,
            belief=gw_ctx.belief,
            profile=gw_ctx.profile,
            vram=gw_ctx.vram,
            execution_mode=ExecutionMode.SIM_RUN,
        )
        # Move to ready with closed gripper -> commands gripper & arm to converged ready+closed pose
        r_ready = reg.execute_plugin(
            "teleop.move_ready",
            sim_ctx,
            {"close_gripper": True, "wait_in_mock": True, "settle_s": 0.2},
        )
        assert r_ready.ok is True
        st_after_ready = gw_ctx.bridge.read_joint_state()
        assert st_after_ready is not None
        assert st_after_ready.gripper_deg <= 1.0

        # Finite mode closes gripper all the way to closed_deg & runs cleanly
        r_fin = reg.execute_plugin(
            "teleop.tcp_pivot_orbit",
            sim_ctx,
            {"pattern": "figure8", "period_s": 5.0, "continuous": False},
        )
        assert r_fin.ok is True
        assert r_fin.data["dry_run"] is False
        assert r_fin.data["continuous"] is False
        assert r_fin.data["gripper_deg"] <= 1.0
        assert r_fin.data["max_pos_err_mm"] < 2.0
        st_after_fin = gw_ctx.bridge.read_joint_state()
        assert st_after_fin is not None
        assert st_after_fin.gripper_deg <= 1.0

        # Continuous mode (default) launches L0 200 Hz closed-loop TCP_PIVOT with closed gripper
        r_sim = reg.execute_plugin(
            "teleop.tcp_pivot_orbit",
            sim_ctx,
            {"pattern": "multi_pose_medley", "period_s": 5.0},
        )
        assert r_sim.ok is True
        assert r_sim.data["continuous"] is True
        assert r_sim.data["pivot_state"] == "RUNNING"
        assert r_sim.data["gripper_deg"] <= 1.0
        piv_st = gw_ctx.bridge.get_tcp_pivot_status()
        assert piv_st["active"] is True
        assert piv_st["telemetry"]["state"] == "RUNNING"
        assert piv_st["telemetry"]["gripper_deg"] <= 1.0
        assert len(piv_st["config"]["tcp_offset_xyz_m"]) == 3
        assert abs(piv_st["config"]["tcp_offset_xyz_m"][0] - 0.0286) < 1e-4
        gw_ctx.bridge.stop_tcp_pivot(return_to_anchor=False)
        assert gw_ctx.bridge.get_tcp_pivot_status()["active"] is False
    finally:
        gw_ctx.stop()


def test_digital_twin_v15_tcp_pivot_mode_and_safety_armor(tmp_path: Path) -> None:
    tag = uuid.uuid4().hex[:6]
    ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"t_piv_{tag}",
        socket_path=tmp_path / f"rt_piv_{tag}.sock",
    )
    ctx.start()
    try:
        client = TestClient(create_gateway_app(ctx))
        r_open = client.post(
            "/api/twin/teleop/open",
            json={"mode": "TCP_PIVOT", "max_speed_deg_s": 25.0},
        )
        assert r_open.status_code == 200
        st0 = r_open.json()["twin_teleop"]
        assert st0["active"] is True
        assert st0["mode"] == "TCP_PIVOT"
        assert st0["armed"] is False
        assert st0["gripper_des_deg"] <= 1.0
        assert st0["pivot_pattern"] == "multi_pose_medley"

        # Mock arm boots at the zero cradle (J2/J3 on their lower limits, near-singular wrist), which is
        # not a meaningful pivot pose. Reset the virtual target to HOME; this re-captures the TCP anchor.
        r_home = client.post("/api/twin/teleop/home")
        assert r_home.status_code == 200
        st0 = r_home.json()["twin_teleop"]
        assert st0["mode"] == "TCP_PIVOT"
        anchor0 = list(st0["pivot_anchor_xyz"])

        # Manual RPY solve keeps TCP anchored within < 1 mm
        r_manual = client.post(
            "/api/twin/teleop/command",
            json={"mode": "TCP_PIVOT", "pivot_rpy_deg": [20.0, -12.0, 10.0]},
        )
        assert r_manual.status_code == 200
        st_m = r_manual.json()["twin_teleop"]
        assert st_m["pivot_pattern"] == "manual"
        assert st_m["pivot_pos_err_mm"] < 1.0
        assert st_m["pivot_anchor_xyz"] == anchor0

        # Auto-orbit runs in DISARMED 3D ghost preview, then toggle pause & smooth return stop
        r_auto = client.post(
            "/api/twin/teleop/command",
            json={
                "mode": "TCP_PIVOT",
                "pivot_pattern": "multi_pose_medley",
                "pivot_auto_running": True,
                "pivot_period_s": 4.0,
            },
        )
        assert r_auto.status_code == 200
        time.sleep(0.20)
        st_auto = client.get("/api/twin/teleop/state").json()["twin_teleop"]
        assert st_auto["pivot_auto_running"] is True
        assert st_auto["pivot_state"] == "RUNNING"
        assert st_auto["gripper_des_deg"] <= 1.0
        assert st_auto["pivot_pos_err_mm"] < 2.0

        # Pause holds attitude in place, keeps gripper closed
        r_pause = client.post("/api/twin/teleop/pivot/toggle", json={})
        assert r_pause.status_code == 200
        st_pause = r_pause.json()["twin_teleop"]
        assert st_pause["pivot_state"] == "PAUSED"
        assert st_pause["pivot_auto_running"] is False
        assert st_pause["gripper_des_deg"] <= 1.0

        # Resume continues smoothly
        r_resume = client.post("/api/twin/teleop/pivot/toggle", json={})
        assert r_resume.status_code == 200
        assert r_resume.json()["twin_teleop"]["pivot_state"] == "RUNNING"
        time.sleep(0.25)

        # Stop smoothly returns to [0,0,0] anchor attitude -> settles at IDLE with gripper closed
        r_stop = client.post("/api/twin/teleop/pivot/stop", json={"return_to_anchor": True})
        assert r_stop.status_code == 200
        assert r_stop.json()["twin_teleop"]["pivot_state"] in ("STOPPING", "IDLE")
        deadline = time.monotonic() + 4.0
        st_settled = r_stop.json()["twin_teleop"]
        while time.monotonic() < deadline and st_settled["pivot_state"] != "IDLE":
            time.sleep(0.08)
            st_settled = client.get("/api/twin/teleop/state").json()["twin_teleop"]
            assert st_settled["pivot_pos_err_mm"] < 2.0
        assert st_settled["pivot_state"] == "IDLE"
        assert st_settled["pivot_rpy_deg"] == [0.0, 0.0, 0.0]
        assert st_settled["gripper_des_deg"] <= 1.0

        # Pre-arm > 8 deg guard: drive manual pose > 8 deg away, verify arming rejected until sync
        client.post(
            "/api/twin/teleop/command",
            json={"mode": "TCP_PIVOT", "pivot_rpy_deg": [65.0, 25.0, -25.0]},
        )
        arm_bad = client.post("/api/twin/teleop/arm", json={"armed": True}).json()
        assert arm_bad["ok"] is False
        assert arm_bad["error"] == "pre_arm_alignment_exceeded"

        # Sync resets q_des -> q_act & re-captures anchor, allowing clean ARM
        r_sync = client.post("/api/twin/teleop/sync").json()
        assert r_sync["twin_teleop"]["align_err_deg"] <= 0.1
        assert r_sync["twin_teleop"]["pivot_auto_running"] is False

        arm_ok = client.post("/api/twin/teleop/arm", json={"armed": True}).json()
        assert arm_ok["ok"] is True and arm_ok["armed"] is True

        # Start live auto-orbit while armed
        client.post(
            "/api/twin/teleop/command",
            json={"mode": "TCP_PIVOT", "pivot_pattern": "cone_roll", "pivot_auto_running": True},
        )
        time.sleep(0.12)
        assert ctx.twin_v15.status_dict()["pivot_auto_running"] is True

        # E-Stop disarms & pauses auto-orbit immediately
        ctx.twin_v15.on_estop()
        st_estop = ctx.twin_v15.status_dict()
        assert st_estop["armed"] is False
        assert st_estop["pivot_auto_running"] is False
    finally:
        ctx.stop()


def test_tcp_pivot_skill_and_agent_nl_routing(tmp_path: Path) -> None:
    loader = SkillLoader()
    skills = {s.name: s for s in loader.list_skills()}
    assert "tcp_pivot_multi_pose" in skills and skills["tcp_pivot_multi_pose"].has_workflow
    wf = loader.load_workflow("tcp_pivot_multi_pose")
    assert [n.plugin for n in wf.nodes] == ["teleop.move_ready", "teleop.tcp_pivot_orbit"]
    assert wf.nodes[0].params.get("close_gripper") is True
    assert wf.nodes[1].params.get("pattern") == "multi_pose_medley"
    assert wf.nodes[1].params.get("continuous") is True
    assert wf.nodes[1].params.get("close_gripper") is True

    tag = uuid.uuid4().hex[:6]
    ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"t_nl_tp_{tag}",
        socket_path=tmp_path / f"rt_nl_tp_{tag}.sock",
    )
    ctx.start()
    try:
        client = TestClient(create_gateway_app(ctx))
        r1 = client.post("/api/agent/chat", json={"message": "执行TCP定点多姿态环绕", "execution_mode": "SIM_RUN"})
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["reflex_action"] == "tcp_pivot_orbit_proposed"
        assert b1["proposed_graph"]["nodes"][0]["plugin"] == "teleop.tcp_pivot_orbit"
        assert b1["proposed_graph"]["nodes"][0]["params"]["pattern"] == "multi_pose_medley"
        assert b1["proposed_graph"]["nodes"][0]["params"]["continuous"] is True
        assert b1["proposed_graph"]["nodes"][0]["params"]["close_gripper"] is True

        r2 = client.post("/api/agent/chat", json={"message": "执行TCP定点8字摆动", "execution_mode": "SIM_RUN"})
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["reflex_action"] == "tcp_pivot_orbit_proposed"
        assert b2["proposed_graph"]["nodes"][0]["params"]["pattern"] == "figure8"

        r2b = client.post("/api/agent/chat", json={"message": "执行TCP定点左右开弓扭转", "execution_mode": "SIM_RUN"})
        assert r2b.status_code == 200
        assert r2b.json()["proposed_graph"]["nodes"][0]["params"]["pattern"] == "sway_twist"

        r2c = client.post("/api/agent/chat", json={"message": "执行TCP定点四叶星形", "execution_mode": "SIM_RUN"})
        assert r2c.status_code == 200
        assert r2c.json()["proposed_graph"]["nodes"][0]["params"]["pattern"] == "clover_star"

        r3 = client.post("/api/agent/chat", json={"message": "打开TCP定点控制", "execution_mode": "SIM_RUN"})
        assert r3.status_code == 200
        b3 = r3.json()
        assert b3["reflex_action"] == "tcp_pivot_twin_proposed"
        assert b3["proposed_graph"]["nodes"][0]["plugin"] == "teleop.digital_twin_v15"
        assert b3["proposed_graph"]["nodes"][0]["params"]["mode"] == "TCP_PIVOT"

        # Agent pause/stop routing during active pivot session
        ctx.twin_v15.start_tcp_pivot_session(pattern="multi_pose_medley", arm_immediately=True)
        r_p = client.post("/api/agent/chat", json={"message": "暂停TCP定点", "execution_mode": "SIM_RUN"})
        assert r_p.status_code == 200
        assert r_p.json()["reflex_action"] == "tcp_pivot_pause"
        assert ctx.twin_v15.status_dict()["pivot_state"] == "PAUSED"

        r_r = client.post("/api/agent/chat", json={"message": "继续TCP定点", "execution_mode": "SIM_RUN"})
        assert r_r.status_code == 200
        assert r_r.json()["reflex_action"] == "tcp_pivot_resume"
        assert ctx.twin_v15.status_dict()["pivot_state"] == "RUNNING"

        r_s = client.post("/api/agent/chat", json={"message": "停止TCP定点", "execution_mode": "SIM_RUN"})
        assert r_s.status_code == 200
        assert r_s.json()["reflex_action"] == "tcp_pivot_stop"
        assert ctx.twin_v15.status_dict()["pivot_state"] in ("STOPPING", "IDLE")
    finally:
        ctx.stop()


def test_rt_daemon_teleop_stream_dynamic_ff(tmp_path: Path) -> None:
    prof = load_profile(_profile_path())
    rcfg = prof.primary_robot()
    rcfg.mit_v15.traj_dyn_ff_enable = True
    rcfg.mit_v15.traj_dyn_ff_scale = 0.85
    rcfg.mit_v15.traj_fric_ff_scale = 0.35
    rcfg.mit_v15.dynamics_coulomb_nm = [0.2, 0.2, 0.2, 0.1, 0.1, 0.1]
    rcfg.mit_v15.dynamics_viscous_nms_rad = [0.05, 0.05, 0.05, 0.02, 0.02, 0.02]

    def _run_one(enable_dyn_ff: bool, suffix: str) -> list[float]:
        rcfg.mit_v15.traj_dyn_ff_enable = enable_dyn_ff
        backend = MockArmBackend(q_init=list(rcfg.home_joints_rad), dt_s=0.005)
        daemon = ReBotRTDaemon(
            prof,
            backend_instance=backend,
            socket_path=tmp_path / f"rt_tp_ff_{suffix}.sock",
            shm_prefix=f"rt_tp_ff_{suffix}_{uuid.uuid4().hex[:5]}",
            enable_keyboard_evdev=False,
        )
        daemon.start()
        try:
            daemon.enable_motors()
            lease = daemon.acquire_lease("tcp_pivot_ff_test", ControlMode.TELEOP_STREAM)
            assert daemon.shm_cmd is not None
            q_target = list(rcfg.home_joints_rad)
            q_target[3] += 0.08
            q_target[5] += 0.10
            for hb in range(1, 25):
                daemon.shm_cmd.write(
                    RTCommandPacket(
                        robot_id=daemon.robot_id,
                        lease_id=lease.lease_id,
                        mode=ControlMode.TELEOP_STREAM,
                        q_des_rad=q_target,
                        max_speed_rad_s=0.45,
                        armed=True,
                        heartbeat_seq=hb,
                    )
                )
                daemon._control_step(0.005)
                time.sleep(0.005)
            assert daemon._last_state is not None
            moving = float(np.max(np.abs(daemon._dq_prev_send)))
            assert moving > 1e-3, "TELEOP_STREAM should be actively streaming velocity"
            return list(daemon._last_state.tau_ff_nm)
        finally:
            daemon.stop()

    ff_on = _run_one(True, "on")
    ff_off = _run_one(False, "off")
    # Dynamic + friction feedforward changes tau_ff cleanly on moving joints
    assert not np.allclose(ff_on, ff_off, atol=1e-3)


def test_l0_200hz_tcp_pivot_coupled_speed_precision_and_csv_trace(tmp_path: Path) -> None:
    """Verify L0 200Hz controller stays <0.5mm cmd drift and <2mm actual drift even under heavy speed capping."""
    from rebot_contracts import init_hub_logging, shutdown_hub_logging

    prof = load_profile(_profile_path())
    rcfg = prof.primary_robot()
    dyn = PinocchioDynamicsModel(
        resolve_asset_path(rcfg.assets.urdf),
        tcp_frame=rcfg.assets.tcp_frame,
        joint_offset_rad=rcfg.joint_offset_rad,
    )
    q0 = np.array(rcfg.home_joints_rad, dtype=np.float64)

    # 1. 3-axis virtual TCP Jacobian matches finite differences at (28.6mm, +5mm, -4mm)
    off3 = (0.0286, 0.005, -0.004)
    _, _, Jv = virtual_tcp_fk_and_jacobian_3d(dyn.fk_and_jacobian, q0, off3)
    eps = 1e-6
    J_fd = np.zeros((3, 6), dtype=np.float64)
    for j in range(6):
        dq = np.zeros(6, dtype=np.float64)
        dq[j] = eps
        p_p, _, _ = virtual_tcp_fk_and_jacobian_3d(dyn.fk_and_jacobian, q0 + dq, off3)
        p_m, _, _ = virtual_tcp_fk_and_jacobian_3d(dyn.fk_and_jacobian, q0 - dq, off3)
        J_fd[:, j] = (p_p - p_m) / (2.0 * eps)
    assert np.allclose(Jv[:3, :], J_fd, atol=1e-5)

    # 2. 20s 200Hz simulation under multi_pose_medley capped at 25 deg/s (previously drifted 138.75 mm!)
    log_root = tmp_path / "hub_log"
    session_dir = init_hub_logging(log_root=log_root, component="test_pivot", backend="mock", profile="b601_rs")
    try:
        ctrl = TcpPivotController(
            dyn,
            closed_deg=rcfg.end_effector.closed_deg,
            open_deg=rcfg.end_effector.open_deg,
        )
        ctrl.configure(
            {
                "max_speed_deg_s": 25.0,
                "pattern": "multi_pose_medley",
                "pitch_amp_deg": 24.0,
                "yaw_amp_deg": 24.0,
                "roll_amp_deg": 50.0,
                "record_csv_trace": True,
            }
        )
        ctrl.set_anchor(q0, fb_gripper_deg=rcfg.end_effector.closed_deg, start_motion=True, reset_trace=True, now_mono=1.0)
        kp_base = np.array([m.kp for m in rcfg.motors[:6]], dtype=np.float64)
        kd_base = np.array([m.kd for m in rcfg.motors[:6]], dtype=np.float64)

        q_act = q0.copy()
        dq_act = np.zeros(6, dtype=np.float64)
        tau_act = np.zeros(6, dtype=np.float64)
        max_cmd_mm = 0.0
        max_act_mm = 0.0
        min_vel_scale = 1.0
        for k in range(200 * 20):
            res = ctrl.compute_step(
                q_act,
                dq_act,
                tau_act,
                rcfg.end_effector.closed_deg,
                kp_base=kp_base,
                kd_base=kd_base,
                ws_min_m=np.array(rcfg.safety_shield.workspace_min_m),
                ws_max_m=np.array(rcfg.safety_shield.workspace_max_m),
                ws_max_radius_m=rcfg.safety_shield.workspace_max_radius_m,
                table_z_m=rcfg.safety_shield.table_z_m,
                table_clearance_m=rcfg.safety_shield.table_clearance_m,
                dt_s=0.005,
                now_mono=1.0 + k * 0.005,
            )
            assert abs(res.gripper_cmd_deg - rcfg.end_effector.closed_deg) <= 2.0
            dq_act = (res.q_send - q_act) * 0.35 / 0.005
            q_act = q_act + 0.35 * (res.q_send - q_act)
            max_cmd_mm = max(max_cmd_mm, res.telemetry.cmd_pos_err_norm_m * 1000.0)
            max_act_mm = max(max_act_mm, res.telemetry.actual_pos_err_norm_m * 1000.0)
            min_vel_scale = min(min_vel_scale, res.telemetry.vel_scale)

        assert min_vel_scale < 0.85, "Uniform scalar velocity scaling should engage under 25 deg/s cap"
        assert max_cmd_mm < 0.5, f"Command TCP drift too high: {max_cmd_mm:.3f} mm"
        assert max_act_mm < 2.0, f"Simulated actual TCP drift too high: {max_act_mm:.3f} mm"

        # 3. Closed-loop pos_fb_gain compensates static joint droop within <= 3 deg
        anchor_before = res.telemetry.anchor_pos_m
        ctrl.configure({"tcp_offset_xyz_m": [0.05, 0.005, 0.0]})
        res_off = ctrl.compute_step(
            q_act, dq_act, tau_act, rcfg.end_effector.closed_deg, kp_base=kp_base, kd_base=kd_base, dt_s=0.005
        )
        assert res_off.telemetry.anchor_pos_m != anchor_before
        assert res_off.telemetry.cmd_pos_err_norm_m * 1000.0 < 0.5

        q_drooped = ctrl._q_cmd_kin.copy()
        q_drooped[1] -= 0.015  # ~0.86 deg droop
        for _ in range(40):
            res_fb = ctrl.compute_step(
                q_drooped, np.zeros(6), np.zeros(6), rcfg.end_effector.closed_deg, kp_base=kp_base, kd_base=kd_base, dt_s=0.005
            )
        assert float(np.max(np.abs(res_fb.q_send - ctrl._q_cmd_kin))) > 1e-3
        assert float(np.max(np.abs(res_fb.q_send - ctrl._q_cmd_kin))) <= math.radians(3.0) + 1e-6

        trace_path = Path(res_fb.telemetry.trace_file)
        ctrl.reset()
        assert trace_path.is_file()
        lines = trace_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) > 900  # 20s @ 50Hz ~ 1000 rows
        assert "act_err_mm" in lines[0] and "cmd_err_mm" in lines[0]
    finally:
        shutdown_hub_logging()


def test_l0_tcp_pivot_gateway_api_pause_recenter_and_agent(tmp_path: Path) -> None:
    tag = uuid.uuid4().hex[:6]
    ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"t_l0_tp_{tag}",
        socket_path=tmp_path / f"rt_l0_tp_{tag}.sock",
    )
    ctx.start()
    try:
        client = TestClient(create_gateway_app(ctx))
        # Start L0 200Hz TCP_PIVOT via REST API
        r_start = client.post(
            "/api/control/tcp_pivot/start",
            json={"preset": "standard", "move_to_home": True},
        )
        assert r_start.status_code == 200
        st0 = r_start.json()
        assert st0["active"] is True
        assert st0["active_mode"] == int(ControlMode.TCP_PIVOT)
        assert st0["config"]["offset_preset"] == "soft_fingertip"
        assert abs(st0["config"]["tcp_offset_xyz_m"][0] - 0.0286) < 1e-4
        assert st0["telemetry"]["state"] == "RUNNING"
        assert st0["telemetry"]["gripper_deg"] <= 1.0

        time.sleep(0.25)
        st_snap = client.get("/api/state").json()["tcp_pivot"]
        assert st_snap["active"] is True
        assert st_snap["telemetry"]["cmd_pos_err_norm_mm"] < 1.5

        # Live parameter tuning & physical offset update
        r_upd = client.post(
            "/api/control/tcp_pivot/update",
            json={"offset_preset": "grasp_center", "kp_scale": 1.25, "pos_fb_gain": 0.45},
        )
        assert r_upd.status_code == 200
        assert r_upd.json()["config"]["tcp_offset_xyz_m"] == [0.0, 0.0, 0.0]

        r_rec = client.post("/api/control/tcp_pivot/recenter")
        assert r_rec.status_code == 200
        assert r_rec.json()["active"] is True

        # Agent pause / resume / stop routes L0 TCP_PIVOT cleanly
        r_p = client.post("/api/agent/chat", json={"message": "暂停TCP定点", "execution_mode": "SIM_RUN"})
        assert r_p.status_code == 200 and r_p.json()["reflex_action"] == "tcp_pivot_pause"
        assert client.get("/api/control/tcp_pivot").json()["telemetry"]["state"] == "PAUSED"

        r_r = client.post("/api/agent/chat", json={"message": "继续TCP定点", "execution_mode": "SIM_RUN"})
        assert r_r.status_code == 200 and r_r.json()["reflex_action"] == "tcp_pivot_resume"
        assert client.get("/api/control/tcp_pivot").json()["telemetry"]["state"] == "RUNNING"

        r_stop = client.post("/api/control/tcp_pivot/stop", json={"return_to_anchor": True})
        assert r_stop.status_code == 200
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and client.get("/api/control/tcp_pivot").json()["active"]:
            time.sleep(0.08)
        assert client.get("/api/control/tcp_pivot").json()["active"] is False
    finally:
        ctx.stop()
