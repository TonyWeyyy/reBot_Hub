"""Phase 1 tests for perception, grasp (SideCup/OBB/IK/L1-L6 ForcePolicy), force_control, and teleop plugins."""

from __future__ import annotations

import time
import uuid
from pathlib import Path

from rebot_contracts import ExecutionMode, ForceTier, get_hub_root, load_profile
from rebot_core import (
    BeliefStore,
    HubRuntimeBridge,
    PluginExecutionContext,
    PluginRegistry,
    VramSlotManager,
)
from rebot_grasp_plugins import ForcePolicyMapper, GraspMemoryEntry, GraspMemoryStore


def _profile_path() -> Path:
    return get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"


def test_force_policy_mapper_fragility_ceiling_and_anti_ratchet_memory(tmp_path: Path) -> None:
    mapper = ForcePolicyMapper()
    # Fragility=5 (strawberry/tofu) must clamp L6_firm down to L1_ultra_fragile
    plan_frag = mapper.synthesize(requested_tier="L6_firm", fragility_score=5)
    assert plan_frag.tier == ForceTier.L1_ULTRA_FRAGILE
    assert plan_frag.target_force_adc <= 200.0
    assert plan_frag.enable_micro_test_lift

    # Anti-ratchet: memory slipped at L6_firm for fragility=4 cup may promote at most +1 tier (L2 -> L3)
    store = GraspMemoryStore(path=tmp_path / "grasp_mem.json")
    store.record(
        GraspMemoryEntry(
            target_name="blue paper cup",
            final_tier="L6_firm",
            final_force_adc=7500.0,
            slipped=True,
            success=True,
        )
    )
    match = store.find_best_match("blue paper cup")
    assert match is not None

    plan_mem = mapper.synthesize(requested_tier="L2_fragile", fragility_score=4, memory_match=match)
    assert plan_mem.tier == ForceTier.L3_SOFT
    assert plan_mem.memory_applied

    # Explicit user override bypasses past high-force memory
    plan_override = mapper.synthesize(
        requested_tier="L1_ultra_fragile",
        fragility_score=4,
        explicit_user_override=True,
        memory_match=match,
    )
    assert plan_override.tier == ForceTier.L1_ULTRA_FRAGILE
    assert not plan_override.memory_applied


def test_perception_grasp_sidecup_force_and_teleop_plugins_end_to_end(tmp_path: Path) -> None:
    prof = load_profile(_profile_path())
    prof.primary_robot().calibration_status.handeye_stale = False
    tag = uuid.uuid4().hex[:6]
    belief = BeliefStore()
    vram = VramSlotManager(probe_gpu=False)
    bridge = HubRuntimeBridge(
        prof,
        belief,
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        shm_prefix=f"t_plg_{tag}",
        socket_path=tmp_path / f"rt_{tag}.sock",
    )
    reg = PluginRegistry()
    reg.discover_builtin_plugins()
    bridge.start()
    try:
        time.sleep(0.15)
        ctx = PluginExecutionContext(
            bridge=bridge, belief=belief, profile=prof, vram=vram, execution_mode=ExecutionMode.SIM_RUN
        )

        # 1. Perception detection + ObstacleField to L0 SHM + 6D track
        r_det = reg.execute_plugin("perception.detect_scene", ctx, {"query": "blue_cup"})
        assert r_det.ok and len(belief.detected_objects) >= 1
        r_obs = reg.execute_plugin("perception.update_obstacles", ctx, {"exclude_label": "blue_cup"})
        assert r_obs.ok and bridge.rt_daemon is not None and bridge.rt_daemon.shm_world is not None
        shm_obs = bridge.rt_daemon.shm_world.read_obstacles()
        assert shm_obs is not None
        r_trk = reg.execute_plugin("perception.track_6d_eskf", ctx, {})
        assert r_trk.ok and len(belief.tracks_6d) == len(belief.detected_objects)

        # 2. Grasp planner selects SideCup for upright blue_cup
        r_plan = reg.execute_plugin("grasp.plan_candidates", ctx, {"target": "blue_cup"})
        assert r_plan.ok and belief.selected_grasp is not None
        assert belief.selected_grasp.planner_layer in ("sidecup", "obb")
        assert len(belief.shadow_trajectory) > 5

        # 3. Pick & Place execution
        r_pick = reg.execute_plugin("grasp.execute_pick", ctx, {"target": "blue_cup"})
        assert r_pick.ok and belief.held_object == "blue_cup"
        r_place = reg.execute_plugin("grasp.execute_place", ctx, {"destination": "green_tray"})
        assert r_place.ok and belief.held_object is None

        # 4. Force control GMO-OSC wipe + CBF toggle
        r_cbf = reg.execute_plugin("force.cbf_filter_toggle", ctx, {"enabled": True, "margin_m": 0.05})
        assert r_cbf.ok and r_cbf.data["margin_m"] == 0.05
        r_wipe = reg.execute_plugin("force.constant_force_wipe", ctx, {"cycles": 1, "steps_per_cycle": 6})
        assert not r_wipe.ok and not r_wipe.data["contact_detected"]
        r_cplace = reg.execute_plugin("force.compliant_place", ctx, {"steps": 6})
        assert not r_cplace.ok and not r_cplace.data.get("released")

        # 5. Teleop safe jog & safe home
        r_jog = reg.execute_plugin("teleop.delta_jog", ctx, {"delta_q_rad": [0.05, 0.0, 0.0, 0.0, 0.0, 0.0], "steps": 6})
        assert r_jog.ok
        r_home = reg.execute_plugin("teleop.safe_home", ctx, {"disable_on_done": False})
        assert r_home.ok
    finally:
        bridge.stop()
