"""Phase 1 tests for rebot_core: PluginRegistry, 4-mode HybridTaskGraph, BeliefStore, MCAP, and VRAM failover."""

from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path

from rebot_contracts import (
    ExecutionMode,
    HybridTaskGraphSpec,
    TaskNodeSpec,
    get_hub_root,
    load_profile,
)
from rebot_core import (
    BeliefStore,
    HubRuntimeBridge,
    HybridTaskGraphEngine,
    MCAPBlackboxRecorder,
    MCAPBlackboxReplayer,
    PluginExecutionContext,
    PluginRegistry,
    VramSlotManager,
)


def _profile_path() -> Path:
    return get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"


def test_plugin_discovery_and_stale_calibration_gating() -> None:
    prof = load_profile(_profile_path())
    prof.primary_robot().calibration_status.handeye_stale = True
    reg = PluginRegistry()
    loaded = reg.discover_builtin_plugins()
    assert len(loaded) >= 16
    assert "perception.detect_scene" in loaded
    assert "grasp.execute_pick" in loaded
    assert "force.constant_force_wipe" in loaded

    # Profile marks handeye_stale=True -> REAL_AUTO must block grasp.execute_pick with CalibrationWizardCard
    belief = BeliefStore()
    vram = VramSlotManager(probe_gpu=False)
    bridge = HubRuntimeBridge(prof, belief, backend="mock", mock_sensors=True, shm_prefix=f"t_cal_{uuid.uuid4().hex[:6]}")
    ctx_real = PluginExecutionContext(
        bridge=bridge, belief=belief, profile=prof, vram=vram, execution_mode=ExecutionMode.REAL_AUTO
    )
    res = reg.execute_plugin("grasp.execute_pick", ctx_real, {})
    assert not res.ok
    assert "stale_calibration:handeye" in res.error
    assert res.ui_card is not None and res.ui_card.card_type == "CalibrationWizardCard"


def test_hybrid_task_graph_four_modes_and_mcap_blackbox(tmp_path: Path) -> None:
    prof = load_profile(_profile_path())
    prof.primary_robot().calibration_status.handeye_stale = False
    tag = uuid.uuid4().hex[:6]
    belief = BeliefStore()
    vram = VramSlotManager(probe_gpu=False)
    bridge = HubRuntimeBridge(
        prof,
        belief,
        backend="mujoco",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        shm_prefix=f"t_g_{tag}",
        socket_path=tmp_path / f"rt_{tag}.sock",
    )
    reg = PluginRegistry()
    reg.discover_builtin_plugins()

    bridge.start()
    try:
        time.sleep(0.15)
        rec = MCAPBlackboxRecorder(belief, prof, output_dir=tmp_path, sample_hz=20.0)
        engine = HybridTaskGraphEngine(reg, bridge, belief, prof, vram, mcap_recorder=rec)

        wf = engine.load_graph_from_yaml(get_hub_root() / "skills" / "pick_and_place_tactile" / "workflow.yaml")

        # 1. REAL_DRY_RUN: must keep motors disabled (zero real torque) and populate shadow_trajectory
        wf_dry = wf.model_copy(update={"execution_mode": ExecutionMode.REAL_DRY_RUN})
        snap_dry = engine.run_sync(wf_dry)
        assert snap_dry["status"] == "succeeded"
        assert not bridge.get_safety_status().motors_enabled
        assert len(belief.shadow_trajectory) > 5

        # 2. SIM_RUN on MuJoCo with MCAP blackbox recording active
        mcap_path = rec.start(tag="mujoco_pick")
        wf_sim = wf.model_copy(update={"execution_mode": ExecutionMode.SIM_RUN})
        snap_sim = engine.run_sync(wf_sim)
        assert snap_sim["status"] == "succeeded"
        assert all(n["status"] == "succeeded" for n in snap_sim["nodes"].values())
        time.sleep(0.15)
        stop_info = rec.stop()
        assert stop_info["message_count"] > 5

        # Verify MCAP timeline & frame scrubbing round-trip
        replayer = MCAPBlackboxReplayer(recordings_dir=tmp_path)
        tl = replayer.read_timeline(mcap_path.name)
        assert tl["total_messages"] >= 5
        assert len(tl["events"]) >= 2
        frame0 = replayer.get_frame_at(mcap_path.name, tl["duration_s"] * 0.5)
        assert frame0["joint_state"] is not None

        # 3. REAL_STEP pauses before first node and advances on step() / resume()
        wf_step = HybridTaskGraphSpec(
            graph_id="test_step",
            execution_mode=ExecutionMode.REAL_STEP,
            nodes=[
                TaskNodeSpec(id="n1", kind="action", plugin="perception.detect_scene", params={}, next="n2"),
                TaskNodeSpec(id="n2", kind="action", plugin="perception.track_6d_eskf", params={}),
            ],
        )
        engine.start_async(wf_step)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and engine.snapshot()["status"] != "paused":
            time.sleep(0.02)
        assert engine.snapshot()["status"] == "paused"
        assert engine.snapshot()["pending_card"] is not None
        engine.step()
        time.sleep(0.25)
        assert engine.snapshot()["status"] == "paused"  # paused before n2
        engine.resume()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and engine.snapshot()["status"] not in ("succeeded", "failed"):
            time.sleep(0.02)
        assert engine.snapshot()["status"] == "succeeded"
    finally:
        bridge.stop()


def test_vram_slot_manager_auto_evicts_local_vlm_for_heavy_job() -> None:
    mgr = VramSlotManager(total_mb=49140, reserve_mb=4096, probe_gpu=False)
    evictions: list[tuple[str, str]] = []
    restored = threading.Event()
    mgr.register_evict_callback(lambda v, r: evictions.append((v, r)))
    mgr.register_restore_callback(lambda: restored.set())

    ok, _ = mgr.request_slot("local_vlm", 26000, priority=20, evictable=True)
    assert ok
    ok2, evicted = mgr.request_slot("rl_sim_training", 28000, priority=80, evictable=False)
    assert ok2
    assert evicted == ["local_vlm"]
    assert mgr.cloud_failover_active
    assert evictions == [("local_vlm", "rl_sim_training")]

    mgr.release_slot("rl_sim_training")
    assert not mgr.cloud_failover_active
    assert restored.is_set()
