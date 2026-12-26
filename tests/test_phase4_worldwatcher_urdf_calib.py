"""Phase 4 verification: 3Hz WorldWatcher anti-pollution pause, URDF modular hot-swap, and 3-in-1 Guided Calibration."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient
from rebot_contracts import get_hub_root
from rebot_gateway import ReBotGatewayContext, create_gateway_app


PROFILE = get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"


def test_phase4_world_watcher_urdf_hotswap_and_guided_calibrations(tmp_path: Path, monkeypatch) -> None:
    real_ra = Path("/home/tony/wey/rebot_assets/robot_assets")
    iso_ra = tmp_path / "robot_assets"
    iso_ra.mkdir(parents=True, exist_ok=True)
    for child in real_ra.iterdir():
        if child.name == "compiled":
            continue
        dst = iso_ra / child.name
        if not dst.exists():
            dst.symlink_to(child)
    (iso_ra / "compiled").mkdir(exist_ok=True)
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    ctx = ReBotGatewayContext(
        PROFILE,
        backend="mock",
        mock_sensors=True,
        embedded=True,
        recordings_dir=tmp_path / "rec",
        datasets_root=tmp_path / "ds",
        rl_checkpoints_root=tmp_path / "rl_ckpts",
        generated_plugins_dir=tmp_path / "gen_plugins",
        persist_profile_changes=False,
        shm_prefix=f"rebot_p4_{tmp_path.name[-6:]}",
        socket_path=tmp_path / "rt.sock",
    )
    ctx.start()
    try:
        app = create_gateway_app(ctx)
        client = TestClient(app)

        # 1. WorldWatcher starts disabled (strict on-demand mode), then populates scene once activated
        st0 = client.get("/api/state").json()
        assert st0["world_watcher"]["enabled"] is False
        client.post("/api/perception/world_watcher", json={"enabled": True, "scan_now": False})
        deadline = time.monotonic() + 2.5
        st = client.get("/api/state").json()
        while time.monotonic() < deadline and st.get("world_watcher", {}).get("tick_count", 0) < 1:
            time.sleep(0.1)
            st = client.get("/api/state").json()
        ww = st["world_watcher"]
        assert ww["enabled"] is True
        assert ww["tick_count"] >= 1
        assert ww["last_objects_count"] >= 1

        # Anti-pollution pause when arm is holding an object
        ctx.belief.set_held_object("blue_cup")
        ww_paused = ctx.world_watcher.scan_once(force=False)
        assert ww_paused["paused"] is True
        assert "holding_object:blue_cup" in ww_paused["paused_reason"]
        ctx.belief.set_held_object(None)

        # Manual toggle off & back on via REST API
        off_res = client.post("/api/perception/world_watcher", json={"enabled": False}).json()
        assert off_res["world_watcher"]["enabled"] is False
        on_res = client.post("/api/perception/world_watcher", json={"enabled": True, "scan_now": True}).json()
        assert on_res["world_watcher"]["enabled"] is True
        assert on_res["world_watcher"]["paused"] is False

        # 2. Modular URDF Hot-Swapper: swap Gemini 305 -> Gemini 2 V1 + Rigid Gripper -> Parity PASS & flags stale calibs
        ctx.profile.assembly.end_effector = "soft_gripper_tpu"
        ctx.profile.assembly.wrist_mount = "gemini305_case_v3"
        comp_res = client.get("/api/urdf/components").json()
        assert comp_res["ok"] is True
        comp_ids = {c["component_id"] for c in comp_res["components"]}
        assert {"soft_gripper_tpu", "rigid_gripper_official", "gemini305_case_v3", "gemini2_v1_mount"}.issubset(comp_ids)

        asm_res = client.post(
            "/api/urdf/assemble",
            json={
                "end_effector": "rigid_gripper_official",
                "wrist_mount": "gemini2_v1_mount",
                "tactile_pads": "none",
            },
        ).json()
        assert asm_res["ok"] is True
        assert asm_res["parity"]["passed"] is True
        assert "end_effector" in asm_res["changed_fields"]
        assert "wrist_mount" in asm_res["changed_fields"]
        assert asm_res["calibration_status"]["handeye_stale"] is True
        assert asm_res["calibration_status"]["gravity_stale"] is True

        # 3. 3-in-1 Guided Hardware Calibration clears stale flags cleanly
        # 3a. Tactile zeroing
        assert client.post("/api/calib/tactile").status_code == 409
        assert not ctx.bridge.read_tactile().sensor_ok
        assert client.post("/api/urdf/assemble", json={"end_effector": "tactile_gripper_v13"}).status_code == 200
        tac_res = client.post("/api/calib/tactile").json()
        assert tac_res["ok"] is True
        assert tac_res["calibration_status"]["tactile_stale"] is True  # Mock tare cannot validate real V13 hardware
        assert Path(tac_res["snapshot_path"]).is_file()

        # 3b. Gravity & friction SysID
        grav_res = client.post("/api/calib/gravity").json()
        assert grav_res["ok"] is True
        assert grav_res["calibration_status"]["gravity_stale"] is False
        assert grav_res["residual_rmse_nm"] < 0.2

        # 3c. Eye-in-Hand Kabsch SVD synced with Mobile Companion pose captures
        for i in range(4):
            cap = client.post("/api/mobile/companion/calib_sample", json={"label": f"mobile_p{i}"}).json()
            assert cap["ok"] is True
        he_res = client.post("/api/calib/handeye/solve", json={"auto_sample_if_insufficient": False}).json()
        assert he_res["ok"] is True
        assert he_res["calibrated"] is True
        assert he_res["samples_used"] >= 4
        assert he_res["residual_pos_rmse_m"] < 0.01
        assert he_res["calibration_status"]["handeye_stale"] is False

        # Final freshness check
        c_status = client.get("/api/calib/status").json()
        assert c_status["calibration_status"]["tactile_stale"] is True  # Mock tare cannot validate real V13 hardware
        assert c_status["calibration_status"]["gravity_stale"] is False
        assert c_status["calibration_status"]["handeye_stale"] is False
    finally:
        ctx.stop()
