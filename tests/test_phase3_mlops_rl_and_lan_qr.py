"""Phase 3 full-stack verification: Real LAN IP QR fix, MLOps D13, RL & Gauntlet D18, v15 Teleop, Workers."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from rebot_contracts import ExecutionMode, get_hub_root
from rebot_core import PluginExecutionContext, VramSlotManager, WorkerManager
from rebot_gateway import ReBotGatewayContext, create_gateway_app
from rebot_gateway.app import _detect_lan_ip, _is_physical_lan_ipv4
from rebot_mlops import MLOpsManager, TactileExportMode
from rebot_rl import ActionSpaceMode, ReBotRLEnv, SafeActionWrapper


PROFILE = get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"


def test_lan_ip_detection_skips_clash_tun_and_docker() -> None:
    # Clash / Mihomo TUN fake-IP & virtual interfaces MUST be rejected
    assert _is_physical_lan_ipv4("198.18.0.1", "Meta") is False
    assert _is_physical_lan_ipv4("198.18.0.1", "") is False
    assert _is_physical_lan_ipv4("172.17.0.1", "docker0") is False
    assert _is_physical_lan_ipv4("127.0.0.1", "lo") is False
    assert _is_physical_lan_ipv4("100.64.0.12", "tailscale0") is False

    # Real physical private LAN NICs MUST be accepted
    assert _is_physical_lan_ipv4("192.168.5.28", "enp129s0") is True
    assert _is_physical_lan_ipv4("10.0.0.42", "wlan0") is True

    detected = _detect_lan_ip()
    assert not detected.startswith("198.18."), f"Clash fake IP leaked into QR pairing: {detected}"


def test_mlops_version_immune_exports_demogen_and_vram_failover(tmp_path: Path) -> None:
    vram = VramSlotManager(probe_gpu=False)
    # Simulate active local Qwen3-VL-32B occupying 24 GB slot
    ok_vlm, _ = vram.request_slot("local_vlm", 24000, priority=20, evictable=True)
    assert ok_vlm

    mgr = MLOpsManager(vram, datasets_root=tmp_path / "datasets", checkpoints_root=tmp_path / "bc_ckpts")
    ep = mgr.store.synthesize_demo_episode(task="pick_blue_cup", num_frames=30)
    assert ep.has_tactile is True

    # Export to LeRobot v2.1 (summary_vector)
    rep_v21 = mgr.export_lerobot(version="v2.1", tactile_mode=TactileExportMode.SUMMARY_VECTOR)
    assert rep_v21.target_version == "v2.1"
    assert rep_v21.worker_env == ".envs/workers/lerobot_v2"
    assert (Path(rep_v21.dataset_dir) / "meta" / "info.json").is_file()

    # Export to LeRobot v3.0 (full_matrix + DemoGen 3x augmentation -> 1 + 2 = 3 episodes)
    rep_v30 = mgr.export_lerobot(
        version="v3.0",
        tactile_mode=TactileExportMode.FULL_MATRIX,
        episode_ids=[ep.episode_id],
        demogen_factor=3,
    )
    assert rep_v30.target_version == "v3.0"
    assert rep_v30.episode_count == 3
    assert rep_v30.total_frames == 90
    info_v30 = json.loads((Path(rep_v30.dataset_dir) / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info_v30["codebase_version"] == "v3.0"
    assert "observation.tactile" in info_v30["features"]

    # Export to LeRobot vNext (omit tactile)
    rep_vnext = mgr.export_lerobot(version="vNext", tactile_mode=TactileExportMode.OMIT, episode_ids=[ep.episode_id])
    assert rep_vnext.target_version == "vNext"
    assert rep_vnext.worker_env == ".envs/workers/lerobot_vnext"

    # Start BC training requesting 26 GB -> MUST evict local_vlm, trigger cloud failover, then restore cleanly
    job = mgr.start_bc_training(
        policy_arch="act",
        lerobot_version="v3.0",
        dataset_dir=rep_v30.dataset_dir,
        total_epochs=6,
        vram_mb=26000,
        synchronous=True,
    )
    assert job.status == "succeeded"
    assert job.cloud_failover_triggered is True
    assert len(job.loss_history) == 6
    assert job.loss_history[-1] < job.loss_history[0]
    assert vram.cloud_failover_active is False  # released after training finished


def test_rl_env_safe_action_wrapper_clamps_limits() -> None:
    wrapper = SafeActionWrapper(mode=ActionSpaceMode.DELTA_Q, max_delta_q_rad=0.06, max_workspace_radius_m=0.42)
    # Out-of-bounds workspace trigger
    _, violated_ws, reason_ws = wrapper.sanitize_action(
        np.zeros(7),
        np.zeros(6),
        np.array([0.48, 0.0, 0.2]),
        0.0,
    )
    assert violated_ws is True and reason_ws == "workspace_boundary_guard"

    # Tactile overforce backoff trigger
    safe_cmd, violated_f, reason_f = wrapper.sanitize_action(
        np.zeros(7),
        np.zeros(6),
        np.array([0.25, 0.0, 0.2]),
        3500.0,
    )
    assert violated_f is True and reason_f == "tactile_overforce_guard"
    assert safe_cmd[1] < 0.0  # lifts J2 away from contact

    env = ReBotRLEnv(action_mode=ActionSpaceMode.RESIDUAL_OSC)
    obs, _ = env.reset(seed=7)
    assert obs.shape == (31,)
    obs2, rew, _, _, info = env.step(np.zeros(7))
    assert obs2.shape == (31,)
    assert isinstance(rew, float)
    assert "tcp_xyz" in info


def test_gateway_phase3_end_to_end_rl_gauntlet_policy_plugin_teleop_and_workers(tmp_path: Path) -> None:
    ctx = ReBotGatewayContext(
        PROFILE,
        backend="mock",
        mock_sensors=True,
        embedded=True,
        recordings_dir=tmp_path / "rec",
        datasets_root=tmp_path / "ds",
        rl_checkpoints_root=tmp_path / "rl_ckpts",
        generated_plugins_dir=tmp_path / "gen_plugins",
        shm_prefix=f"rebot_p3_{tmp_path.name[-6:]}",
        socket_path=tmp_path / "rt.sock",
    )
    ctx.start()
    try:
        app = create_gateway_app(ctx)
        client = TestClient(app)

        # 1. Pairing QR must skip 198.18.0.1 and honor ?ip= override
        qr = client.get("/api/pairing/qr").json()
        assert not qr["lan_ip"].startswith("198.18.")
        assert "qr_svg" in qr and "<svg" in qr["qr_svg"]
        qr_override = client.get("/api/pairing/qr?ip=192.168.5.99").json()
        assert qr_override["lan_ip"] == "192.168.5.99"
        assert "192.168.5.99:8080/mobile/" in qr_override["mobile_url"]

        # 2. Isolated workers discovery (all 7 manifests ready)
        workers = client.get("/api/workers/list").json()
        assert workers["total"] == 7
        assert workers["manifest_ready_count"] == 7

        # 3. MLOps demo + export + BC train via HTTP API
        demo_res = client.post("/api/mlops/canonical/demo", json={"task_name": "pick_blue_cup", "num_steps": 24}).json()
        assert demo_res["ok"] is True
        exp_res = client.post(
            "/api/mlops/export",
            json={"version": "v3.0", "tactile_mode": "summary_vector", "demogen_factor": 2},
        ).json()
        assert exp_res["ok"] is True
        assert exp_res["report"]["episode_count"] == 2

        # 4. RL train -> reject uncertified registration -> run T0-T3 Gauntlet -> 1-click PolicyPlugin registration & execution
        rl_res = client.post(
            "/api/rl/train/start",
            json={
                "task_name": "pick_blue_cup_residual",
                "engine": "sim2real_ppo_sac",
                "action_mode": "residual_osc",
                "total_iterations": 8,
                "synchronous": True,
            },
        ).json()
        assert rl_res["ok"] is True
        ckpt_id = rl_res["job"]["checkpoint_id"]
        assert rl_res["job"]["status"] == "succeeded"

        # Register BEFORE Gauntlet must be blocked with 409
        blocked = client.post(f"/api/rl/checkpoints/{ckpt_id}/register_plugin", json={"allow_uncertified": False})
        assert blocked.status_code == 409

        # Run T0-T3 Gauntlet Gate
        g_res = client.post("/api/rl/gauntlet/run", json={"checkpoint_id": ckpt_id, "episodes_per_tier": 6}).json()
        assert g_res["ok"] is True
        assert g_res["report"]["certified"] is True
        assert len(g_res["report"]["tiers"]) == 4

        # 1-Click register certified checkpoint as live Agent PolicyPlugin
        reg_res = client.post(f"/api/rl/checkpoints/{ckpt_id}/register_plugin", json={"allow_uncertified": False}).json()
        assert reg_res["ok"] is True
        plugin_id = reg_res["plugin_id"]
        assert plugin_id.startswith("policy.rl_")
        assert Path(reg_res["manifest_yaml"]).is_file()

        # Verify plugin appears in /api/plugins and executes cleanly in SIM_RUN!
        plugins = client.get("/api/plugins").json()["plugins"]
        assert any(p["id"] == plugin_id for p in plugins)

        pctx = PluginExecutionContext(
            bridge=ctx.bridge,
            belief=ctx.belief,
            profile=ctx.profile,
            vram=ctx.vram,
            execution_mode=ExecutionMode.SIM_RUN,
        )
        exec_res = ctx.registry.execute_plugin(plugin_id, pctx, {"target_xyz": [0.27, 0.05, 0.14], "steps": 10})
        assert exec_res.ok is True
        assert len(exec_res.shadow_trajectory) == 10

        # 5. HIL-SERL ingests Mobile Companion annotations cleanly
        client.post("/api/mobile/companion/annotate", json={"outcome": "success", "note": "good grasp"})
        hil_res = client.post(
            "/api/rl/train/start",
            json={
                "task_name": "pick_blue_cup_hil",
                "engine": "hil_serl_online",
                "action_mode": "residual_over_bc",
                "total_iterations": 5,
                "synchronous": True,
            },
        ).json()
        assert hil_res["job"]["status"] == "succeeded"
        assert hil_res["job"]["hil_markers_used"] >= 1

        # 6. Multi-device teleop v15 5-line safety armor: > 8 deg alignment rejected, <= 8 deg armed, E-Stop disarms
        st_q = list(ctx.bridge.read_joint_state().q_act_rad)
        bad_leader = [st_q[0] + math.radians(15.0)] + st_q[1:]
        arm_fail = client.post(
            "/api/teleop/arm",
            json={"device_id": "arm102_leader", "arm": True, "leader_q_rad": bad_leader},
        ).json()
        assert arm_fail["ok"] is False
        assert arm_fail["error"] == "pre_arm_alignment_exceeded"

        good_leader = [st_q[0] + math.radians(2.0)] + st_q[1:]
        arm_ok = client.post(
            "/api/teleop/arm",
            json={"device_id": "arm102_leader", "arm": True, "leader_q_rad": good_leader},
        ).json()
        assert arm_ok["ok"] is True
        assert arm_ok["armed"] is True

        # Trigger E-Stop -> must immediately disarm and lock teleop devices
        client.post("/api/robot/estop")
        devs = client.get("/api/teleop/devices").json()["devices"]
        assert all(not d["armed"] for d in devs)
        arm_locked = client.post("/api/teleop/arm", json={"device_id": "xbox_gamepad", "arm": True}).json()
        assert arm_locked["ok"] is False
        assert arm_locked["error"] == "estop_disarm_locked"

        # Clear E-Stop -> unlocks cleanly
        client.post("/api/robot/clear_estop")
        arm_unlocked = client.post("/api/teleop/arm", json={"device_id": "xbox_gamepad", "arm": True}).json()
        assert arm_unlocked["ok"] is True

        # 7. Mobile Home-Screen Standalone PWA assets (manifest, icons, service worker)
        man_resp = client.get("/mobile/manifest.webmanifest")
        assert man_resp.status_code == 200
        man = man_resp.json()
        assert man["display"] == "standalone"
        assert man["short_name"] == "ReBot"
        assert client.get("/mobile/icons/icon-192.png").status_code == 200
        assert client.get("/mobile/icons/icon-512.png").status_code == 200
        assert client.get("/mobile/icons/apple-touch-icon.png").status_code == 200
        assert client.get("/mobile/sw.js").status_code == 200

        # 8. Native Android APK download endpoint & QR target=apk toggle
        qr_apk = client.get("/api/pairing/qr?target=apk").json()
        assert qr_apk["apk_available"] is True
        assert qr_apk["qr_target"] == "apk"
        assert qr_apk["apk_url"].endswith("/downloads/ReBot-Mobile.apk")
        apk_resp = client.get("/downloads/ReBot-Mobile.apk")
        assert apk_resp.status_code == 200
        assert "android.package-archive" in apk_resp.headers.get("content-type", "")
        assert apk_resp.content[:2] == b"PK"  # valid signed APK zip archive
    finally:
        ctx.stop()
