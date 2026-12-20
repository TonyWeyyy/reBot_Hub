"""Phase 2 tests: D11 dual-source voice (<50ms safety reflex, USB serial frame, mobile WS) & Mobile Companion (>300ms watchdog, QR SVG, companion endpoints)."""

from __future__ import annotations

import base64
import time
import uuid
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from rebot_contracts import get_hub_root
from rebot_gateway import ReBotGatewayContext, create_gateway_app
from rebot_voice import (
    SafetyKeywordInterceptor,
    VoiceSafetyAction,
    YahboomFrameParser,
    encode_yahboom_broadcast_frame,
    encode_yahboom_command_frame,
    parse_serial_voice_payload,
)


def _profile_path() -> Path:
    return get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"


def test_voice_safety_keyword_and_serial_frame_sub50ms() -> None:
    ic = SafetyKeywordInterceptor()
    for phrase, expected in [
        ("停", VoiceSafetyAction.ESTOP),
        ("立刻急停！", VoiceSafetyAction.ESTOP),
        ("Emergency Stop now", VoiceSafetyAction.ESTOP),
        ("安全归位", VoiceSafetyAction.SAFE_HOME),
        ("暂停一下", VoiceSafetyAction.PAUSE),
        ("继续执行", VoiceSafetyAction.RESUME),
    ]:
        hit = ic.match(phrase)
        assert hit is not None and hit.action == expected
        assert hit.latency_ms < 50.0

    # Normal manipulation utterance must NOT trigger safety intercept
    assert ic.match("抓取蓝色杯子放到托盘，轻一点") is None

    # Binary hardware serial voice module frame: 0xAA 0x55 0x01 <checksum>
    chk = 0xAA ^ 0x55 ^ 0x01
    utt = parse_serial_voice_payload(bytes([0xAA, 0x55, 0x01, chk]))
    assert utt is not None and utt.hardware_cmd_id == 0x01
    hw_hit = ic.match(utt.text, utt.hardware_cmd_id)
    assert hw_hit is not None and hw_hit.action == VoiceSafetyAction.ESTOP and hw_hit.latency_ms < 50.0

    # ASCII hardware serial voice line
    utt2 = parse_serial_voice_payload(b"CMD:HOME\r\n")
    assert utt2 is not None and utt2.hardware_cmd_id == 0x02


def test_phase2_gateway_voice_qr_and_mobile_300ms_watchdog(tmp_path: Path, monkeypatch) -> None:
    tag = uuid.uuid4().hex[:6]
    monkeypatch.setattr("rebot_core.vision_grasp_config.default_vision_grasp_config_path", lambda: tmp_path / "vision.json")
    gw_ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        port=8080,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"t_p2_{tag}",
        socket_path=tmp_path / f"rt_p2_{tag}.sock",
    )
    gw_ctx.voice.tts.enabled = False
    # Exercise the deterministic habit/approval route even if Ollama is running.
    gw_ctx.llm_router.active_backend = "mock"
    gw_ctx.start()
    try:
        time.sleep(0.15)
        app = create_gateway_app(gw_ctx)
        client = TestClient(app)

        # 1. Real scannable QR SVG & pairing verification
        r_qr = client.get("/api/pairing/qr")
        assert r_qr.status_code == 200
        qr_body = r_qr.json()
        assert "<svg" in qr_body["qr_svg"] and "/mobile/?" in qr_body["mobile_url"]
        token = qr_body["token"]

        assert client.post("/api/pairing/verify", json={"token": "wrong", "client_id": "m1"}).status_code == 403
        r_ok = client.post("/api/pairing/verify", json={"token": token, "client_id": "m1", "device_name": "Pixel"})
        assert r_ok.status_code == 200 and r_ok.json()["ok"] is True

        # 2. Voice <50ms safety reflex via REST & binary USB serial frame & WebSocket
        r_vstop = client.post(
            "/api/voice/utterance",
            json={"text": "立刻急停", "source": "mobile_mic", "execution_mode": "SIM_RUN"},
        )
        assert r_vstop.status_code == 200
        vb = r_vstop.json()
        assert vb["intercepted_safety"] is True and vb["safety_action"] == "estop" and vb["bypassed_llm"] is True
        assert vb["latency_ms"] < 50.0
        assert gw_ctx.bridge.get_safety_status().estop_latched is True
        assert client.post("/api/robot/clear_estop").status_code == 200

        # Binary USB serial voice frame -> E-Stop
        r_ser = client.post("/api/voice/serial_frame", json={"hex_frame": f"aa 55 01 {0xAA ^ 0x55 ^ 0x01:02x}"})
        assert r_ser.status_code == 200 and r_ser.json()["safety_action"] == "estop"
        assert gw_ctx.bridge.get_safety_status().estop_latched is True
        assert client.post("/api/robot/clear_estop").status_code == 200

        # Normal voice utterance routes to Habit skill & mirrors ApprovalCard to mobile companion!
        r_vh = client.post(
            "/api/voice/utterance",
            json={"text": "抓取蓝色杯子放到托盘，轻一点", "source": "mobile_mic", "execution_mode": "SIM_RUN"},
        )
        assert r_vh.status_code == 200
        vh_body = r_vh.json()
        assert vh_body["intercepted_safety"] is False
        assert vh_body["agent_turn"]["matched_skill"] == "pick_and_place_tactile"
        r_mstat = client.get("/api/mobile/status")
        assert r_mstat.json()["companion"]["mirrored_card"] is not None

        # PCM16 base64 audio upload through /api/voice/utterance
        pcm = (np.sin(np.linspace(0, 40, 1600)) * 8000).astype(np.int16).tobytes()
        r_pcm = client.post(
            "/api/voice/utterance",
            json={"audio_b64": base64.b64encode(pcm).decode("ascii"), "sample_rate_hz": 16000, "source": "mobile_mic"},
        )
        assert r_pcm.status_code == 200 and r_pcm.json()["ok"] is True

        # Full-duplex /ws/voice test
        with client.websocket_connect("/ws/voice") as ws:
            ws.send_json({"text": "暂停", "source": "mobile_mic"})
            reply = ws.receive_json()
            assert reply["intercepted_safety"] is True and reply["safety_action"] == "pause"

        # 3. Mobile companion calibration sample + MCAP episode RL annotation
        assert client.post("/api/mcap/record/start?tag=p2mob").status_code == 200
        r_cal = client.post("/api/mobile/companion/calib_sample", json={"label": "pose_1"})
        assert r_cal.status_code == 200 and r_cal.json()["companion"]["calib_sample_count"] == 1
        r_ann = client.post(
            "/api/mobile/companion/annotate",
            json={"outcome": "success", "note": "clean grasp", "tags": ["hil_serl"]},
        )
        assert r_ann.status_code == 200 and r_ann.json()["companion"]["annotation_count"] == 1
        assert client.post("/api/mcap/record/stop").status_code == 200

        # 4. 6D teleop requires armed mobile session -> 409 when unarmed, 200 when armed
        assert client.post("/api/mobile/teleop_6d", json={"client_id": "m1", "delta_xyz_m": [0.01, 0, 0]}).status_code == 409
        assert client.post("/api/mobile/heartbeat", json={"client_id": "m1", "armed": True}).status_code == 200
        r_t6d = client.post("/api/mobile/teleop_6d", json={"client_id": "m1", "delta_xyz_m": [0.05, 0, 0]})
        assert r_t6d.status_code == 200 and r_t6d.json()["clamped_delta_xyz_m"][0] == 0.025

        # 5. Screen lock while armed -> instant L0 E-Stop!
        r_lock = client.post(
            "/api/mobile/heartbeat",
            json={"client_id": "m1", "armed": False, "screen_locked": True},
        )
        assert r_lock.status_code == 200 and r_lock.json()["watchdog"]["tripped"] is True
        assert gw_ctx.bridge.get_safety_status().estop_latched is True
        assert client.post("/api/robot/clear_estop").status_code == 200

        # 6. Disconnect >300ms while armed -> background watchdog trips L0 E-Stop!
        assert client.post("/api/mobile/heartbeat", json={"client_id": "m1", "armed": True}).status_code == 200
        assert gw_ctx.bridge.get_safety_status().estop_latched is False
        time.sleep(0.42)
        assert gw_ctx.bridge.get_safety_status().estop_latched is True
        assert "mobile_disconnect_300ms" in gw_ctx.mobile_watchdog.status_dict()["last_trip_reason"]
        assert client.post("/api/robot/clear_estop").status_code == 200

        # 7. Native Yahboom YB-MAE01 (CI1302+STC8H) 5-byte binary frames & speaker broadcast
        # 7a. Chunked stream with noise prefix + wake frame + ASR command (AA 55 00 2B FB = 夹紧)
        parser = YahboomFrameParser()
        stream = b"\x00\xaa\x11" + bytes([0xAA, 0x55, 0x03, 0x00, 0xFB]) + encode_yahboom_command_frame(0x2B)
        parsed = parser.feed(stream[:6]) + parser.feed(stream[6:])
        assert len(parsed) == 2 and parsed[0].is_status and parsed[1].is_asr_command and parsed[1].data_id == 0x2B

        # 7b. AA 55 00 01 FB (小车停止) -> <50ms L0 E-Stop directly via gateway
        r_yb_stop = client.post("/api/voice/serial_frame", json={"hex_frame": "AA 55 00 01 FB"})
        assert r_yb_stop.status_code == 200
        ybs = r_yb_stop.json()
        assert ybs["intercepted_safety"] is True and ybs["safety_action"] == "estop" and ybs["latency_ms"] < 50.0
        assert gw_ctx.bridge.get_safety_status().estop_latched is True
        assert client.post("/api/robot/clear_estop").status_code == 200

        # 7c. AA FF 00 21 FB (prose header variant, 回到原点) -> L0 SAFE_HOME
        r_yb_home = client.post("/api/voice/serial_frame", json={"hex_frame": "AA FF 00 21 FB"})
        assert r_yb_home.status_code == 200 and r_yb_home.json()["safety_action"] == "safe_home"

        # 7d. AA 55 00 2B FB (夹紧) -> direct deterministic gripper plugin (bypassed LLM!)
        r_yb_grip = client.post(
            "/api/voice/serial_frame",
            json={"hex_frame": "AA 55 00 2B FB", "execution_mode": "SIM_RUN"},
        )
        assert r_yb_grip.status_code == 200
        assert r_yb_grip.json()["ok"] is True and r_yb_grip.json()["bypassed_llm"] is True

        # 7e. Passive onboard speaker broadcast API (init_done -> AA 55 FF 67 FB)
        r_bc = client.post("/api/voice/yahboom/broadcast", json={"broadcast": "init_done"})
        assert r_bc.status_code == 200
        assert r_bc.json()["frame_hex"] == "AA 55 FF 67 FB"
        assert encode_yahboom_broadcast_frame(0x67) == bytes([0xAA, 0x55, 0xFF, 0x67, 0xFB])
        assert client.get("/api/voice/yahboom/config").status_code == 200
    finally:
        gw_ctx.stop()
