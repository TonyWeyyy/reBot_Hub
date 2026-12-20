"""Tests for native MotorBridge Studio diagnostics, calibration, and register catalog integration."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from rebot_calib_plugins import (
    ROBSTRIDE_PARAM_CATALOG,
    decode_robstride_faults,
    get_damiao_register_catalog,
    probe_can_interfaces,
)
from rebot_contracts import get_hub_root
from rebot_gateway import ReBotGatewayContext, create_gateway_app


def test_motorbridge_catalogs_and_fault_decoding() -> None:
    assert len(ROBSTRIDE_PARAM_CATALOG) >= 29
    ro_names = {p["name"] for p in ROBSTRIDE_PARAM_CATALOG if p["access"] == "RO"}
    assert {"mechPos", "iqf", "mechVel", "VBUS"}.issubset(ro_names)

    dm_regs = get_damiao_register_catalog()
    assert len(dm_regs) >= 26
    dm_names = {r["name"] for r in dm_regs}
    assert {"MST_ID", "ESC_ID", "PMAX", "VMAX", "TMAX"}.issubset(dm_names)

    faults = decode_robstride_faults((1 << 0) | (1 << 3) | (1 << 7), warning_bits=0x02)
    assert any("欠压" in m for m in faults)
    assert any("磁编码器" in m for m in faults)
    assert any("CAN 通信超时" in m for m in faults)
    assert any("告警" in m for m in faults)


def test_probe_can_interfaces_parses_mock_sysfs(tmp_path: Path) -> None:
    net = tmp_path / "net"
    net.mkdir()
    c0 = net / "can0"
    c0.mkdir()
    (c0 / "operstate").write_text("down\n", encoding="utf-8")
    v0 = net / "vcan0"
    v0.mkdir()
    (v0 / "operstate").write_text("up\n", encoding="utf-8")
    eth0 = net / "eth0"
    eth0.mkdir()
    (eth0 / "operstate").write_text("up\n", encoding="utf-8")

    found = probe_can_interfaces(net_root=net)
    names = [f["name"] for f in found]
    assert names == ["can0", "vcan0"]
    assert found[0]["up"] is False
    assert found[1]["up"] is True


def test_gateway_motorbridge_endpoints_and_safety_guards(tmp_path: Path) -> None:
    profile = get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"
    ctx = ReBotGatewayContext(
        profile,
        backend="mock",
        mock_sensors=True,
        embedded=True,
        recordings_dir=tmp_path / "rec",
        datasets_root=tmp_path / "datasets",
        rl_checkpoints_root=tmp_path / "rl",
        generated_plugins_dir=tmp_path / "plugins",
        shm_prefix="rebot_test_motors",
        socket_path=tmp_path / "rt.sock",
    )
    ctx.start()
    try:
        client = TestClient(create_gateway_app(ctx))

        # 1. Status & catalog
        st = client.get("/api/motors/status").json()
        assert st["ok"] is True
        assert st["sdk_available"] is True
        assert len(st["motors"]) == 7

        cat = client.get("/api/motors/catalog").json()
        assert cat["ok"] is True
        assert len(cat["robstride_params"]) >= 29
        assert len(cat["damiao_registers"]) >= 26

        # 2. Scan & 7-joint self-check
        scan = client.post("/api/motors/scan", json={"channel": "can_nonexistent_test", "vendor": "robstride"}).json()
        assert scan["ok"] is True
        assert scan["detected_count"] == 7

        sc = client.post("/api/motors/self_check?channel=can_nonexistent_test").json()
        assert sc["ok"] is True
        assert len(sc["items"]) == 8  # 1 SocketCAN + 7 joints

        # 3. Safety gates on Zero + Save, Set ID, and Param Write
        bad_zero = client.post(
            "/api/motors/zero",
            json={"motor_ids": [1], "channel": "can_nonexistent_test", "confirm_safe_pose": False},
        )
        assert bad_zero.status_code == 400

        ok_zero = client.post(
            "/api/motors/zero",
            json={"motor_ids": [1, 2], "channel": "can_nonexistent_test", "confirm_safe_pose": True},
        )
        assert ok_zero.status_code == 200
        assert ok_zero.json()["zeroed_ids"] == [1, 2]

        # Read-only parameter cannot be written; write without confirm must fail
        ro_write = client.post(
            "/api/motors/param/write",
            json={
                "vendor": "robstride",
                "channel": "can_nonexistent_test",
                "motor_id": 1,
                "param_addr": 0x7019,
                "data_type": "f32",
                "value": 1.0,
                "confirm_high_risk": True,
            },
        )
        assert ro_write.status_code == 400

        r_vbus = client.post(
            "/api/motors/param/read",
            json={
                "vendor": "robstride",
                "channel": "can_nonexistent_test",
                "motor_id": 1,
                "param_addr": 0x701C,
                "data_type": "f32",
            },
        )
        assert r_vbus.status_code == 200
        assert r_vbus.json()["value"] > 20.0

        w_kp = client.post(
            "/api/motors/param/write",
            json={
                "vendor": "robstride",
                "channel": "can_nonexistent_test",
                "motor_id": 1,
                "param_addr": 0x701E,
                "data_type": "f32",
                "value": 36.5,
                "store": True,
                "confirm_high_risk": True,
            },
        )
        assert w_kp.status_code == 200
        assert w_kp.json()["stored"] is True

        # 4. TSV Export & Diff Import
        exp = client.get("/api/motors/params/export_tsv").json()
        assert exp["ok"] is True
        tsv = exp["tsv"]
        assert "limit_torque" in tsv

        imp = client.post(
            "/api/motors/params/import_tsv",
            json={"tsv_text": tsv, "channel": "can_nonexistent_test", "confirm_high_risk": True},
        )
        assert imp.status_code == 200
        assert imp.json()["updated_count"] == 0
        assert imp.json()["skipped_count"] > 0

        # 5. Reassign CAN ID safety gate + execution + Manual card
        bad_id = client.post(
            "/api/motors/set_id",
            json={"vendor": "robstride", "channel": "can_nonexistent_test", "old_id": 1, "new_id": 11, "confirm_high_risk": False},
        )
        assert bad_id.status_code == 400

        manual = client.post(
            "/api/motors/manual",
            json={"vendor": "damiao", "model": "4310", "motor_id": 9, "master_id": 0x19},
        )
        assert manual.status_code == 200
        assert manual.json()["motor"]["key"] == "damiao:9"
    finally:
        ctx.stop()
