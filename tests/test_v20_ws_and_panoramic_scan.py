"""v2.0 regression tests for Item 4 (panoramic viewpoints) & Phase 0 WS telemetry slices."""

from __future__ import annotations

from pathlib import Path

from rebot_core.skill_workspace_config import SkillWorkspaceConfigStore


def test_panoramic_viewpoints_cap_8_delete_and_clear(tmp_path: Path) -> None:
    store = SkillWorkspaceConfigStore(tmp_path / "ws.json")
    assert len(store.list_panoramic_viewpoints()) == 3
    q = [0.0, 0.3, 0.3, 0.0, 0.0, 0.0]
    for i in range(5):
        entry = store.add_panoramic_viewpoint(name=f"视角{i+4}", q_rad=q)
        assert "id" in entry and entry["source"] == "taught"
    assert len(store.list_panoramic_viewpoints()) == 8

    # 9th raises cleanly
    try:
        store.add_panoramic_viewpoint(name="溢出视角", q_rad=q)
        assert False, "Expected ValueError past 8 viewpoints"
    except ValueError:
        pass

    # Delete single taught viewpoint
    first_id = store.list_panoramic_viewpoints()[0]["id"]
    store.delete_panoramic_viewpoint(first_id)
    assert len(store.list_panoramic_viewpoints()) == 7

    # Clear all viewpoints
    store.clear_panoramic_viewpoints()
    assert store.list_panoramic_viewpoints() == []


def test_ws_telemetry_includes_all_v20_slices() -> None:
    src = Path("packages/rebot_gateway/src/rebot_gateway/app.py").read_text(encoding="utf-8")
    assert "telemetry = SharedTelemetry(make_snapshot)" in src
    assert "await ws.send_text(await telemetry.sample())" in src
    ws_block = src[src.index("async def make_snapshot"):src.index("async def ws_telemetry")]
    for key in (
        'snap["skill_workspace"]',
        'snap["sorting_session"]',
        'snap["eskf_tracking"]',
        'snap["mit_autotune"]',
        'snap["tactile_calib_session"]',
        'snap["gripper_check_session"]',
    ):
        assert key in ws_block, f"Missing {key} in ws_telemetry"
