"""v2.0 regression tests for Item 6 (V13.1 pad geometry, no auto-fill) & Item 3 (sorting + VLM)."""

from __future__ import annotations

from pathlib import Path

from rebot_core.vision_grasp_config import DEFAULT_VISION_GRASP_CLASSES, VisionGraspConfigStore
from rebot_core.vlm_service import classify_objects_rule_fallback
from rebot_grasp_plugins.grasp_planner import V13_PAD_CENTER_X, V13_TIP_X


def test_v13_pad_constants_and_tray_classes() -> None:
    assert abs(V13_PAD_CENTER_X - 0.01156) < 1e-6
    assert abs(V13_TIP_X - 0.02406) < 1e-6
    for cls in ("tray", "plate", "container", "basket"):
        assert cls in DEFAULT_VISION_GRASP_CLASSES


def test_vision_grasp_never_persists_selected_target(tmp_path: Path) -> None:
    p = tmp_path / "vg.json"
    store = VisionGraspConfigStore(p)
    store.update({"selected_target": "cup", "grasp_depth_bias_m": 0.005, "cbf_enabled": True})
    assert store.snapshot()["selected_target"] == "cup"
    # Reloading from disk MUST NOT restore selected_target
    reloaded = VisionGraspConfigStore(p)
    assert reloaded.snapshot()["selected_target"] == ""
    assert abs(reloaded.snapshot()["grasp_depth_bias_m"] - 0.005) < 1e-6
    assert reloaded.snapshot()["cbf_enabled"] is True


def test_vlm_rule_fallback_routes_fragile_vs_rigid() -> None:
    res = classify_objects_rule_fallback(
        objects=[
            {"obj_id": 1, "label": "glass_cup", "color_tag": "clear"},
            {"obj_id": 2, "label": "metal_block", "color_tag": "gray"},
        ],
        zones=[
            {"zone_id": "z_fragile", "name": "易碎区"},
            {"zone_id": "z_rigid", "name": "工具硬区"},
        ],
    )
    assert res["ok"] and res["source"] == "rule_fallback"
    by_id = {a["obj_id"]: a for a in res["assignments"]}
    assert by_id[1]["fragile"] is True and by_id[1]["use_compliant_place"] is True
    assert by_id[1]["target_zone_id"] == "z_fragile"
    assert by_id[2]["fragile"] is False and by_id[2]["target_zone_id"] == "z_rigid"
