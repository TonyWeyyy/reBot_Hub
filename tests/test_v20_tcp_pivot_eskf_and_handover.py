"""v2.0 regression tests for Item 1 (TCP pivot), Item 2 (SE3 ESKF + 6D overlay), and Item 5 (handover)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from rebot_core.se3_eskf import SE3ESKF, quat_to_rpy_deg, rotvec_to_quat
from rebot_core.skill_workspace_config import SkillWorkspaceConfigStore
from rebot_gateway.video_renderer import MultiStreamVideoRenderer


def test_se3_eskf_tracks_position_orientation_and_lead() -> None:
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    filt = SE3ESKF(pos_m=np.array([0.25, 0.0, 0.12]), quat_wxyz=q0)
    for k in range(1, 10):
        filt.predict(0.05)
        p_meas = np.array([0.25 + 0.01 * k, 0.0, 0.12])
        q_meas = rotvec_to_quat(np.array([0.0, 0.0, 0.05 * k]))
        assert filt.update(p_meas, q_meas, gate=False)
    p_lead, _ = filt.predict_lead(0.2)
    assert p_lead[0] > filt.p[0]
    _, _, yaw_deg = quat_to_rpy_deg(filt.q)
    assert yaw_deg > 5.0


def test_eskf_6d_overlay_renders_hud_and_axes() -> None:
    bgr = np.full((480, 640, 3), 40, dtype=np.uint8)
    ov = {
        "boxes_2d": [{"track_id": 1, "label": "cup", "bbox_xyxy": [100, 120, 220, 260], "locked": True, "speed_m_s": 0.05}],
        "obbs_3d": [{"corners_uv": [(120, 140), (200, 140), (200, 240), (120, 240), (130, 130), (210, 130), (210, 230), (130, 230)], "locked": True}],
        "axes_6d": [{"origin": (160, 190), "x": (200, 190), "y": (160, 150), "z": (140, 175), "locked": True}],
        "lead_arrows": [{"start": (160, 190), "end": (195, 180), "locked": True}],
        "depth_pip_bgr": np.full((126, 224, 3), 120, dtype=np.uint8),
        "hud_line1": "ESKF 6D TEST",
        "hud_line2": "XYZ=(0.25,0.00,0.12)",
    }
    out = MultiStreamVideoRenderer._draw_eskf_6d_overlay(bgr, ov)
    assert out.shape == bgr.shape
    assert not np.array_equal(out, bgr)


def test_handover_multi_named_points_and_workflow(tmp_path: Path) -> None:
    store = SkillWorkspaceConfigStore(tmp_path / "ws.json")
    store.add_handover_point(name="右手递物点", pos_m=[0.30, -0.10, 0.25], q_rad=[0.0, 0.3, 0.3, 0.0, 0.0, 0.0])
    resolved = store.resolve_handover_point("右手")
    assert resolved["name"] == "右手递物点"
    assert resolved["pos_m"][0] == 0.30
    wf = Path("skills/safe_handover_to_human/workflow.yaml").read_text(encoding="utf-8")
    assert "grasp.execute_pick" in wf and "force.compliant_handover" in wf
