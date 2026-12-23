"""Tests for rebot_urdf_studio: modular URDF/MJCF auto-assembly, CAD conversion, and Pinocchio-MuJoCo parity."""

from __future__ import annotations

from pathlib import Path

import trimesh

from rebot_contracts import get_hub_root, load_profile
from rebot_urdf_studio import build_and_sync_profile, convert_cad_to_stl


def test_build_and_parity_gemini305_soft_profile(tmp_path: Path) -> None:
    hub = get_hub_root()
    prof = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml")
    res = build_and_sync_profile(prof, output_base_dir=tmp_path / "compiled", snapshot_dir=tmp_path / "snaps")

    assert res.assembled.urdf_path.exists()
    assert res.mjcf_path.exists()
    assert res.assembled.threejs_manifest_path.exists()
    assert res.parity.passed, f"Parity failed: {res.parity}"
    assert res.parity.max_fk_pos_err_m < 1e-3
    assert res.parity.max_fk_rot_err_rad < 1e-3
    assert res.parity.max_gravity_err_nm < 1e-2
    assert not res.parity.limit_mismatches

    # Profile synced with stale calibration flags triggered by hardware change
    robot = prof.primary_robot()
    assert robot.calibration_status.handeye_stale is True
    assert robot.calibration_status.gravity_stale is True
    assert robot.calibration_status.mit_gains_stale is True
    assert res.profile_snapshot_path is not None and res.profile_snapshot_path.exists()


def test_build_and_parity_gemini2_rigid_profile(tmp_path: Path) -> None:
    hub = get_hub_root()
    prof = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini2_rigid_tactile.yaml")
    res = build_and_sync_profile(prof, output_base_dir=tmp_path / "compiled", snapshot_dir=tmp_path / "snaps")
    assert res.parity.passed, f"Parity failed: {res.parity}"
    assert abs(res.assembled.total_payload_mass_kg - 0.13767) < 1e-4


def test_custom_cad_mm_auto_scale_and_assembly_parity(tmp_path: Path) -> None:
    # Create a synthetic millimeter-scale bracket STL (40mm x 30mm x 20mm)
    mm_box = trimesh.creation.box(extents=[40.0, 30.0, 20.0])
    mm_stl = tmp_path / "custom_bracket_mm.stl"
    mm_box.export(str(mm_stl))

    analysis = convert_cad_to_stl(mm_stl, tmp_path / "conv", "bracket", mass_kg=0.12)
    assert analysis.scale_applied == 0.001
    assert max(analysis.extents_m) < 0.05

    hub = get_hub_root()
    prof = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml")
    prof.assembly.wrist_mount = "gemini305_case_v3"
    prof.assembly.custom_attachments.append(
        {
            "id": "custom_tool_bracket",
            "name": "3D Printed Tool Bracket",
            "parent_link": "link6",
            "mount_xyz_m": [0.02, 0.0, 0.06],
            "mass_kg": 0.12,
            "mesh_path": str(mm_stl),
        }
    )
    res = build_and_sync_profile(prof, output_base_dir=tmp_path / "compiled", snapshot_dir=tmp_path / "snaps")
    assert res.parity.passed, f"Custom CAD assembly parity failed: {res.parity}"
    assert abs(res.assembled.total_payload_mass_kg - (0.07804 + 0.12)) < 1e-4


def _make_sample_step_file(step_path: Path) -> None:
    import os
    import shutil
    import subprocess

    fc = shutil.which("freecadcmd") or shutil.which("FreeCADCmd")
    assert fc, "freecadcmd is required to synthesize test STEP geometry"
    env = os.environ.copy()
    env["OUT_STEP"] = str(step_path)
    proc = subprocess.run(
        [fc, "-c", "import os, Part; s = Part.makeBox(40, 30, 20); s.exportStep(os.environ['OUT_STEP'])"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0 and step_path.is_file()


def test_step_and_stp_conversion_with_freecad_fallback_and_gateway_mount(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import numpy as np
    from fastapi.testclient import TestClient
    from rebot_gateway import ReBotGatewayContext, create_gateway_app
    from rebot_urdf_studio import mesh_converter

    step_file = tmp_path / "fixture_bracket.step"
    _make_sample_step_file(step_file)
    stp_file = tmp_path / "fixture_bracket.stp"
    stp_file.write_bytes(step_file.read_bytes())

    # 1. Primary path (cascadio if installed, else freecadcmd) produces SI meters (0.04 x 0.03 x 0.02 m)
    a_step = convert_cad_to_stl(step_file, tmp_path / "conv_step", "bracket_step", mass_kg=0.15)
    assert a_step.visual_stl.is_file()
    assert a_step.collision_hull_stl.is_file()
    assert a_step.source_format == ".step"
    assert a_step.converter_engine in ("cascadio", "freecadcmd")
    assert np.allclose(sorted(a_step.extents_m), [0.02, 0.03, 0.04], atol=1e-3)

    # 2. Verify automatic fallback to freecadcmd when cascadio fails
    monkeypatch.setattr(
        mesh_converter,
        "_convert_step_with_cascadio",
        lambda _p: (_ for _ in ()).throw(RuntimeError("simulated cascadio missing")),
    )
    a_stp = convert_cad_to_stl(stp_file, tmp_path / "conv_stp", "bracket_stp", mass_kg=0.15)
    assert a_stp.converter_engine == "freecadcmd"
    assert a_stp.scale_applied == 0.001
    assert np.allclose(sorted(a_stp.extents_m), [0.02, 0.03, 0.04], atol=1e-3)

    # 3. Gateway /api/urdf/import_mesh + /api/urdf/custom_meshes + /api/urdf/assemble mount & unmount
    from rebot_contracts import get_assets_root

    real_assets = get_assets_root()
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path / "assets"))
    # Link base robot_assets into temp assets root so assemble_urdf finds templates
    tmp_assets = tmp_path / "assets"
    tmp_assets.mkdir(parents=True, exist_ok=True)
    for sub in ("robot_assets", "calibrations"):
        src_sub = real_assets / sub
        if src_sub.exists():
            if sub == "robot_assets":
                dst_ra = tmp_assets / "robot_assets"
                dst_ra.mkdir(parents=True, exist_ok=True)
                for inner in ("urdf", "mjcf"):
                    if (src_sub / inner).exists():
                        (dst_ra / inner).symlink_to(src_sub / inner)
            else:
                (tmp_assets / sub).symlink_to(src_sub)

    prof_path = get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"
    ctx = ReBotGatewayContext(
        prof_path,
        backend="mock",
        mock_sensors=True,
        embedded=True,
        recordings_dir=tmp_path / "rec",
        datasets_root=tmp_path / "datasets",
        rl_checkpoints_root=tmp_path / "rl",
        generated_plugins_dir=tmp_path / "plugins",
        shm_prefix="rebot_test_step_urdf",
        socket_path=tmp_path / "rt.sock",
    )
    ctx.start()
    try:
        client = TestClient(create_gateway_app(ctx))
        imp = client.post(
            "/api/urdf/import_mesh?component_id=step_mount&mass_kg=0.15",
            files={"file": ("fixture_bracket.STEP", step_file.read_bytes(), "application/octet-stream")},
        )
        assert imp.status_code == 200, imp.text
        imp_body = imp.json()
        assert imp_body["ok"] is True
        assert imp_body["component_id"] == "step_mount"
        assert imp_body["source_format"] == ".step"

        listed = client.get("/api/urdf/custom_meshes").json()
        assert any(it["component_id"] == "step_mount" for it in listed["items"])

        # A colliding bracket must not replace the installed assembly.
        invalid = {"custom_attachments": [{"id":"step_mount", "mesh_path":imp_body["visual_mesh"],
                                            "mount_xyz_m":[0.01, 0.0, 0.05]}]}
        before = ctx.profile.assembly.model_dump()
        check = client.post("/api/urdf/preview", json=invalid).json()
        assert check["conflicts"] and not check["ok"]
        assert client.post("/api/urdf/assemble", json=invalid).status_code == 400
        assert ctx.profile.assembly.model_dump() == before
        # Mount a clear fixture and verify parity
        asm = client.post(
            "/api/urdf/assemble",
            json={
                "custom_attachments": [
                    {
                        "id": "step_mount",
                        "name": "fixture_bracket",
                        "parent_link": "link6",
                        "mount_xyz_m": [0.15, 0.0, 0.05],
                        "mount_rpy_rad": [0.0, 0.0, 0.0],
                        "mass_kg": 0.15,
                        "mesh_path": imp_body["visual_mesh"],
                    }
                ]
            },
        )
        assert asm.status_code == 200, asm.text
        asm_body = asm.json()
        assert asm_body["ok"] is True
        assert asm_body["parity"]["passed"] is True
        assert "custom_attachments" in asm_body["changed_fields"]

        # Unmount and delete
        unmount = client.post("/api/urdf/assemble", json={"custom_attachments": []})
        assert unmount.status_code == 200
        assert unmount.json()["parity"]["passed"] is True
        d_res = client.delete("/api/urdf/custom_meshes/step_mount")
        assert d_res.status_code == 200
    finally:
        ctx.stop()
