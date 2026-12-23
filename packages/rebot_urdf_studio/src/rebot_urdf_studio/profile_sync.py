"""End-to-end hardware change pipeline: assemble URDF -> compile MJCF -> verify parity -> sync Profile."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from rebot_contracts import CameraConfig, HardwareProfile, save_profile_snapshot

from .mjcf_compiler import compile_mjcf_from_urdf
from .parity_verifier import ParityReport, verify_urdf_mjcf_parity
from .registry import CAMERAS
from .urdf_assembler import AssembledModel, assemble_urdf
from .wrist import resolve_camera, wrist_gaps_mm


@dataclass(frozen=True)
class BuildResult:
    assembled: AssembledModel
    mjcf_path: Path
    parity: ParityReport
    profile_snapshot_path: Path | None
    recommended_calibrations: tuple[str, ...]


def build_and_sync_profile(
    profile: HardwareProfile,
    output_base_dir: str | Path | None = None,
    snapshot_dir: str | Path | None = None,
    enforce_parity: bool = True,
    save_snapshot: bool = True,
) -> BuildResult:
    """Assemble URDF + MJCF for a HardwareProfile, verify parity, and update stale calibration flags."""
    from rebot_contracts.grippers import sync_gripper
    jaw = sync_gripper(profile)
    asm = profile.assembly
    if asm.end_effector == "tactile_gripper_v13":
        # Migrate only the old fixed placeholder when installing the moving fingers.
        asm.custom_attachments = [a for a in asm.custom_attachments if a.get("id") != "V13_Assembly_Reference"]
    assembled = assemble_urdf(profile.assembly, output_base_dir=output_base_dir)
    if asm.wrist_mount != "none" and (asm.wrist_xyz_m or asm.wrist_rpy_rad):
        for travel, gaps in zip((0, 25, 50), wrist_gaps_mm(assembled.urdf_path)):
            for gap, pair in gaps.values():
                if gap <= 0:
                    raise ValueError(f"安装位置修正导致干涉，单侧开度 {travel} mm，{pair}")
    mjcf_path = compile_mjcf_from_urdf(assembled)
    parity = verify_urdf_mjcf_parity(assembled.urdf_path, mjcf_path)

    if enforce_parity and not parity.passed:
        raise RuntimeError(
            f"URDF/MJCF parity gate blocked publish: "
            f"pos_err={parity.max_fk_pos_err_m:.5f}m, "
            f"rot_err={parity.max_fk_rot_err_rad:.5f}rad, "
            f"grav_err={parity.max_gravity_err_nm:.5f}Nm, "
            f"inertia_err={parity.max_inertia_err_kg_m2:.6g}, "
            f"limits={parity.limit_mismatches}"
        )

    robot = profile.primary_robot()
    from rebot_contracts import v13

    ee = robot.end_effector
    if v13.installed(profile) and (
        robot.urdf_variant != "tactile_gripper_v13"
        or (ee.tactile_left_gain, ee.tactile_right_gain) == (1.0, 1.0)
    ):
        ee.tactile_left_gain, ee.tactile_right_gain = v13.GAINS
        ee.tactile_left_flip_length = ee.tactile_right_flip_length = False
        ee.tactile_left_flip_width = ee.tactile_right_flip_width = False
        ee.tactile_baudrate, robot.tactile_hz = 115200, 50.0
    elif (
        not v13.installed(profile)
        and robot.urdf_variant == "tactile_gripper_v13"
        and (ee.tactile_left_gain, ee.tactile_right_gain) == v13.GAINS
    ):
        ee.tactile_left_gain = ee.tactile_right_gain = 1.0
    old_variant = robot.urdf_variant
    robot.urdf_variant = {
        "rigid_gripper_official": "standard",
        "soft_gripper_tpu": "soft_gripper",
        "tactile_gripper_v13": "tactile_gripper_v13",
    }[asm.end_effector]
    wrist = next((c for c in profile.cameras if c.mount_slot == "wrist"), None)
    asm.camera_model = driver = resolve_camera(asm)
    if driver:
        label = CAMERAS[driver][0]
        if wrist is None or wrist.driver != driver:
            profile.cameras = [c for c in profile.cameras if c.mount_slot != "wrist"]
            profile.cameras.insert(
                0,
                CameraConfig(
                    cam_id="wrist_rgbd",
                    driver=driver,
                    product_name=label,
                    mount_parent=f"{robot.robot_id}/gripper_end",
                    fps=30 if driver.startswith("realsense") else 60,
                    depth_valid_range_m=(0.04 if driver == "realsense_d405" else 0.07, 1.2),
                ),
            )
            robot.calibration_status.handeye_stale = True
    elif wrist:
        profile.cameras.remove(wrist)
    prev_hash = robot.assets.compiled_hash
    changed = prev_hash != assembled.assembly_hash

    affected = set(assembled.affected_calibrations) | {"handeye", "gravity", "mit_gains"}
    if changed:
        # Compare against the installed assembly, not the already edited candidate.
        old = {}
        try:
            manifest = Path(robot.assets.urdf).with_name("threejs_manifest.json")
            record = json.loads(manifest.read_text())
            if record["assembly_hash"] == prev_hash:
                old = record["assembly"]
        except (OSError, ValueError, KeyError):
            pass
        if (
            old_variant == robot.urdf_variant
            and old.get("end_effector") == asm.end_effector
            and old.get("tactile_pads") == asm.tactile_pads
        ):
            affected.difference_update({"tactile", "gripper"})
        else:
            affected.update({"tactile", "gripper"})

    if not jaw.tactile:
        affected.discard("tactile")
    robot.assets.urdf = str(assembled.urdf_path)
    robot.assets.mjcf = str(mjcf_path)
    robot.assets.compiled_hash = assembled.assembly_hash
    robot.mit_v15.gravity_payload_mass_kg = assembled.total_payload_mass_kg
    robot.mit_v15.gravity_payload_com_link6_m = list(assembled.payload_com_link6_m)

    if changed:
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        robot.calibration_status.last_updated_utc = now_utc
        for target in affected:
            setattr(robot.calibration_status, target + "_stale", True)
        robot.calibration_status.gravity_verified_digest = ""
        cfg = robot.mit_v15
        cfg.gravity_model_mode = "legacy"
        cfg.dynamics_identified_enable = cfg.traj_dyn_ff_enable = False
        # Start from the configured controller defaults, never the previous payload fit.
        for key in (
            "gravity_payload_delta_inertial",
            "gravity_static_delta",
            "gravity_static_delta_hash",
            "gravity_static_base_cols",
            "gravity_static_base_params",
            "gravity_static_base_offset_nm",
            "gravity_static_base_hash",
            "dynamics_pi_phys",
            "dynamics_pi_phys_hash",
            "dynamics_coulomb_nm",
            "dynamics_viscous_nms_rad",
            "gravity_ff_scale",
            "gravity_ff_bias_nm",
        ):
            setattr(cfg, key, type(cfg).model_fields[key].get_default(call_default_factory=True))

    snap = (
        save_profile_snapshot(profile, snapshot_dir=snapshot_dir, tag=f"urdf_{assembled.assembly_hash}")
        if save_snapshot
        else None
    )
    return BuildResult(
        assembled=assembled,
        mjcf_path=mjcf_path,
        parity=parity,
        profile_snapshot_path=snap,
        recommended_calibrations=tuple(sorted(affected)) if changed else (),
    )
