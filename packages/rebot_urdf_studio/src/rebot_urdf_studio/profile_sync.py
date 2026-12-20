"""End-to-end hardware change pipeline: assemble URDF -> compile MJCF -> verify parity -> sync Profile."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .registry import WRIST_CAMERAS
from rebot_contracts import CameraConfig, HardwareProfile, save_profile_snapshot

from .mjcf_compiler import compile_mjcf_from_urdf
from .parity_verifier import ParityReport, verify_urdf_mjcf_parity
from .urdf_assembler import AssembledModel, assemble_urdf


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
    asm = profile.assembly
    if asm.end_effector == "tactile_gripper_v13":
        # Migrate only the old fixed placeholder when installing the moving fingers.
        asm.custom_attachments = [a for a in asm.custom_attachments if a.get("id") != "V13_Assembly_Reference"]
    assembled = assemble_urdf(profile.assembly, output_base_dir=output_base_dir)
    mjcf_path = compile_mjcf_from_urdf(assembled)
    parity = verify_urdf_mjcf_parity(assembled.urdf_path, mjcf_path)

    if enforce_parity and not parity.passed:
        raise RuntimeError(
            f"URDF/MJCF parity gate blocked publish: "
            f"pos_err={parity.max_fk_pos_err_m:.5f}m, "
            f"rot_err={parity.max_fk_rot_err_rad:.5f}rad, "
            f"grav_err={parity.max_gravity_err_nm:.5f}Nm, "
            f"limits={parity.limit_mismatches}"
        )

    robot = profile.primary_robot()
    from rebot_contracts import v13
    ee = robot.end_effector
    if v13.installed(profile):
        ee.tactile_left_gain, ee.tactile_right_gain = v13.GAINS
        ee.tactile_left_flip_length = ee.tactile_right_flip_length = False
        ee.tactile_left_flip_width = ee.tactile_right_flip_width = False
        ee.tactile_baudrate, robot.tactile_hz = 115200, 50.
    elif robot.urdf_variant == "tactile_gripper_v13" and (ee.tactile_left_gain, ee.tactile_right_gain) == v13.GAINS:
        ee.tactile_left_gain = ee.tactile_right_gain = 1.
    robot.urdf_variant = {"rigid_gripper_official": "standard", "soft_gripper_tpu": "soft_gripper",
                          "tactile_gripper_v13": "tactile_gripper_v13"}[asm.end_effector]
    wrist = next((c for c in profile.cameras if c.mount_slot == "wrist"), None)
    if asm.wrist_mount in WRIST_CAMERAS:
        driver, label = WRIST_CAMERAS[asm.wrist_mount]
        if wrist is None or wrist.driver != driver:
            profile.cameras = [c for c in profile.cameras if c.mount_slot != "wrist"]
            profile.cameras.insert(0, CameraConfig(
                cam_id="wrist_rgbd", driver=driver, product_name=label,
                mount_parent=f"{robot.robot_id}/gripper_end",
                fps=30 if driver.startswith("realsense") else 60,
                depth_valid_range_m=(0.04 if driver == "realsense_d405" else 0.07, 1.2)))
            robot.calibration_status.handeye_stale = True
    elif wrist:
        profile.cameras.remove(wrist)
    prev_hash = robot.assets.compiled_hash
    changed = prev_hash != assembled.assembly_hash

    robot.assets.urdf = str(assembled.urdf_path)
    robot.assets.mjcf = str(mjcf_path)
    robot.assets.compiled_hash = assembled.assembly_hash
    robot.mit_v15.gravity_payload_mass_kg = assembled.total_payload_mass_kg
    robot.mit_v15.gravity_payload_com_link6_m = list(assembled.payload_com_link6_m)

    if changed:
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        robot.calibration_status.last_updated_utc = now_utc
        # Removal also invalidates the previous mount/pad, even if absent in the new model.
        robot.calibration_status.handeye_stale = True
        robot.calibration_status.tactile_stale = True
        robot.mit_v15.gravity_model_mode = "legacy"
        robot.mit_v15.gravity_payload_delta_inertial = [0.0] * 4
        robot.mit_v15.dynamics_identified_enable = False
        if "gravity" in assembled.affected_calibrations:
            robot.calibration_status.gravity_stale = True
            robot.mit_v15.gravity_static_delta = []
            robot.mit_v15.gravity_static_delta_hash = ""
        if "handeye" in assembled.affected_calibrations:
            robot.calibration_status.handeye_stale = True
        if "tactile" in assembled.affected_calibrations:
            robot.calibration_status.tactile_stale = True
        if "mit_gains" in assembled.affected_calibrations:
            robot.calibration_status.mit_gains_stale = True
        if "gripper" in assembled.affected_calibrations:
            robot.calibration_status.gripper_stale = True

    snap = save_profile_snapshot(profile, snapshot_dir=snapshot_dir, tag=f"urdf_{assembled.assembly_hash}") if save_snapshot else None
    return BuildResult(
        assembled=assembled,
        mjcf_path=mjcf_path,
        parity=parity,
        profile_snapshot_path=snap,
        recommended_calibrations=tuple(sorted(set(assembled.affected_calibrations) | {"handeye", "tactile"})) if changed else (),
    )
