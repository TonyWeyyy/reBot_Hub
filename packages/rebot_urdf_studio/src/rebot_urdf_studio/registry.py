"""Declarative modular hardware component registry for B601-RS."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import pi
from typing import Literal


@dataclass(frozen=True)
class ComponentSpec:
    component_id: str
    category: Literal["arm_base", "end_effector", "wrist_mount", "tactile_pads", "custom"]
    display_name: str
    parent_link: str
    mount_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mount_rpy_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mass_kg: float = 0.0
    com_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    diag_inertia: tuple[float, float, float] = (1e-5, 1e-5, 1e-5)
    box_size_m: tuple[float, float, float] = (0.03, 0.03, 0.02)
    rgba: tuple[float, float, float, float] = (0.15, 0.18, 0.22, 1.0)
    extra_frames: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = field(
        default_factory=dict
    )
    affects_calibrations: tuple[str, ...] = ()
    urdf_template_key: str = ""
    finger_mass_kg: float | None = None


_BUILTIN_COMPONENTS: dict[str, ComponentSpec] = {
    "b601_rs_core": ComponentSpec(
        component_id="b601_rs_core",
        category="arm_base",
        display_name="Seeed reBot Arm B601-RS 6-DoF Core",
        parent_link="world",
        urdf_template_key="urdf_rigid",
    ),
    "rigid_gripper_official": ComponentSpec(
        component_id="rigid_gripper_official",
        category="end_effector",
        display_name="硬爪",
        parent_link="gripper_end",
        urdf_template_key="urdf_rigid",
        finger_mass_kg=0.0752,
        affects_calibrations=("gravity", "gripper", "mit_gains"),
    ),
    "soft_gripper_tpu": ComponentSpec(
        component_id="soft_gripper_tpu",
        category="end_effector",
        display_name="软爪",
        parent_link="gripper_end",
        urdf_template_key="urdf_soft_gemini305",
        finger_mass_kg=0.07914,
        affects_calibrations=("gravity", "gripper", "tactile", "mit_gains"),
    ),
    "tactile_gripper_v13": ComponentSpec(
        component_id="tactile_gripper_v13",
        category="end_effector",
        display_name="自研触觉夹爪",
        parent_link="gripper_end",
        urdf_template_key="urdf_rigid",
        finger_mass_kg=0.050,
        affects_calibrations=("gravity", "gripper", "mit_gains", "tactile", "handeye"),
    ),
    "d435i_mount": ComponentSpec(
        component_id="d435i_mount", category="wrist_mount",
        display_name="RealSense D435i · 直装支架（估算）", parent_link="link6",
        mount_xyz_m=(0.058, 0, 0.082), mass_kg=0.102,  # 75 g camera + estimated 27 g mount
        box_size_m=(0.025, 0.090, 0.025),
        diag_inertia=(7.41625e-5, 1.0625e-5, 7.41625e-5),
        extra_frames={"cam_color_optical": ((0, 0, 0.0125), (0, 0, pi / 2))},
        affects_calibrations=("gravity", "handeye", "mit_gains"),
    ),
    "gemini305_case_v3": ComponentSpec(
        component_id="gemini305_case_v3",
        category="wrist_mount",
        display_name="Orbbec Gemini 305 + 3D Printed Case v3 (0.095 kg)",
        parent_link="link6",
        mount_xyz_m=(0.063, -0.010, 0.079),
        mount_rpy_rad=(0.0, 0.0, 0.0),
        mass_kg=0.095,
        com_xyz_m=(0.0, 0.0, 0.0),
        diag_inertia=(3.0e-5, 3.5e-5, 2.5e-5),
        box_size_m=(0.044, 0.058, 0.026),
        rgba=(0.12, 0.13, 0.15, 1.0),
        extra_frames={
            "cam_color_optical": ((0.0, 0.0, 0.015), (0, 0, pi / 2)),
        },
        affects_calibrations=("gravity", "handeye", "mit_gains"),
    ),
    "gemini2_v1_mount": ComponentSpec(
        component_id="gemini2_v1_mount",
        category="wrist_mount",
        display_name="Orbbec Gemini 2 + V1 Flat Mount (0.320 kg)",
        parent_link="link6",
        mount_xyz_m=(0.056, -0.011, 0.095),
        mount_rpy_rad=(0.0, 0.0, 0.0),
        mass_kg=0.320,
        com_xyz_m=(0.0, 0.0, 0.0),
        diag_inertia=(2.2e-4, 1.8e-4, 1.4e-4),
        box_size_m=(0.030, 0.090, 0.029),
        rgba=(0.18, 0.20, 0.22, 1.0),
        extra_frames={
            "cam_color_optical": ((0.0, 0.0, 0.018), (0, 0, pi / 2)),
        },
        affects_calibrations=("gravity", "handeye", "mit_gains"),
    ),
    "d405_mount_30deg": ComponentSpec(
        component_id="d405_mount_30deg",
        category="wrist_mount",
        display_name="Intel RealSense D405 + 30deg Wrist Mount (0.085 kg)",
        parent_link="link6",
        mount_xyz_m=(0.058, 0.0, 0.082),
        mount_rpy_rad=(0.0, 0.5236, 0.0),
        mass_kg=0.085,
        com_xyz_m=(0.0, 0.0, 0.0),
        diag_inertia=(2.5e-5, 2.5e-5, 2.0e-5),
        box_size_m=(0.042, 0.042, 0.023),
        rgba=(0.95, 0.35, 0.05, 1.0),
        extra_frames={
            "cam_color_optical": ((0.0, 0.0, 0.014), (0, 0, pi / 2)),
        },
        affects_calibrations=("gravity", "handeye", "mit_gains"),
    ),
    "sen0705_tactile_pads": ComponentSpec(
        component_id="sen0705_tactile_pads",
        category="tactile_pads",
        display_name="DFRobot SEN0705 Dual 4x8 Tactile Array Pads (0.018 kg)",
        parent_link="gripper_end",
        mount_xyz_m=(0.0, 0.0, 0.0),
        mount_rpy_rad=(0.0, 0.0, 0.0),
        mass_kg=0.018,
        com_xyz_m=(-0.01, 0.0, 0.0),
        diag_inertia=(4.0e-6, 4.0e-6, 4.0e-6),
        box_size_m=(0.028, 0.014, 0.004),
        rgba=(0.85, 0.55, 0.10, 1.0),
        extra_frames={
            "left_tactile_pad": ((0.0, -0.018, 0.0), (0.0, 0.0, 0.0)),
            "right_tactile_pad": ((0.0, 0.018, 0.0), (0.0, 0.0, 0.0)),
        },
        affects_calibrations=("tactile",),
    ),
    "none": ComponentSpec(
        component_id="none",
        category="wrist_mount",
        display_name="No Attachment",
        parent_link="link6",
        mass_kg=0.0,
    ),
}


def get_component(component_id: str) -> ComponentSpec:
    if component_id not in _BUILTIN_COMPONENTS:
        raise KeyError(
            f"Unknown component '{component_id}'. Available: {sorted(_BUILTIN_COMPONENTS)}"
        )
    return _BUILTIN_COMPONENTS[component_id]


def list_components(category: str | None = None) -> list[ComponentSpec]:
    specs = list(_BUILTIN_COMPONENTS.values())
    if category:
        return [s for s in specs if s.category == category]
    return specs


# Driver identity is derived from a mount, never inferred from a profile filename.
WRIST_CAMERAS = {
    "gemini2_v1_mount": ("orbbec_gemini2", "Orbbec Gemini 2"),
    "gemini305_case_v3": ("orbbec_gemini305", "Orbbec Gemini 305"),
    "d435i_mount": ("realsense_d435i", "RealSense D435i"),
    "d405_mount_30deg": ("realsense_d405", "RealSense D405"),
}
