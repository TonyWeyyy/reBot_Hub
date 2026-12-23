"""Declarative modular hardware component registry for B601-RS."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from math import pi
from pathlib import Path
from typing import Literal

from rebot_contracts.grippers import GRIPPERS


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
    products: tuple[float, float, float] = (0.0, 0.0, 0.0)  # ixy, ixz, iyz
    mesh_name: str = ""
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
        display_name=GRIPPERS["rigid_gripper_official"].name,
        parent_link="gripper_end",
        urdf_template_key="urdf_rigid",
        finger_mass_kg=0.0752,
        affects_calibrations=("gravity", "gripper", "mit_gains"),
    ),
    "soft_gripper_tpu": ComponentSpec(
        component_id="soft_gripper_tpu",
        category="end_effector",
        display_name=GRIPPERS["soft_gripper_tpu"].name,
        parent_link="gripper_end",
        urdf_template_key="urdf_soft_gemini305",
        finger_mass_kg=0.07914,
        affects_calibrations=("gravity", "gripper", "mit_gains"),
    ),
    "tactile_gripper_v13": ComponentSpec(
        component_id="tactile_gripper_v13",
        category="end_effector",
        display_name=GRIPPERS["tactile_gripper_v13"].name,
        parent_link="gripper_end",
        urdf_template_key="urdf_rigid",
        finger_mass_kg=0.050,
        affects_calibrations=("gravity", "gripper", "mit_gains", "tactile", "handeye"),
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
        raise KeyError(f"Unknown component '{component_id}'. Available: {sorted(_BUILTIN_COMPONENTS)}")
    return _BUILTIN_COMPONENTS[component_id]


def list_components(category: str | None = None) -> list[ComponentSpec]:
    specs = list(_BUILTIN_COMPONENTS.values())
    if category:
        return [s for s in specs if s.category == category]
    return specs


# Legacy one-camera defaults. Physical compatibility is defined by MOUNTS.
WRIST_CAMERAS = {
    "gemini2_v1_mount": ("orbbec_gemini2", "Orbbec Gemini 2"),
    "gemini305_case_v3": ("orbbec_gemini305", "Orbbec Gemini 305"),
    "d435i_mount": ("realsense_d435i", "RealSense D435i"),
    "d405_mount_30deg": ("realsense_d405", "RealSense D405"),
}


CAD = Path(__file__).parent / "mounts"
# Nominal camera body mass (g) and width, height, depth (mm).
CAMERAS = {
    "orbbec_gemini2": ("Orbbec Gemini 2", 98, (90, 25, 30)),
    "orbbec_gemini305": ("Orbbec Gemini 305", 68, (42, 42, 23)),
    "realsense_d435i": ("RealSense D435i", 75, (90, 25, 25)),
    "realsense_d405": ("RealSense D405", 58, (42, 42, 23)),
}


@dataclass(frozen=True)
class Mount:
    name: str
    mesh: str
    drivers: tuple[str, ...]
    angle: int
    origin_mm: tuple[float, float, float]
    seat_mm: tuple[float, float, float]

    @property
    def cad(self):
        return json.loads((CAD / (self.mesh + ".json")).read_text())


WIDE = ("orbbec_gemini2", "realsense_d435i")
MOUNTS = {
    "gemini2_v1_mount": Mount(
        "D435 / Gemini 2 V1 · 15°", "D435_Gemini2_Mount_v1", WIDE, 15, (0.3, -0.21, 79.85), (0, 60.43, -12.9)
    ),
    "d435i_mount": Mount(
        "D435 / Gemini 2 新款 · 30°", "D435_Gemini2_Mount", WIDE, 30, (45.27, 0, 46.82), (0, 60.35, -12.56)
    ),
    "d405_mount_30deg": Mount(
        "D405 / Gemini 305 新款 · 30°",
        "D405_305_Mount",
        ("realsense_d405", "orbbec_gemini305"),
        30,
        (51.02, 0, 45.46),
        (0, 64.63, -2.21),
    ),
    "gemini305_case_v3": Mount(
        "Gemini 305 相机壳 3.0 · 0°", "Gemini305_case_v3", ("orbbec_gemini305",), 0, (66.4, 0, 53.9), (0, 0, 2)
    ),
}


def _mount_spec(key, mount):
    data = mount.cad
    mass = data["volume_cm3"] * 0.0011
    t = data["tensor_m2"]
    return ComponentSpec(
        key,
        "wrist_mount",
        mount.name,
        "link6",
        mount_xyz_m=tuple(v * 0.001 for v in mount.origin_mm),
        mount_rpy_rad=(0.0, 0.0, -pi / 2),
        mass_kg=mass,
        mesh_name=mount.mesh,
        com_xyz_m=tuple(data["com_m"]),
        diag_inertia=tuple(mass * t[i][i] for i in range(3)),
        products=tuple(mass * t[i][j] for i, j in ((0, 1), (0, 2), (1, 2))),
        rgba=(0.24, 0.38, 0.51, 1.0),
        affects_calibrations=("gravity", "mit_gains", "handeye"),
    )


_BUILTIN_COMPONENTS.update({k: _mount_spec(k, v) for k, v in MOUNTS.items()})
