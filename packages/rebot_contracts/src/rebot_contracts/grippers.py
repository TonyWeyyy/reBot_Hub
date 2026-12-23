"""B601 interchangeable jaws. Shared by the Hub and the dependency-light RT process."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Gripper:
    name: str
    pads: str = "none"
    sensor: str | None = None

    @property
    def tactile(self) -> bool:
        return self.sensor is not None


GRIPPERS = {
    "rigid_gripper_official": Gripper("硬爪"),
    "soft_gripper_tpu": Gripper("软爪"),
    "tactile_gripper_v13": Gripper("自研触觉夹爪", "sen0705_tactile_pads", "sen0705_dual_4x8"),
}


def sync_gripper(profile):
    asm = profile.assembly
    jaw = GRIPPERS[asm.end_effector]
    asm.tactile_pads = jaw.pads
    if profile.robots:
        robot = profile.primary_robot()
        ee = robot.end_effector
        ee.type = "parallel_gripper_tactile" if jaw.tactile else "parallel_gripper"
        ee.tactile_sensor = jaw.sensor
        if not jaw.tactile:
            robot.calibration_status.tactile_stale = False
    return jaw


TACTILE_ONLY_SKILLS: frozenset[str] = frozenset({
    "auto_tactile_zero_calib",
    "fragile_gentle_pick_place",
    "pick_and_place_tactile",
})


def skill_available(profile, skill):
    return skill not in TACTILE_ONLY_SKILLS or GRIPPERS[profile.assembly.end_effector].tactile


def gripper_capabilities(profile) -> dict:
    """Return canonical gripper capabilities shared by API, UI, plugins, and Agent."""
    ee_id = profile.assembly.end_effector
    jaw = GRIPPERS[ee_id]
    return {
        "end_effector": ee_id,
        "name": jaw.name,
        "tactile": jaw.tactile,
        "pads": jaw.pads,
        "sensor": jaw.sensor,
        "supports_finger_mass_override": ee_id == "tactile_gripper_v13",
        "disabled_skills": [] if jaw.tactile else sorted(TACTILE_ONLY_SKILLS),
    }
