"""ReBot Hub teleop plugin bundle (jog + v15 5-line armed multi-device teleop)."""

from __future__ import annotations

from rebot_core import PluginRegistry

from .hardware_drivers import TeleopHardwareRunner
from .jog_controller import (
    register_plugins as _register_jog_plugins,
    teleop_delta_jog,
    teleop_gripper_set,
    teleop_move_ready,
    teleop_safe_home,
)
from .multi_device import (
    MultiDeviceTeleopManager,
    TeleopDeviceState,
    TeleopDeviceType,
    get_active_teleop_runner,
    get_teleop_device_manager,
    register_multi_device_plugins,
    set_active_teleop_runner,
    teleop_device_arm,
    teleop_device_step,
)


from .palm_follow_v14 import (
    PalmFollowV14Service,
    get_active_palm_v14_service,
    register_palm_v14_plugins,
    set_active_palm_v14_service,
    visual_servo_palm_follow_v14,
)
from .tcp_pivot_controller import (
    TcpPivotIKSolver,
    TcpPivotPattern,
    plan_tcp_pivot_orbit,
    register_tcp_pivot_plugins,
    teleop_tcp_pivot_orbit,
)
from .teach_controller import (
    get_active_teach_manager,
    register_teach_plugins,
    set_active_teach_manager,
    teach_drag_session,
    teach_replay_path,
)
from .twin_teleop_v15 import (
    DigitalTwinTeleopV15Service,
    get_active_twin_v15_service,
    register_twin_v15_plugins,
    set_active_twin_v15_service,
    teleop_digital_twin_v15,
)


def register_plugins(registry: PluginRegistry) -> list[str]:
    return (
        _register_jog_plugins(registry)
        + register_multi_device_plugins(registry)
        + register_palm_v14_plugins(registry)
        + register_twin_v15_plugins(registry)
        + register_tcp_pivot_plugins(registry)
        + register_teach_plugins(registry)
    )


__all__ = [
    "DigitalTwinTeleopV15Service",
    "MultiDeviceTeleopManager",
    "PalmFollowV14Service",
    "TcpPivotIKSolver",
    "TcpPivotPattern",
    "TeleopDeviceState",
    "TeleopDeviceType",
    "TeleopHardwareRunner",
    "get_active_palm_v14_service",
    "get_active_teach_manager",
    "get_active_teleop_runner",
    "get_active_twin_v15_service",
    "get_teleop_device_manager",
    "plan_tcp_pivot_orbit",
    "register_multi_device_plugins",
    "register_palm_v14_plugins",
    "register_plugins",
    "register_tcp_pivot_plugins",
    "register_teach_plugins",
    "register_twin_v15_plugins",
    "set_active_palm_v14_service",
    "set_active_teach_manager",
    "set_active_teleop_runner",
    "set_active_twin_v15_service",
    "teach_drag_session",
    "teach_replay_path",
    "teleop_delta_jog",
    "teleop_device_arm",
    "teleop_device_step",
    "teleop_digital_twin_v15",
    "teleop_gripper_set",
    "teleop_move_ready",
    "teleop_safe_home",
    "teleop_tcp_pivot_orbit",
    "visual_servo_palm_follow_v14",
]
