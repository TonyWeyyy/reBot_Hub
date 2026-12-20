"""ReBot Hub perception plugin bundle (HSV 3D + Open-Vocab VLM 3D + ESKF + CBF obstacles)."""

from __future__ import annotations

from rebot_core import PluginRegistry

from .detector_3d import (
    detect_scene_objects,
    register_plugins as _register_base_plugins,
    track_6d_eskf,
    update_obstacle_field,
)
from .open_vocab_vlm import detect_open_vocab_3d, register_open_vocab_plugin


def register_plugins(registry: PluginRegistry) -> list[str]:
    return _register_base_plugins(registry) + register_open_vocab_plugin(registry)


__all__ = [
    "detect_open_vocab_3d",
    "detect_scene_objects",
    "register_open_vocab_plugin",
    "register_plugins",
    "track_6d_eskf",
    "update_obstacle_field",
]
