"""Unified camera drivers enforcing RGB uint8 + metric float32 depth_m at driver boundary."""

from .base import BaseCameraDriver, CapturedFrame, convert_raw_depth_to_meters
from .mock import MockCameraDriver
from .orbbec_gemini2 import Gemini2CameraDriver
from .orbbec_gemini305 import Gemini305CameraDriver
from .realsense import RealSenseCameraDriver
from .uvc import UVCCameraDriver

from rebot_contracts import CameraConfig


def create_camera_driver(cfg: CameraConfig, *, force_mock: bool = False) -> BaseCameraDriver:
    if force_mock or cfg.driver == "mock":
        return MockCameraDriver(cfg)
    if cfg.driver == "orbbec_gemini305":
        return Gemini305CameraDriver(cfg)
    if cfg.driver in ("orbbec_gemini2", "orbbec_gemini336"):
        return Gemini2CameraDriver(cfg)
    if cfg.driver in ("realsense_d405", "realsense_d435i"):
        return RealSenseCameraDriver(cfg)
    if cfg.driver == "uvc":
        return UVCCameraDriver(cfg)
    raise ValueError(f"Unsupported camera driver: {cfg.driver}")


__all__ = [
    "BaseCameraDriver",
    "CapturedFrame",
    "Gemini2CameraDriver",
    "Gemini305CameraDriver",
    "MockCameraDriver",
    "RealSenseCameraDriver",
    "UVCCameraDriver",
    "convert_raw_depth_to_meters",
    "create_camera_driver",
]
