"""Deterministic studio-lit mock RGB-D camera simulating Gemini 305 dynamic depth_scale and close range."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from rebot_contracts import CameraConfig

from .base import BaseCameraDriver, CapturedFrame, convert_raw_depth_to_meters


def _point_in_quad(x: np.ndarray, y: np.ndarray, pts: list[tuple[float, float]]) -> np.ndarray:
    """Vectorized pure-NumPy convex quad inclusion test (zero OpenCV dependency)."""
    inside = np.ones(x.shape, dtype=bool)
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        cross = (x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)
        inside &= cross >= 0.0
    return inside


def _build_studio_tabletop(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Render a porcelain daylight laboratory tabletop (RGB uint8 + metric depth_m float32).

    Pure NumPy (zero OpenCV dependency so .envs/rt stays strictly minimal):
    - Exact center pixel (h // 2, w // 2) lies on the tabletop at depth_m == 0.3500 m.
    - Background tabletop stays low-saturation neutral porcelain (HSV S < 18) so downstream
      color+depth segmentation cleanly detects the 3 sculpted 3D tabletop objects.
    """
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / max(1.0, float(w))
    v = yy / max(1.0, float(h))

    # 1. Soft porcelain architectural tabletop with gentle overhead studio spotlight
    spot = np.exp(-(((u - 0.50) / 0.58) ** 2 + ((v - 0.42) / 0.52) ** 2))
    base_luma = 222.0 + 24.0 * spot - 16.0 * np.abs(v - 0.48)
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    rgb[:, :, 0] = np.clip(base_luma - 5.0, 0, 255)   # R
    rgb[:, :, 1] = np.clip(base_luma - 1.0, 0, 255)   # G
    rgb[:, :, 2] = np.clip(base_luma + 6.0, 0, 255)   # B (cool porcelain tint, S <= 10)

    # Subtle architectural studio backdrop in top 16%
    wall_mask = v < 0.16
    wall_fade = np.clip((0.16 - v) / 0.16, 0.0, 1.0)
    rgb[:, :, 0] -= wall_fade * 14.0
    rgb[:, :, 1] -= wall_fade * 12.0
    rgb[:, :, 2] -= wall_fade * 7.0

    # Delicate perspective metric grid lines on the bench (pure NumPy anti-aliased)
    horizon_v = 0.16
    horizon_line = np.exp(-(((v - horizon_v) * h) / 0.9) ** 2) * 0.12
    grid_alpha = horizon_line.copy()
    table_area = v >= horizon_v
    for gi in range(1, 9):
        t = gi / 9.0
        gv = horizon_v + (1.0 - horizon_v) * (t ** 1.45)
        grid_alpha += np.exp(-(((v - gv) * h) / 0.85) ** 2) * 0.075
    tv = np.clip((v - horizon_v) / max(1e-4, 1.0 - horizon_v), 0.0, 1.0)
    for gx_frac in np.linspace(-0.35, 1.35, 11):
        top_u = 0.5 + (gx_frac - 0.5) * 0.48
        line_u = top_u + (gx_frac - top_u) * tv
        grid_alpha += np.where(table_area, np.exp(-(((u - line_u) * w) / 0.95) ** 2) * 0.068, 0.0)
    grid_alpha = np.clip(grid_alpha, 0.0, 0.16)
    rgb[:, :, 0] = rgb[:, :, 0] * (1.0 - grid_alpha) + 148.0 * grid_alpha
    rgb[:, :, 1] = rgb[:, :, 1] * (1.0 - grid_alpha) + 163.0 * grid_alpha
    rgb[:, :, 2] = rgb[:, :, 2] * (1.0 - grid_alpha) + 184.0 * grid_alpha

    # Metric tabletop depth plane: exact 0.3500 m at (h // 2, w // 2)
    cy = float(h // 2)
    depth_m = 0.35 + 0.24 * ((cy - yy) / max(1.0, float(h)))
    depth_m[wall_mask] = 0.50 + 0.08 * wall_fade[wall_mask]

    def paint_shadow(cx_f: float, cy_f: float, rx_f: float, ry_f: float, strength: float = 0.22) -> None:
        dist2 = ((u - cx_f) / rx_f) ** 2 + ((v - cy_f) / ry_f) ** 2
        sh = np.exp(-2.4 * dist2) * strength
        rgb[:, :, 0] *= 1.0 - sh
        rgb[:, :, 1] *= 1.0 - sh * 0.96
        rgb[:, :, 2] *= 1.0 - sh * 0.88

    # 2. Object #1: Sculpted Cobalt Ceramic Cup (left-center, well clear of center pixel)
    cup_cx, cup_top, cup_bot, cup_rx = 0.26, 0.34, 0.65, 0.068
    paint_shadow(cup_cx + 0.014, cup_bot + 0.016, cup_rx * 1.45, 0.044, 0.24)
    cup_body = (
        (np.abs(u - cup_cx) <= cup_rx)
        & (v >= cup_top)
        & (v <= cup_bot)
    ) | (
        (((u - cup_cx) / cup_rx) ** 2 + ((v - cup_bot) / 0.028) ** 2 <= 1.0)
        & (v >= cup_bot)
    )
    nx_cup = np.clip((u - cup_cx) / max(cup_rx, 1e-4), -1.0, 1.0)
    nz_cup = np.sqrt(np.clip(1.0 - nx_cup ** 2, 0.0, 1.0))
    diff_cup = 0.48 + 0.52 * np.clip(-0.42 * nx_cup + 0.90 * nz_cup, 0.0, 1.0)
    spec_cup = np.exp(-((nx_cup + 0.34) / 0.16) ** 2) * 0.42
    rgb[cup_body, 0] = np.clip(38.0 * diff_cup[cup_body] + 165.0 * spec_cup[cup_body], 0, 255)
    rgb[cup_body, 1] = np.clip(96.0 * diff_cup[cup_body] + 175.0 * spec_cup[cup_body], 0, 255)
    rgb[cup_body, 2] = np.clip(218.0 * diff_cup[cup_body] + 115.0 * spec_cup[cup_body], 0, 255)
    rim_outer = ((u - cup_cx) / cup_rx) ** 2 + ((v - cup_top) / 0.027) ** 2 <= 1.0
    rim_inner = ((u - cup_cx) / (cup_rx * 0.84)) ** 2 + ((v - cup_top) / 0.019) ** 2 <= 1.0
    rgb[rim_outer, 0] = 108.0
    rgb[rim_outer, 1] = 152.0
    rgb[rim_outer, 2] = 236.0
    rgb[rim_inner, 0] = 24.0
    rgb[rim_inner, 1] = 54.0
    rgb[rim_inner, 2] = 132.0
    cup_all = cup_body | rim_outer
    depth_m[cup_all] = 0.255 - 0.032 * nz_cup[cup_all]

    # 3. Object #2: Terracotta Matte Calibration Cube (center-right-foreground, pure NumPy)
    blk_cx, blk_cy = 0.62, 0.62
    bw_f, bh_f = 0.052, 0.072
    paint_shadow(blk_cx + 0.015, blk_cy + 0.072, 0.078, 0.034, 0.22)
    top_q = _point_in_quad(
        u,
        v,
        [
            (blk_cx, blk_cy - bh_f),
            (blk_cx + bw_f, blk_cy - bh_f * 0.55),
            (blk_cx, blk_cy - bh_f * 0.10),
            (blk_cx - bw_f, blk_cy - bh_f * 0.55),
        ],
    )
    left_q = _point_in_quad(
        u,
        v,
        [
            (blk_cx - bw_f, blk_cy - bh_f * 0.55),
            (blk_cx, blk_cy - bh_f * 0.10),
            (blk_cx, blk_cy + bh_f * 0.85),
            (blk_cx - bw_f, blk_cy + bh_f * 0.40),
        ],
    )
    right_q = _point_in_quad(
        u,
        v,
        [
            (blk_cx, blk_cy - bh_f * 0.10),
            (blk_cx + bw_f, blk_cy - bh_f * 0.55),
            (blk_cx + bw_f, blk_cy + bh_f * 0.40),
            (blk_cx, blk_cy + bh_f * 0.85),
        ],
    )
    rgb[top_q] = (226.0, 98.0, 76.0)
    rgb[left_q] = (194.0, 64.0, 48.0)
    rgb[right_q] = (152.0, 46.0, 36.0)
    blk_bool = top_q | left_q | right_q
    depth_m[blk_bool] = 0.275 + 0.018 * (u[blk_bool] - blk_cx) / max(bw_f, 1e-4)

    # 4. Object #3: Frosted Emerald Lab Bottle (right-back)
    bot_cx, bot_top, bot_bot, bot_rx = 0.78, 0.30, 0.58, 0.048
    paint_shadow(bot_cx + 0.012, bot_bot + 0.014, bot_rx * 1.45, 0.036, 0.22)
    bot_body = (
        (np.abs(u - bot_cx) <= bot_rx)
        & (v >= bot_top + 0.055)
        & (v <= bot_bot)
    ) | (
        (((u - bot_cx) / bot_rx) ** 2 + ((v - bot_bot) / 0.022) ** 2 <= 1.0)
        & (v >= bot_bot)
    )
    bot_shoulder = (
        (((u - bot_cx) / bot_rx) ** 2 + ((v - (bot_top + 0.055)) / 0.052) ** 2 <= 1.0)
        & (v <= bot_top + 0.055)
    )
    bot_neck = (np.abs(u - bot_cx) <= bot_rx * 0.42) & (v >= bot_top - 0.035) & (v <= bot_top + 0.018)
    bot_mask = bot_body | bot_shoulder
    nx_bot = np.clip((u - bot_cx) / max(bot_rx, 1e-4), -1.0, 1.0)
    nz_bot = np.sqrt(np.clip(1.0 - nx_bot ** 2, 0.0, 1.0))
    diff_bot = 0.46 + 0.54 * np.clip(-0.40 * nx_bot + 0.91 * nz_bot, 0.0, 1.0)
    spec_bot = np.exp(-((nx_bot + 0.32) / 0.14) ** 2) * 0.48
    rgb[bot_mask, 0] = np.clip(32.0 * diff_bot[bot_mask] + 150.0 * spec_bot[bot_mask], 0, 255)
    rgb[bot_mask, 1] = np.clip(154.0 * diff_bot[bot_mask] + 165.0 * spec_bot[bot_mask], 0, 255)
    rgb[bot_mask, 2] = np.clip(122.0 * diff_bot[bot_mask] + 145.0 * spec_bot[bot_mask], 0, 255)
    rgb[bot_neck, 0] = 66.0
    rgb[bot_neck, 1] = 128.0
    rgb[bot_neck, 2] = 112.0
    depth_m[bot_mask | bot_neck] = 0.315 - 0.026 * nz_bot[bot_mask | bot_neck]

    # Enforce exact 0.3500 m at dead-center pixel for deterministic calibration tests
    depth_m[h // 2, w // 2] = 0.35
    return np.clip(rgb, 0, 255).astype(np.uint8), depth_m.astype(np.float32)


class MockCameraDriver(BaseCameraDriver):
    """Generates studio-lit synthetic RGB + metric depth_m frames with configurable raw depth scale."""

    def __init__(self, cfg: CameraConfig, simulated_scale_mm: float = 0.2) -> None:
        self.cfg = cfg
        self.simulated_scale_m = float(simulated_scale_mm) * 1e-3
        self._opened = False
        self._seq = 0
        self._base_rgb: np.ndarray | None = None
        self._base_depth_m: np.ndarray | None = None

    def hardware_info(self) -> dict[str, Any]:
        has_depth = self.cfg.driver != "uvc"
        return {
            "detected_model": "模拟深度相机 (Mock RGB-D)" if has_depth else "模拟彩色相机 (Mock RGB)",
            "detected_driver": "mock",
            "has_depth": has_depth,
            "is_mock": True,
        }

    def open(self) -> None:
        self._opened = True
        h, w = self.cfg.height, self.cfg.width
        rgb, depth_m = _build_studio_tabletop(w, h)
        self._base_rgb = rgb
        if self.cfg.driver != "uvc":
            raw = np.round(depth_m / self.simulated_scale_m).astype(np.uint16)
            raw[0:4, 0:4] = 0  # invalid dead zone
            self._base_depth_m = convert_raw_depth_to_meters(
                raw,
                self.simulated_scale_m,
                valid_min_m=self.cfg.depth_valid_range_m[0],
                valid_max_m=self.cfg.depth_valid_range_m[1],
            )
        else:
            self._base_depth_m = None

    def read_frame(self) -> CapturedFrame | None:
        if not self._opened:
            return None
        if self._base_rgb is None:
            self.open()
        assert self._base_rgb is not None
        self._seq += 1
        h, w = self.cfg.height, self.cfg.width

        # Subtle living studio exposure breathing (±1.5 luma) — zero flicker, crisp telemetry
        shift = int(round(1.5 * math.sin(self._seq * 0.08)))
        if shift != 0:
            rgb = np.clip(self._base_rgb.astype(np.int16) + shift, 0, 255).astype(np.uint8)
        else:
            rgb = self._base_rgb.copy()

        depth_m = self._base_depth_m.copy() if self._base_depth_m is not None else None

        return CapturedFrame(
            rgb=rgb,
            depth_m=depth_m,
            fx=float(w) * 0.72,
            fy=float(w) * 0.72,
            cx=float(w) * 0.5,
            cy=float(h) * 0.5,
            monotonic_ns=time.monotonic_ns(),
            depth_scale_m_per_unit=self.simulated_scale_m,
        )

    def close(self) -> None:
        self._opened = False
        self._base_rgb = None
        self._base_depth_m = None
