"""Commissioned limits. Force targets are read after calibration reloads."""
from . import v13

PALM_SPEEDS = {"slow": 150.0, "medium": 300.0, "fast": 450.0}
PALM_FREEZE_RAD_S = 1.20
PREDICTION_DISPLAY_S = 0.30
TIER_NAMES = ("极轻", "易碎", "软体", "标准", "偏重", "强力")


def parameters():
    return {
        "target_adc": {key: int(row["effective"][0]) for key, row in v13.LEVELS.items()},
        "palm_speed_deg_s": PALM_SPEEDS,
        "palm_freeze_rad_s": PALM_FREEZE_RAD_S,
        "prediction_display_ms": round(PREDICTION_DISPLAY_S * 1000),
    }


def tier_options():
    return [{"value": key, "label": f"L{i+1} {TIER_NAMES[i]} ({value} ADC)"}
            for i, (key, value) in enumerate(parameters()["target_adc"].items())] + [
        {"value": "auto", "label": "无级力控 (AUTO)"}]
