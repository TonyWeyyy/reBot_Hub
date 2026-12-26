"""Local, assembly-bound field commissioning. Never read approval from a graph or HTTP input."""

from __future__ import annotations

import json
from rebot_contracts.env_guard import get_assets_root


def field_ready(profile, task):
    robot = profile.primary_robot()
    record = get_assets_root() / "calibrations" / robot.robot_id / "v21_field_validation.json"
    try:
        entry = json.loads(record.read_text("utf-8"))[task]
        return bool(
            robot.assets.compiled_hash
            and entry["assembly"] == robot.assets.compiled_hash
            and entry["version"] == "2.1"
            and entry["supervised"] is True
            and entry["feedback_stop_verified"] is True
            and (task != "palm_handover" or entry["fixture_verified"] is True)
            and entry["report"].strip()
            and (task not in ("wipe", "place", "palm_handover") or entry["force_verified"] is True)
        )
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False
