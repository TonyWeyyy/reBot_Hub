"""Persistent configuration & rule engine for standalone Multi-Object Tabletop Sorting."""

from __future__ import annotations

import copy
import json
import math
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any


def default_sorting_config_path() -> Path:
    return Path("~/.config/rebot_hub/sorting_config.json").expanduser()


def _clamp_pos_m(raw: Any) -> list[float] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        return None
    vals = [float(v) for v in raw]
    if not all(math.isfinite(v) for v in vals):
        return None
    return [
        round(max(0.10, min(0.48, vals[0])), 4),
        round(max(-0.38, min(0.42, vals[1])), 4),
        round(max(0.03, min(0.28, vals[2])), 4),
    ]


_COLOR_WORDS = {
    "红": "red", "红色": "red", "red": "red",
    "蓝": "blue", "蓝色": "blue", "blue": "blue",
    "绿": "green", "绿色": "green", "green": "green",
    "黄": "yellow", "黄色": "yellow", "yellow": "yellow",
}

_LABEL_WORDS = {
    "杯": "cup", "杯子": "cup", "水杯": "cup", "纸杯": "cup", "cup": "cup", "mug": "mug",
    "瓶": "bottle", "水瓶": "bottle", "瓶子": "bottle", "bottle": "bottle",
    "方块": "block", "积木": "block", "木块": "block", "cube": "cube", "block": "block",
    "盒": "box", "盒子": "box", "box": "box",
    "罐": "can", "易拉罐": "can", "can": "can",
    "易碎": "fragile", "易碎物": "fragile", "脆": "fragile", "fragile": "fragile",
}


class SortingConfigStore:
    """Thread-safe store for sorting target zones (vision containers & taught zones) and rules."""

    def __init__(self, config_path: Path | str | None = None) -> None:
        self._path = Path(config_path).expanduser() if config_path else default_sorting_config_path()
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {
            "rule_mode": "auto_smart",  # auto_smart | by_category | by_color | by_fragility | custom
            "max_retries_per_item": 1,
            "rescan_each_cycle": True,
            "compliant_fragile_place": True,
            "zones": [
                {
                    "zone_id": "green_tray",
                    "name": "绿色托盘（视觉容器）",
                    "kind": "vision_container",
                    "label_match": "tray",
                    "pos_m": [0.24, -0.14, 0.055],
                    "q_rad": None,
                    "rim_clearance_m": 0.09,
                    "compliant_place": False,
                },
                {
                    "zone_id": "left_zone",
                    "name": "左侧收纳区",
                    "kind": "taught_zone",
                    "label_match": "",
                    "pos_m": [0.24, 0.16, 0.055],
                    "q_rad": None,
                    "rim_clearance_m": 0.10,
                    "compliant_place": False,
                },
                {
                    "zone_id": "fragile_zone",
                    "name": "易碎轻放区",
                    "kind": "taught_zone",
                    "label_match": "",
                    "pos_m": [0.22, 0.13, 0.050],
                    "q_rad": None,
                    "rim_clearance_m": 0.10,
                    "compliant_place": True,
                },
            ],
            "rules": [
                {
                    "rule_id": "r_fragile",
                    "match_type": "fragility",
                    "match_value": "L2_fragile",
                    "target_zone_id": "fragile_zone",
                    "force_tier": "L2_fragile",
                    "priority": 20,
                },
                {
                    "rule_id": "r_cup",
                    "match_type": "label",
                    "match_value": "cup",
                    "target_zone_id": "left_zone",
                    "force_tier": "L2_fragile",
                    "priority": 15,
                },
                {
                    "rule_id": "r_block",
                    "match_type": "label",
                    "match_value": "block",
                    "target_zone_id": "green_tray",
                    "force_tier": "L4_standard",
                    "priority": 10,
                },
                {
                    "rule_id": "r_default",
                    "match_type": "any",
                    "match_value": "*",
                    "target_zone_id": "green_tray",
                    "force_tier": None,
                    "priority": 0,
                },
            ],
            "updated_at": time.time(),
        }
        self._load()

    @property
    def config_path(self) -> Path:
        return self._path

    def _load(self) -> None:
        with self._lock:
            if not self._path.is_file():
                return
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    return
                for k in ("rule_mode", "max_retries_per_item", "rescan_each_cycle", "compliant_fragile_place", "zones", "rules"):
                    if k in raw and raw[k] is not None:
                        self._data[k] = raw[k]
            except Exception:
                pass

    def _save_unlocked(self) -> None:
        self._data["updated_at"] = time.time()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self._path)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data)

    def update_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if patch.get("rule_mode") in ("auto_smart", "by_category", "by_color", "by_fragility", "custom"):
                self._data["rule_mode"] = str(patch["rule_mode"])
            if patch.get("max_retries_per_item") is not None:
                self._data["max_retries_per_item"] = max(0, min(3, int(patch["max_retries_per_item"])))
            if patch.get("rescan_each_cycle") is not None:
                self._data["rescan_each_cycle"] = bool(patch["rescan_each_cycle"])
            if patch.get("compliant_fragile_place") is not None:
                self._data["compliant_fragile_place"] = bool(patch["compliant_fragile_place"])
            self._save_unlocked()
            return self.snapshot()

    def upsert_zone(self, zone: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            zid = str(zone.get("zone_id") or f"zone_{uuid.uuid4().hex[:5]}").strip()
            name = str(zone.get("name") or zid).strip()[:28]
            kind = "vision_container" if str(zone.get("kind")) == "vision_container" else "taught_zone"
            q_raw = zone.get("q_rad")
            q_ok = [round(float(v), 5) for v in q_raw] if isinstance(q_raw, list) and len(q_raw) == 6 else None
            clean = {
                "zone_id": zid,
                "name": name,
                "kind": kind,
                "label_match": str(zone.get("label_match") or "").strip().lower(),
                "pos_m": _clamp_pos_m(zone.get("pos_m")) or [0.24, 0.14, 0.055],
                "q_rad": q_ok,
                "rim_clearance_m": round(max(0.05, min(0.18, float(zone.get("rim_clearance_m", 0.095)))), 3),
                "compliant_place": bool(zone.get("compliant_place", False)),
            }
            zones = [z for z in (self._data.get("zones") or []) if z.get("zone_id") != zid]
            zones.append(clean)
            self._data["zones"] = zones
            self._save_unlocked()
            return self.snapshot()

    def delete_zone(self, zone_id: str) -> dict[str, Any]:
        with self._lock:
            self._data["zones"] = [z for z in (self._data.get("zones") or []) if z.get("zone_id") != zone_id]
            self._data["rules"] = [r for r in (self._data.get("rules") or []) if r.get("target_zone_id") != zone_id]
            self._save_unlocked()
            return self.snapshot()

    def set_rules(self, rules: list[dict[str, Any]], *, rule_mode: str | None = None) -> dict[str, Any]:
        with self._lock:
            valid_zones = {z["zone_id"] for z in self._data.get("zones") or []}
            cleaned: list[dict[str, Any]] = []
            for idx, r in enumerate(rules):
                if not isinstance(r, dict):
                    continue
                tz = str(r.get("target_zone_id") or "")
                if tz not in valid_zones:
                    continue
                mt = str(r.get("match_type") or "any")
                if mt not in ("label", "color", "fragility", "any"):
                    mt = "any"
                cleaned.append(
                    {
                        "rule_id": str(r.get("rule_id") or f"r_{idx}_{uuid.uuid4().hex[:4]}"),
                        "match_type": mt,
                        "match_value": str(r.get("match_value") or "*").strip().lower(),
                        "target_zone_id": tz,
                        "force_tier": str(r["force_tier"]) if r.get("force_tier") else None,
                        "priority": int(r.get("priority", 10)),
                    }
                )
            self._data["rules"] = cleaned
            if rule_mode in ("auto_smart", "by_category", "by_color", "by_fragility", "custom"):
                self._data["rule_mode"] = rule_mode
            self._save_unlocked()
            return self.snapshot()

    def parse_nl_rules(self, instruction: str) -> list[dict[str, Any]]:
        """Parse concise Chinese/English sorting rules against configured zones."""
        text = str(instruction or "").strip()
        if not text:
            return []
        zones = list(self._data.get("zones") or [])
        if not zones:
            return []

        def _match_zone(clause: str) -> dict[str, Any] | None:
            low = clause.lower()
            for z in zones:
                if z["zone_id"].lower() in low or z["name"].lower() in low:
                    return z
            for z in zones:
                if z.get("label_match") and z["label_match"].lower() in low:
                    return z
            if any(k in low for k in ("托盘", "盘", "tray", "box", "容器")):
                return next((z for z in zones if z["kind"] == "vision_container"), zones[0])
            if any(k in low for k in ("易碎", "轻放", "fragile")):
                return next((z for z in zones if z.get("compliant_place") or "fragile" in z["zone_id"]), zones[-1])
            if any(k in low for k in ("左", "left")):
                return next((z for z in zones if "left" in z["zone_id"] or "左" in z["name"]), zones[0])
            if any(k in low for k in ("右", "right")):
                return next((z for z in zones if "right" in z["zone_id"] or "右" in z["name"] or z["kind"] == "vision_container"), zones[0])
            return None

        clauses = [c.strip() for c in re.split(r"[，,；;。、\n]+|然后|并且|以及", text) if c.strip()]
        parsed: list[dict[str, Any]] = []
        for idx, clause in enumerate(clauses):
            m = re.search(r"(.+?)(?:放进|放入|放到|放置到|归位到|分到|放)(.+)", clause, re.IGNORECASE)
            if not m:
                m = re.search(r"\bput\s+(.+?)\s+(?:in|into|to)\s+(.+)", clause, re.IGNORECASE)
            if not m:
                continue
            src, dst = m.group(1).strip(), m.group(2).strip()
            zone = _match_zone(dst)
            if zone is None:
                continue
            src_low = src.lower()
            matched_color = next((v for k, v in _COLOR_WORDS.items() if k in src_low), None)
            matched_label = next((v for k, v in _LABEL_WORDS.items() if k in src_low), None)
            if matched_label == "fragile":
                parsed.append(
                    {
                        "rule_id": f"nl_{idx}_{uuid.uuid4().hex[:4]}",
                        "match_type": "fragility",
                        "match_value": "L2_fragile",
                        "target_zone_id": zone["zone_id"],
                        "force_tier": "L2_fragile",
                        "priority": 30,
                    }
                )
            elif matched_label:
                parsed.append(
                    {
                        "rule_id": f"nl_{idx}_{uuid.uuid4().hex[:4]}",
                        "match_type": "label",
                        "match_value": matched_label,
                        "target_zone_id": zone["zone_id"],
                        "force_tier": "L2_fragile" if matched_label in ("cup", "mug") else None,
                        "priority": 25,
                    }
                )
            elif matched_color:
                parsed.append(
                    {
                        "rule_id": f"nl_{idx}_{uuid.uuid4().hex[:4]}",
                        "match_type": "color",
                        "match_value": matched_color,
                        "target_zone_id": zone["zone_id"],
                        "force_tier": None,
                        "priority": 22,
                    }
                )
        return parsed
