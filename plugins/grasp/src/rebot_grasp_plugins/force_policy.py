"""Calibrated L1-L6 tactile ForcePolicyMapper (anti-ratchet fragility guard) & GraspMemoryStore."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rebot_contracts import ForceTier, GraspPrior, get_assets_root, v13
from rebot_core.vlm_service import VLMService

_prior_service = VLMService()


@dataclass(frozen=True)
class ForceTierSpec:
    tier: ForceTier
    level: int
    target_force_adc: float
    max_peak_taxel_adc: float
    max_hold_force_adc: float
    kp_scale: float
    max_torque_nm: float
    examples: str


FORCE_TIER_TABLE: dict[ForceTier, ForceTierSpec] = {
    ForceTier.L1_ULTRA_FRAGILE: ForceTierSpec(ForceTier.L1_ULTRA_FRAGILE, 1, 180.0, 110.0, 320.0, 0.60, 2.2, "strawberry, tofu"),
    ForceTier.L2_FRAGILE: ForceTierSpec(ForceTier.L2_FRAGILE, 2, 260.0, 140.0, 480.0, 0.70, 3.0, "empty paper cup, egg"),
    ForceTier.L3_SOFT: ForceTierSpec(ForceTier.L3_SOFT, 3, 770.0, 330.0, 1380.0, 0.85, 4.2, "banana, sponge, plush"),
    ForceTier.L4_STANDARD: ForceTierSpec(ForceTier.L4_STANDARD, 4, 1550.0, 520.0, 2790.0, 1.00, 5.5, "blocks, plastic bottle"),
    ForceTier.L5_HEAVY: ForceTierSpec(ForceTier.L5_HEAVY, 5, 3800.0, 880.0, 6840.0, 1.10, 6.8, "ceramic mug, half bottle"),
    ForceTier.L6_FIRM: ForceTierSpec(ForceTier.L6_FIRM, 6, 7500.0, 1200.0, 12000.0, 1.20, 8.0, "full bottle, metal tool"),
}

TIER_BY_LEVEL = {spec.level: spec for spec in FORCE_TIER_TABLE.values()}


def parse_force_tier(name: str) -> ForceTier:
    s = str(name or "L4_standard").strip().lower()
    for t in ForceTier:
        if s == t.value.lower() or s in t.value.lower():
            return t
    return ForceTier.L4_STANDARD


@dataclass
class GraspMemoryEntry:
    target_name: str
    object_key: str = ""
    material: str = "unknown"
    final_tier: str = ForceTier.L4_STANDARD.value
    final_force_adc: float = 1550.0
    slipped: bool = False
    overshoot_releases: int = 0
    success: bool = True
    timestamp: str = ""
    measured_stiffness_adc_per_mm: float | None = None
    measured_weight_n: float | None = None
    buckling_detected: bool = False
    firmness_score: float | None = None
    initial_tier: str = ""
    escalations: int = 0
    calibration_version: str = ""
    size_3d_m: list[float] | None = None
    failure_reason: str = ""


def _norm_key(name: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", str(name or "").strip().lower()).strip() or "object"


class GraspMemoryStore:
    """Persistent JSON tactile grasp experience store."""

    def __init__(self, path: Path | None = None, *, max_entries: int = 500) -> None:
        self.path = Path(path or (get_assets_root() / "calibrations" / "grasp_memory.json"))
        self.max_entries = max(10, int(max_entries))
        self._entries: list[GraspMemoryEntry] = []
        if self.path.is_file():
            self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                self._entries = [GraspMemoryEntry(**item) for item in raw if isinstance(item, dict)]
        except Exception:
            self._entries = []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps([asdict(e) for e in self._entries[-self.max_entries :]], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def record(self, entry: GraspMemoryEntry) -> GraspMemoryEntry:
        if not entry.timestamp:
            entry.timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        if not entry.object_key:
            entry.object_key = _norm_key(entry.target_name)
        self._entries.append(entry)
        self._entries = self._entries[-self.max_entries :]
        self._save()
        return entry

    def find_best_match(self, target_name: str, *, require_success: bool = True) -> GraspMemoryEntry | None:
        key = _norm_key(target_name)
        q_toks = set(key.split())
        best: GraspMemoryEntry | None = None
        best_score = 0.0
        for idx, e in enumerate(reversed(self._entries)):
            if require_success and not e.success:
                continue
            score = 0.0
            if e.object_key == key:
                score = 10.0
            else:
                e_toks = set(e.object_key.split())
                inter = len(q_toks & e_toks)
                if inter > 0:
                    score = 5.0 * inter / max(1, len(q_toks | e_toks))
                elif key in e.object_key or e.object_key in key:
                    score = 3.5
            if score > 0.0:
                score += max(0.0, 0.5 - 0.01 * idx)
                if score > best_score:
                    best_score = score
                    best = e
        return best

    def list_recent(self, limit: int = 12) -> list[dict[str, Any]]:
        return [asdict(e) for e in reversed(self._entries[-max(1, limit) :])]


@dataclass
class SynthesizedForcePlan:
    tier: ForceTier
    target_force_adc: float
    max_peak_taxel_adc: float
    max_hold_force_adc: float
    kp_scale: float
    max_torque_nm: float
    enable_micro_test_lift: bool
    test_lift_m: float = 0.02
    max_escalations: int = 2
    memory_applied: bool = False
    auto_probe: bool = False
    notes: list[str] = field(default_factory=list)


class ForcePolicyMapper:
    """Clamps VLM/operator/memory force proposals with fragility hard ceilings & bounded +1 anti-ratchet."""

    HARD_MAX_TARGET_FORCE = 8000.0
    HARD_MAX_PEAK_TAXEL = 1300.0
    HARD_MAX_TORQUE_NM = 8.0

    def __init__(self, *, v13: bool = False):
        self.v13 = v13

    def build_grasp_prior(self, label, size=None, *, explicit=None, memory=None, enabled=True, rgb=None):
        prior = (
            GraspPrior.model_validate(explicit)
            if explicit is not None
            else _prior_service.assess_physical_grasp(label, size, rgb, timeout_s=1.85 if enabled else 0)
        )
        if (
            memory
            and memory.calibration_version == v13.VERSION
            and memory.object_key == _norm_key(label)
            and size is not None
            and memory.size_3d_m
            and len(memory.size_3d_m) == len(size) == 3
            and all(abs(a - b) < max(0.005, 0.15 * b) for a, b in zip(size, memory.size_3d_m))
        ):
            if memory.buckling_detected:
                return prior.model_copy(update=dict(buckling_history=True, fragility=5))
            if (
                memory.success
                and memory.firmness_score is not None
                and 0 <= memory.firmness_score <= 1
                and explicit is None
            ):
                return prior.model_copy(
                    update=dict(firmness=0.35 * prior.firmness + 0.65 * memory.firmness_score)
                )
        return prior

    def synthesize(
        self,
        *,
        requested_tier: str | ForceTier,
        fragility_score: int = 3,  # 1=rigid .. 5=ultra_fragile
        surface_friction: str = "normal",  # grippy | normal | slippery
        explicit_user_override: bool = False,
        memory_match: GraspMemoryEntry | None = None,
    ) -> SynthesizedForcePlan:
        notes: list[str] = []
        raw_req = str(requested_tier.value if isinstance(requested_tier, ForceTier) else (requested_tier or "auto")).strip().lower()
        is_auto_req = raw_req == "auto"
        if is_auto_req:
            if fragility_score >= 5:
                tier = ForceTier.L1_ULTRA_FRAGILE
            elif fragility_score == 4:
                tier = ForceTier.L2_FRAGILE
            elif fragility_score == 3:
                tier = ForceTier.L4_STANDARD
            else:
                tier = ForceTier.L5_HEAVY
            notes.append(f"AUTO 刚度自适应探力（安全上限 {tier.value}）")
        else:
            tier = requested_tier if isinstance(requested_tier, ForceTier) else parse_force_tier(requested_tier)
        spec = FORCE_TIER_TABLE[tier]

        # 1. Hard fragility safety ceiling
        if fragility_score >= 5 and spec.level > 1:
            notes.append(f"Fragility=5 clamped {tier.value} -> L1_ultra_fragile")
            tier = ForceTier.L1_ULTRA_FRAGILE
            spec = FORCE_TIER_TABLE[tier]
        elif fragility_score == 4 and spec.level > 2:
            notes.append(f"Fragility=4 clamped {tier.value} -> L2_fragile")
            tier = ForceTier.L2_FRAGILE
            spec = FORCE_TIER_TABLE[tier]

        if self.v13:
            from rebot_contracts.v13 import LEVELS
            values = LEVELS[tier.value]
            target, peak, hold = values["effective"]
            if values["limited"]:
                notes.append("V13.1 已按 Hub 上限限制压力")
            if is_auto_req:
                return SynthesizedForcePlan(
                    tier, target, peak, hold, values["kp"], values["torque"],
                    enable_micro_test_lift=True, test_lift_m=0.02, max_escalations=3,
                    auto_probe=True, notes=notes,
                )
            return SynthesizedForcePlan(tier, target, peak, hold, values["kp"], values["torque"],
                                        False, max_escalations=0, auto_probe=False, notes=notes)

        # 2. Bounded +1 anti-ratchet memory bias (skipped when operator explicitly overrode force)
        memory_applied = False
        if not explicit_user_override and memory_match is not None and memory_match.success:
            mem_tier = parse_force_tier(memory_match.final_tier)
            mem_spec = FORCE_TIER_TABLE[mem_tier]
            max_mem_level = 3 if fragility_score >= 4 else (4 if fragility_score == 3 else 6)
            capped_level = min(mem_spec.level, spec.level + 1, max_mem_level)
            if memory_match.slipped and capped_level > spec.level and memory_match.overshoot_releases < 6:
                spec = TIER_BY_LEVEL[capped_level]
                tier = spec.tier
                memory_applied = True
                notes.append(f"Memory bounded +1 slip promotion -> {tier.value}")
            elif memory_match.overshoot_releases > 0 and mem_spec.level < spec.level:
                spec = mem_spec
                tier = spec.tier
                memory_applied = True
                notes.append(f"Memory overshoot softening -> {tier.value}")

        target_force = spec.target_force_adc
        if surface_friction == "slippery" and fragility_score <= 3:
            target_force *= 1.12
            notes.append("Slippery surface +12% force margin")

        target_force = round(min(self.HARD_MAX_TARGET_FORCE, max(80.0, target_force)), 1)
        peak_taxel = round(min(self.HARD_MAX_PEAK_TAXEL, spec.max_peak_taxel_adc), 1)
        max_hold = round(min(self.HARD_MAX_TARGET_FORCE * 1.6, max(spec.max_hold_force_adc, target_force * 1.8)), 1)
        max_tau = round(min(self.HARD_MAX_TORQUE_NM, spec.max_torque_nm), 2)

        enable_tl = bool(
            fragility_score >= 3
            or surface_friction == "slippery"
            or (memory_match is not None and memory_match.slipped)
        )
        max_esc = 1 if fragility_score >= 4 else 2

        return SynthesizedForcePlan(
            tier=tier,
            target_force_adc=target_force,
            max_peak_taxel_adc=peak_taxel,
            max_hold_force_adc=max_hold,
            kp_scale=spec.kp_scale,
            max_torque_nm=max_tau,
            enable_micro_test_lift=enable_tl,
            test_lift_m=0.02,
            max_escalations=max_esc,
            memory_applied=memory_applied,
            notes=notes,
        )
