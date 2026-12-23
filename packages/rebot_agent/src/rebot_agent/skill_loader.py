"""Progressive-disclosure SkillLoader for skills/*/SKILL.md + workflow.yaml + Save-as-Skill."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from rebot_contracts import HybridTaskGraphSpec, get_hub_root


@dataclass
class SkillSummary:
    name: str
    title: str
    description: str
    category: str = "通用"
    triggers: list[str] = field(default_factory=list)
    risk_tier: str = "L2_REAL_MOTION"
    skill_dir: Path = field(default_factory=Path)
    has_workflow: bool = False


def _parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", text, flags=re.DOTALL)
    if not m:
        return {}, text
    meta = yaml.safe_load(m.group(1)) or {}
    return (meta if isinstance(meta, dict) else {}), m.group(2)


class SkillLoader:
    """Discovers skills progressively (summaries first; loads full workflow.yaml on demand)."""

    def __init__(self, skills_dir: Path | None = None) -> None:
        self.skills_dir = Path(skills_dir or (get_hub_root() / "skills"))
        self.skills_dir.mkdir(parents=True, exist_ok=True)

    def list_skills(self) -> list[SkillSummary]:
        out: list[SkillSummary] = []
        for md in sorted(self.skills_dir.glob("*/SKILL.md")):
            meta, _ = _parse_frontmatter(md.read_text(encoding="utf-8"))
            name = str(meta.get("name") or md.parent.name)
            out.append(
                SkillSummary(
                    name=name,
                    title=str(meta.get("title") or name),
                    description=str(meta.get("description") or ""),
                    category=str(meta.get("category") or "通用"),
                    triggers=[str(t).lower() for t in (meta.get("triggers") or [])],
                    risk_tier=str(meta.get("risk_tier") or "L2_REAL_MOTION"),
                    skill_dir=md.parent,
                    has_workflow=(md.parent / "workflow.yaml").is_file(),
                )
            )
        return out

    _NEGATION_OR_QUESTION_MARKERS = (
        "不要",
        "别",
        "不用",
        "不能",
        "禁止",
        "为什么",
        "怎么",
        "如何",
        "什么是",
        "是不是",
        "吗",
        "？",
        "?",
        "介绍",
        "解释",
        "说明",
        "don't",
        "do not",
        "never",
        "what is",
        "how to",
        "why ",
    )

    def match_habit_skill(self, instruction: str) -> SkillSummary | None:
        """Fast Habit-tier matcher returning the highest-specificity skill if clearly triggered."""
        low = instruction.strip().lower()
        if not low:
            return None
        is_neg_or_q = any(m in low for m in self._NEGATION_OR_QUESTION_MARKERS)
        best: SkillSummary | None = None
        best_score = 0
        for sk in self.list_skills():
            exact_name = sk.name.lower() in low
            if is_neg_or_q and not exact_name:
                # Never auto-launch a physical motion skill on a question or negated sentence
                continue
            # Longer multi-character action triggers outrank generic short triggers; ignore stray 1-char triggers
            score = sum(
                len(trig)
                for trig in sk.triggers
                if trig and (len(trig) >= 2 or low == trig) and trig in low
            )
            if exact_name:
                score += max(6, len(sk.name))
            if score > best_score:
                best_score = score
                best = sk
        return best if best_score >= 2 else None

    def load_workflow(self, skill_name: str) -> HybridTaskGraphSpec:
        wf_path = self.skills_dir / skill_name / "workflow.yaml"
        if not wf_path.is_file():
            raise FileNotFoundError(f"Skill workflow not found: {wf_path}")
        raw = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        return HybridTaskGraphSpec.model_validate(raw)

    def load_markdown(self, skill_name: str) -> str:
        md_path = self.skills_dir / skill_name / "SKILL.md"
        return md_path.read_text(encoding="utf-8") if md_path.is_file() else ""

    def save_graph_as_skill(
        self,
        graph: HybridTaskGraphSpec,
        *,
        name: str,
        title: str = "",
        description: str = "",
        category: str = "自定义组合",
        risk_tier: str = "L2_REAL_MOTION",
        triggers: list[str] | None = None,
    ) -> SkillSummary:
        clean_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
        if not clean_name:
            raise ValueError("Skill name must contain alphanumeric characters")
        target_dir = self.skills_dir / clean_name
        target_dir.mkdir(parents=True, exist_ok=True)

        wf_data = graph.model_dump(mode="json")
        wf_data["graph_id"] = f"skill_{clean_name}"
        (target_dir / "workflow.yaml").write_text(
            yaml.safe_dump(wf_data, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        cat_clean = (category or "自定义组合").strip()
        risk_clean = (risk_tier or "L2_REAL_MOTION").strip()
        front = {
            "name": clean_name,
            "title": title or clean_name,
            "category": cat_clean,
            "description": description or f"Saved HybridTaskGraph skill ({len(graph.nodes)} nodes)",
            "triggers": triggers or [clean_name],
            "risk_tier": risk_clean,
        }
        md_text = (
            "---\n"
            + yaml.safe_dump(front, sort_keys=False, allow_unicode=True).strip()
            + "\n---\n\n# "
            + front["title"]
            + "\n\n"
            + front["description"]
            + "\n"
        )
        (target_dir / "SKILL.md").write_text(md_text, encoding="utf-8")
        return SkillSummary(
            name=clean_name,
            title=front["title"],
            description=front["description"],
            category=cat_clean,
            triggers=[str(t).lower() for t in front["triggers"]],
            risk_tier=risk_clean,
            skill_dir=target_dir,
            has_workflow=True,
        )
