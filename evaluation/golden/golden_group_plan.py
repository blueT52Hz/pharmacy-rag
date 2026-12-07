"""Đường dẫn và kế hoạch nhóm câu hỏi của golden dataset (đọc group_plan.yaml)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from evaluation.golden_dataset import GROUP_KEYS

GOLDEN_DIR = Path(__file__).resolve().parent
PLAN_PATH = GOLDEN_DIR / "group_plan.yaml"
DRAFTS_DIR = GOLDEN_DIR / "drafts"
CONTEXTS_PATH = DRAFTS_DIR / "contexts.json"
KNOWLEDGE_PATH = DRAFTS_DIR / "knowledge.json"
HANDWRITTEN_PATH = GOLDEN_DIR / "handwritten_goldens.yaml"
DATASETS_DIR = GOLDEN_DIR.parent / "datasets"
GOLDEN_VERSION = "golden-v1"
SPLITS = ("golden", "holdout")
EXPECTED_TOTALS = {"golden": 100, "holdout": 20}


@dataclass
class Quota:
    doc_types: list[str]
    sections: list[str]  # rỗng = mọi mục của doc_types
    golden: int
    holdout: int


@dataclass
class GroupSpec:
    key: str
    source: str  # "synthesizer" | "handwritten"
    golden: int
    holdout: int
    severity: str
    quotas: list[Quota] = field(default_factory=list)
    pair: bool = False  # context gồm 2 chunk của 2 thuốc cùng hoạt chất
    styling: dict[str, str] = field(default_factory=dict)

    def count(self, split: str) -> int:
        return self.golden if split == "golden" else self.holdout


@dataclass
class GroupPlan:
    seed: int
    synthesizer_model: str
    spare_ratio: float
    holdout_drug_ratio: float
    groups: list[GroupSpec]

    def group(self, key: str) -> GroupSpec:
        for spec in self.groups:
            if spec.key == key:
                return spec
        raise SystemExit(f"Không có nhóm '{key}' trong {PLAN_PATH.name}")


def _group(raw: dict) -> GroupSpec:
    quotas = [Quota(q["doc_types"], q.get("sections") or [], q["golden"], q["holdout"]) for q in raw.get("quotas") or []]
    golden = raw.get("golden", sum(q.golden for q in quotas))
    holdout = raw.get("holdout", sum(q.holdout for q in quotas))
    return GroupSpec(raw["key"], raw["source"], golden, holdout, raw["severity"], quotas,
                     bool(raw.get("pair")), dict(raw.get("styling") or {}))


def load_group_plan() -> GroupPlan:
    """Đọc và kiểm kế hoạch: đủ 8 nhóm đúng thứ tự, tổng câu khớp, quota khớp số câu nhóm."""
    raw = yaml.safe_load(PLAN_PATH.read_text(encoding="utf-8"))
    plan = GroupPlan(int(raw["seed"]), raw["synthesizer_model"], float(raw["spare_ratio"]),
                     float(raw["holdout_drug_ratio"]), [_group(g) for g in raw["groups"]])
    problems = []
    if tuple(g.key for g in plan.groups) != GROUP_KEYS:
        problems.append(f"nhóm phải đúng thứ tự {GROUP_KEYS}")
    for split, total in EXPECTED_TOTALS.items():
        actual = sum(g.count(split) for g in plan.groups)
        if actual != total:
            problems.append(f"tổng {split} = {actual}, cần {total}")
    for g in plan.groups:
        if g.source == "synthesizer" and not g.quotas:
            problems.append(f"{g.key}: nhóm synthesizer cần quotas")
        if g.quotas and (sum(q.golden for q in g.quotas), sum(q.holdout for q in g.quotas)) != (g.golden, g.holdout):
            problems.append(f"{g.key}: tổng quota khác số câu nhóm")
    if problems:
        raise SystemExit(f"{PLAN_PATH.name} không hợp lệ:\n  " + "\n  ".join(problems))
    return plan
