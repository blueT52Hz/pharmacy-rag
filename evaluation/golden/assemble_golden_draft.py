"""Lệnh `assemble`: gộp câu sinh (drafts/knowledge.json) + câu viết tay thành hai file nháp YAML để duyệt.

File nháp: drafts/golden-v1.draft.yaml và drafts/holdout-v1.draft.yaml, xếp theo nhóm, mỗi mục phẳng (các trường
metadata ở cùng cấp cho dễ sửa), context dạng khối nhiều dòng. Mỗi (nhóm, phía) giữ đúng số câu theo kế hoạch,
phần dư đánh `spare: true` (đổi spare sang false và đánh true cho câu muốn bỏ là thay câu). Người duyệt sửa trực
tiếp trên file nháp; vì vậy file đã có thì không ghi đè khi không có `--force`.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

from evaluation.golden.golden_group_plan import DRAFTS_DIR, GOLDEN_VERSION, HANDWRITTEN_PATH, GroupPlan, GroupSpec
from evaluation.golden.synthesize_knowledge_goldens import read_knowledge

KNOWLEDGE_TOOL = "tim_kien_thuoc"
ID_PREFIX = {"golden": "g", "holdout": "h"}  # id nháp; freeze đánh lại id chính thức theo tiền tố này
_HEADER = """# Nháp {version} ({split}) - người dùng duyệt rồi chạy `golden_cli freeze`.
# Sửa trực tiếp: input, expected_output, key_facts, severity_if_wrong... Câu `spare: true` không vào bản đóng băng.
# Muốn thay một câu: đặt câu đó spare: true và một câu dự phòng cùng nhóm spare: false (số câu mỗi nhóm phải giữ nguyên).
"""


def draft_path(split: str) -> Path:
    version = GOLDEN_VERSION.split("-")[1]
    return DRAFTS_DIR / f"{'golden' if split == 'golden' else 'holdout'}-{version}.draft.yaml"


class _DraftDumper(yaml.SafeDumper):
    """Chuỗi nhiều dòng (context) in dạng khối `|` cho dễ đọc."""


_DraftDumper.add_representer(
    str, lambda d, s: d.represent_scalar("tag:yaml.org,2002:str", s, style="|" if "\n" in s else None))


def _from_knowledge(item: dict, severity: str) -> dict:
    return {
        "type": item["group"], "split": item["split"], "input": item["input"],
        "expected_output": item["expected_output"], "key_facts": item["key_facts"],
        "severity_if_wrong": severity, "answerable": True,
        "expected_tools": [{"name": KNOWLEDGE_TOOL}], "strict_args": [],
        "relevant": item["relevant"], "titles": item.get("titles", []),
        "mentions": [], "cart": [], "command": None, "history": [],
        "source": "synthesizer", "ctx_id": item["ctx_id"], "context": item["context"],
    }


def _from_handwritten(item: dict, knowledge: dict[str, dict]) -> dict:
    out = {k: v for k, v in item.items() if k not in ("key", "derived_from")}
    out.setdefault("context", [])
    out.setdefault("relevant", [])
    for key in ("mentions", "cart", "history", "strict_args", "key_facts"):
        out.setdefault(key, [])
    out.setdefault("command", None)
    out["source"] = "handwritten"
    base = item.get("derived_from")
    if base:  # câu không dấu: chép đáp án và căn cứ của câu kiến thức gốc
        if base not in knowledge:
            raise SystemExit(f"{item['key']}: derived_from '{base}' không có trong knowledge.json")
        src = knowledge[base]
        for key in ("expected_output", "context", "relevant", "key_facts"):
            if not out.get(key):
                out[key] = src[key]
        out.setdefault("expected_tools", [{"name": KNOWLEDGE_TOOL}])
        out.setdefault("answerable", True)
        out["source"] = f"derived:{base}"
    out["key"] = item["key"]
    return out


def quota_index(item: dict) -> int | None:
    """Chỉ số quota trong ctx_id dạng `<nhóm>-q<i>-<phía>-<nnn>`; câu viết tay (hoặc ctx_id sai kiểu) không có."""
    ctx_id = item.get("ctx_id")
    match = re.search(r"-q(\d+)-", ctx_id) if isinstance(ctx_id, str) else None
    return int(match.group(1)) if match else None


def _spare_flags(spec: GroupSpec, split: str, items: list[dict]) -> list[bool]:
    """Đánh dự phòng theo từng quota (nhóm nhiều quota như tra_cuu_muc giữ đúng số câu mỗi nguồn), không thì theo nhóm."""
    limits = ({qi: (q.golden if split == "golden" else q.holdout) for qi, q in enumerate(spec.quotas)}
              if spec.quotas else {None: spec.count(split)})
    used: dict[int | None, int] = {}
    flags = []
    for item in items:
        key = quota_index(item) if spec.quotas else None
        used[key] = used.get(key, 0) + 1
        flags.append(used[key] > limits.get(key, 0))
    return flags


def _shortages(spec: GroupSpec, split: str, items: list[dict]) -> list[str]:
    """Thiếu bao nhiêu câu, theo từng quota (nhóm nhiều nguồn như tra_cuu_muc) để biết cần sinh bù loại nào."""
    if not spec.quotas:
        have, need = len(items), spec.count(split)
        return [f"{spec.key} phía {split}: {have}/{need} câu"] if have < need else []
    out = []
    for qi, quota in enumerate(spec.quotas):
        have = sum(1 for i in items if quota_index(i) == qi)
        need = quota.golden if split == "golden" else quota.holdout
        if have < need:
            sources = "+".join(quota.doc_types) + (f" ({', '.join(quota.sections)})" if quota.sections else "")
            out.append(f"{spec.key} quota {qi} [{sources}] phía {split}: {have}/{need} câu "
                       f"-> synthesize --group {spec.key} --quota {qi} --extra {need - have} --split {split}")
    return out


def _load_handwritten() -> list[dict]:
    return [i for i in (yaml.safe_load(HANDWRITTEN_PATH.read_text(encoding="utf-8")) or []) if i]


def run_assemble(plan: GroupPlan, force: bool) -> None:
    paths = {split: draft_path(split) for split in ID_PREFIX}
    if any(p.exists() for p in paths.values()) and not force:
        raise SystemExit("Đã có file nháp (có thể đã được duyệt/sửa). Dùng --force để gộp lại từ đầu.")
    knowledge_list = read_knowledge()
    knowledge = {k["ctx_id"]: k for k in knowledge_list}
    items = [_from_knowledge(k, plan.group(k["group"]).severity) for k in knowledge_list]
    items += [_from_handwritten(h, knowledge) for h in _load_handwritten()]
    for split, path in paths.items():
        drafts, counter = [], 0
        for spec in plan.groups:
            mine = [i for i in items if i["type"] == spec.key and i["split"] == split]
            for line in _shortages(spec, split, mine):
                print(f"THIẾU {line}")
            for item, spare in zip(mine, _spare_flags(spec, split, mine)):
                counter += 1
                drafts.append({"id": f"{ID_PREFIX[split]}{counter:03d}", "spare": spare, **item})
        path.parent.mkdir(parents=True, exist_ok=True)
        body = yaml.dump(drafts, Dumper=_DraftDumper, allow_unicode=True, sort_keys=False, width=120)
        path.write_text(_HEADER.format(version=GOLDEN_VERSION, split=split) + body, encoding="utf-8", newline="\n")
        print(f"Đã ghi {path} ({sum(not d['spare'] for d in drafts)} câu + {sum(d['spare'] for d in drafts)} dự phòng)")
