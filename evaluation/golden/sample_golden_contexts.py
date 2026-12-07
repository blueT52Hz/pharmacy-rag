"""Lệnh `sample`: lấy chunk từ Qdrant eval làm context cho Synthesizer, ghi drafts/contexts.json.

Tái lập được: cùng corpus + cùng seed cho cùng thứ tự ứng viên. Mỗi (nhóm, quota, split) có một danh sách
ứng viên xếp cố định; lần đầu lấy n×(1+spare_ratio) ứng viên đầu, sinh bù (`extra`) lấy tiếp ứng viên chưa dùng.
`ctx_id` = vị trí trong danh sách đó nên không đổi giữa các lần chạy.

Golden và holdout không chung thuốc: mỗi thuốc (hoặc hoạt chất DDInter với tài liệu bệnh/thức ăn) được gán
một phía theo seed. Phải gọi `stack_env.apply_rag_env()` trước khi import module này.
"""
from __future__ import annotations

import json
import math
import random

from evaluation.golden.find_same_ingredient_drug_pairs import GOLDEN_ONLY_INGREDIENT, find_same_ingredient_pairs
from evaluation.golden.golden_group_plan import CONTEXTS_PATH, DRAFTS_DIR, SPLITS, GroupPlan, GroupSpec, Quota

MIN_CHUNK_CHARS = 200  # chunk quá ngắn (chỉ header) không đủ để đặt câu hỏi


def split_key(payload: dict) -> str:
    """Khóa chia phía golden/holdout và chống trùng (KHÔNG phải nhãn truy xuất): drug_id với tài liệu thuốc,
    `ddinter:<id>` với tài liệu DDInter bệnh/thức ăn (payload không có drug_id)."""
    if payload.get("drug_id"):
        return payload["drug_id"]
    ids = payload.get("ddinter_ids") or []
    return f"ddinter:{ids[0]}" if ids else f"doc:{payload['doc_id']}"


def _chunk(payload: dict) -> dict:
    # drug_id giữ đúng giá trị payload (None với tài liệu DDInter); doc_id là nhãn truy xuất luôn có.
    return {
        "chunk_id": payload["chunk_id"], "doc_id": payload["doc_id"], "doc_type": payload["doc_type"],
        "section": payload["section"], "drug_id": payload.get("drug_id"), "split_key": split_key(payload),
        "title": payload.get("title", ""), "text": payload["text"],
    }


def _scroll(client, alias: str, quota: Quota) -> list[dict]:
    """Mọi chunk của quota (lọc doc_type, section), bỏ chunk ngắn, sort theo chunk_id để thứ tự ổn định."""
    from qdrant_client import models

    must = [models.FieldCondition(key="doc_type", match=models.MatchAny(any=quota.doc_types))]
    if quota.sections:
        must.append(models.FieldCondition(key="section", match=models.MatchAny(any=quota.sections)))
    chunks, offset = [], None
    while True:
        points, offset = client.scroll(alias, scroll_filter=models.Filter(must=must), limit=512, offset=offset,
                                       with_payload=True, with_vectors=False)
        chunks += [_chunk(p.payload) for p in points if len(p.payload.get("text", "")) >= MIN_CHUNK_CHARS]
        if offset is None:
            return sorted(chunks, key=lambda c: c["chunk_id"])


def _split_of(key: str, plan: GroupPlan, golden_only: set[str]) -> str:
    if key in golden_only:
        return "golden"
    return "holdout" if random.Random(f"{plan.seed}:{key}").random() < plan.holdout_drug_ratio else "golden"


def _single_candidates(chunks: list[dict], rng: random.Random) -> list[list[dict]]:
    """Mỗi thuốc tối đa một chunk (chunk gặp đầu tiên sau khi xáo)."""
    rng.shuffle(chunks)
    seen, out = set(), []
    for chunk in chunks:
        if chunk["split_key"] not in seen:
            seen.add(chunk["split_key"])
            out.append([chunk])
    return out


def _pair_candidates(chunks: list[dict], groups: dict[str, list[str]], rng: random.Random) -> list[list[dict]]:
    """Cặp 2 thuốc cùng hoạt chất, cùng mục; mỗi thuốc vào tối đa một cặp. Cặp glipizid xếp đầu."""
    first: dict[tuple[str, str], dict] = {}  # (drug_id, section) -> chunk đầu của mục đó
    for chunk in sorted(chunks, key=lambda c: c["chunk_id"]):
        if chunk["drug_id"]:  # chỉ thuốc có drug_id mới ghép cặp theo hoạt chất
            first.setdefault((chunk["drug_id"], chunk["section"]), chunk)
    sections = sorted({c["section"] for c in chunks})
    pairs = []
    for ingredient, drug_ids in sorted(groups.items()):
        for section in sections:
            have = [d for d in drug_ids if (d, section) in first]
            pairs += [(ingredient, [first[(a, section)], first[(b, section)]]) for a, b in zip(have[::2], have[1::2])]
    rng.shuffle(pairs)
    pairs.sort(key=lambda p: GOLDEN_ONLY_INGREDIENT not in p[0])  # sort ổn định: glipizid lên đầu
    used, out = set(), []
    for _, pair in pairs:
        ids = {c["drug_id"] for c in pair}
        if not ids & used:
            used |= ids
            out.append(pair)
    return out


def ordered_candidates(plan: GroupPlan, spec: GroupSpec, client, alias: str,
                       groups: dict[str, list[str]], golden_only: set[str]) -> dict[tuple[int, str], list]:
    """{(chỉ số quota, split): [danh sách chunk của từng context]} theo thứ tự cố định."""
    result = {}
    for qi, quota in enumerate(spec.quotas):
        chunks = _scroll(client, alias, quota)
        for split in SPLITS:
            side = [c for c in chunks if _split_of(c["split_key"], plan, golden_only) == split]
            rng = random.Random(f"{plan.seed}-{spec.key}-{qi}-{split}")
            result[(qi, split)] = _pair_candidates(side, groups, rng) if spec.pair else _single_candidates(side, rng)
    return result


def _context(spec: GroupSpec, qi: int, split: str, index: int, chunks: list[dict]) -> dict:
    return {"ctx_id": f"{spec.key}-q{qi}-{split}-{index:03d}", "group": spec.key, "split": split, "chunks": chunks}


def sample_contexts(plan: GroupPlan, group: str | None = None, extra: int = 0,
                    existing: set[str] | None = None, split: str = "golden", quota: int | None = None) -> list[dict]:
    """Context mới. Không có `group`: lần lấy đầu cho mọi nhóm synthesizer. Có `group` + `extra`: lấy thêm
    `extra` context chưa có trong `existing` của nhóm đó ở phía `split`; có `quota` thì chỉ lấy từ quota đó
    (không thì xen kẽ giữa các quota theo vị trí)."""
    from rag.config import QDRANT_ALIAS
    from rag.corpus.qdrant_corpus_store import create_client

    client = create_client()
    groups = find_same_ingredient_pairs()
    golden_only = {d for ing, ids in groups.items() if GOLDEN_ONLY_INGREDIENT in ing for d in ids}
    specs = [plan.group(group)] if group else [g for g in plan.groups if g.source == "synthesizer"]
    out = []
    for spec in specs:
        candidates = ordered_candidates(plan, spec, client, alias=QDRANT_ALIAS, groups=groups, golden_only=golden_only)
        if group:
            pool = [_context(spec, qi, side, i, c) for (qi, side), lst in candidates.items()
                    if side == split and (quota is None or qi == quota) for i, c in enumerate(lst)]
            pool.sort(key=lambda ctx: (int(ctx["ctx_id"][-3:]), ctx["ctx_id"]))
            out += [ctx for ctx in pool if ctx["ctx_id"] not in (existing or set())][:extra]
            continue
        for (qi, split), lst in candidates.items():
            quota = spec.quotas[qi]
            need = math.ceil((quota.golden if split == "golden" else quota.holdout) * (1 + plan.spare_ratio))
            if len(lst) < need:
                print(f"{spec.key} quota {qi} phía {split}: chỉ có {len(lst)}/{need} context")
            out += [_context(spec, qi, split, i, c) for i, c in enumerate(lst[:need])]
    return out


def read_contexts() -> list[dict]:
    return json.loads(CONTEXTS_PATH.read_text(encoding="utf-8")) if CONTEXTS_PATH.exists() else []


def write_contexts(contexts: list[dict]) -> None:
    DRAFTS_DIR.mkdir(parents=True, exist_ok=True)
    CONTEXTS_PATH.write_text(json.dumps(contexts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def run_sample(plan: GroupPlan, force: bool) -> None:
    if CONTEXTS_PATH.exists() and not force:
        raise SystemExit(f"Đã có {CONTEXTS_PATH.name}. Dùng --force để lấy lại (sinh bù: synthesize --group G --extra N).")
    contexts = sample_contexts(plan)
    write_contexts(contexts)
    print(f"Đã ghi {len(contexts)} context vào {CONTEXTS_PATH}")
