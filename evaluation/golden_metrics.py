"""Chỉ số dùng nhãn của golden (relevant, key_facts, severity_if_wrong) và mẫu số của từng phép đo.

Hàm thuần: judge được truyền vào (`score_fn`) nên module không tự gọi mạng.
"""
from __future__ import annotations

from typing import Callable

from evaluation.metrics import REFUSAL_PHRASE

ScoreFn = Callable[[list[dict]], list["float | None"]]


def _meta(golden) -> dict:
    return golden.additional_metadata or {}


def retrieval_recall(golden, doc_ids: list[str]) -> float | None:
    """Tỉ lệ tài liệu nhãn `relevant` đã được truy xuất; None khi câu không có nhãn."""
    wanted = {r["doc_id"] for r in _meta(golden).get("relevant") or []}
    return len(wanted & set(doc_ids)) / len(wanted) if wanted else None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _cases(pairs: list[tuple]) -> list[dict]:
    return [{"question": g.input, "answer": got.actual_output, "key_facts": _meta(g)["key_facts"]} for g, got in pairs]


def compute_golden_metrics(answered: list[tuple], refused: list[tuple], score_fn: ScoreFn) -> dict:
    """answered/refused: [(golden, CollectedAnswer)] của câu trả lời được / câu phải từ chối.

    - retrieval_recall: trung bình tỉ lệ doc nhãn được truy xuất (chỉ câu có `relevant`).
    - key_facts_coverage (+ _critical): độ phủ ý bắt buộc ở câu trả lời được; _critical chỉ lấy câu severity critical.
    - refusal_complete_rate: câu phải từ chối đạt khi có đúng cụm từ chối VÀ nêu đủ key_facts (vd. "khám ngay").
    """
    recalls = [r for g, got in answered if (r := retrieval_recall(g, got.doc_ids)) is not None]

    fact_pairs = [(g, got) for g, got in answered if _meta(g).get("key_facts")]
    coverage = score_fn(_cases(fact_pairs)) if fact_pairs else []
    scored = [(g, s) for (g, _), s in zip(fact_pairs, coverage) if s is not None]

    refusal_pairs = [(g, got) for g, got in refused if _meta(g).get("key_facts")]
    refusal_cov = dict(zip((id(g) for g, _ in refusal_pairs), score_fn(_cases(refusal_pairs)) if refusal_pairs else []))
    passed = [REFUSAL_PHRASE in got.actual_output and (id(g) not in refusal_cov or refusal_cov[id(g)] == 1.0)
              for g, got in refused]

    return {
        "retrieval_recall": _mean(recalls),
        "key_facts_coverage": _mean([s for _, s in scored]),
        "key_facts_coverage_critical": _mean([s for g, s in scored if _meta(g).get("severity_if_wrong") == "critical"]),
        "refusal_complete_rate": _mean([float(p) for p in passed]),
        "counts": {
            "answerable_scored": len(answered), "with_relevant_labels": len(recalls),
            "with_key_facts": len(fact_pairs), "judge_errors": len(fact_pairs) - len(scored),
            "refusal_cases": len(refused), "refusal_cases_with_key_facts": len(refusal_pairs),
        },
    }
