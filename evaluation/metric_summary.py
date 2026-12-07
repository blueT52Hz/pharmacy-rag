"""Tổng hợp điểm theo metric và theo nhóm câu, luôn kèm mẫu số (n) và số lần judge lỗi."""
from __future__ import annotations


def _cell(entries: list[dict]) -> dict:
    scores = [e["score"] for e in entries if e.get("score") is not None]
    return {
        "mean": sum(scores) / len(scores) if scores else None,
        "n": len(scores),
        "judge_errors": sum(1 for e in entries if e.get("error")),
    }


def summarize(items: list[dict]) -> dict:
    """items: [{id, type, scores: {metric: {score, reason, error}}}].

    Trả {by_metric: {metric: {mean, n, judge_errors}}, by_type: {type: {metric: {...}}}}.
    Metric không áp dụng cho một câu thì không có khóa trong `scores` của câu đó nên không vào mẫu số.
    """
    by_metric: dict[str, list[dict]] = {}
    by_type: dict[str, dict[str, list[dict]]] = {}
    for item in items:
        for metric, entry in (item.get("scores") or {}).items():
            by_metric.setdefault(metric, []).append(entry)
            by_type.setdefault(item["type"], {}).setdefault(metric, []).append(entry)
    return {
        "by_metric": {m: _cell(entries) for m, entries in by_metric.items()},
        "by_type": {t: {m: _cell(entries) for m, entries in metrics.items()} for t, metrics in by_type.items()},
    }


def percentile(values: list[float], q: float) -> float | None:
    """Phân vị q (0..1) nội suy tuyến tính; None khi rỗng."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)
