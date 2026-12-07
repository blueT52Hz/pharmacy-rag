"""Cô lập lỗi judge theo từng (câu, metric): một lần đo lỗi chỉ mất đúng điểm đó, không mất cả lô."""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any, Callable

log = logging.getLogger(__name__)

ATTEMPTS = 3  # judge đôi khi trả JSON hỏng hoặc timeout: thử lại vài lần
ERROR_MAX_CHARS = 300


@dataclass
class MetricScore:
    score: float | None = None
    reason: str | None = None
    error: str | None = None  # có giá trị khi hết lượt thử mà vẫn lỗi; khi đó score là None

    def to_dict(self) -> dict:
        return asdict(self)


def measure_isolated(make_metric: Callable[[], Any], case, attempts: int = ATTEMPTS, label: str = "") -> MetricScore:
    """Dựng metric mới mỗi lần thử, `measure(case)`; trả MetricScore, không bao giờ ném."""
    error = ""
    for attempt in range(1, attempts + 1):
        try:
            metric = make_metric()
            metric.measure(case)
            return MetricScore(score=float(metric.score), reason=getattr(metric, "reason", None))
        except Exception as exc:  # noqa: BLE001 - judge/metric lỗi một mục không được dừng cả lượt chấm
            error = f"{type(exc).__name__}: {exc}"[:ERROR_MAX_CHARS]
            log.warning("Judge lỗi (lần %d/%d) ở %s: %s", attempt, attempts, label or "metric", type(exc).__name__)
    return MetricScore(error=error)
