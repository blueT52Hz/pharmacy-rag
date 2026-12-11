"""Bản ghi một lần chấm ngữ cảnh, để trace giải thích được vì sao một đoạn bị giữ hay loại."""
from dataclasses import dataclass

from rag.chat.usage_record import UsageRecord


@dataclass
class GradedPassage:
    source: str  # tên tài liệu của đoạn
    section: str  # nhãn mục
    score: float | None  # None = không chấm được
    confidence: float | None
    kept: bool


@dataclass
class GradeRecord:
    model: str
    min_score: float | None  # None khi context_grade tắt (chỉ rerank)
    rerank: bool
    errors: int  # số đoạn không chấm được
    passages: list[GradedPassage]
    usage: UsageRecord | None
    start_ns: int
    end_ns: int
