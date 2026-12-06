"""Đọc bộ câu hỏi vàng (JSON: danh sách các mục)."""
import json
from dataclasses import dataclass, field, fields
from pathlib import Path


@dataclass
class GoldenItem:
    question: str
    ground_truth: str
    reference_contexts: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    mentions: list[dict] = field(default_factory=list)
    answerable: bool = True


def load_dataset(path: Path) -> list[GoldenItem]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: gốc file phải là danh sách")
    names = {f.name for f in fields(GoldenItem)}
    items = []
    for index, raw in enumerate(data):
        extra = set(raw) - names
        if extra:
            raise ValueError(f"{path}[{index}]: khóa không tồn tại {sorted(extra)}")
        items.append(GoldenItem(**raw))
    return items
