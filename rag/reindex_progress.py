"""Tiến độ job reindex, ghi ra file để tiến trình API đọc."""
import json
from pathlib import Path

from rag.config import WORK_DIR

PROGRESS_PATH = WORK_DIR / "reindex-progress.json"


class ReindexProgress:
    def __init__(self, path: Path, version: str, full: bool):
        self.path = path
        self.state = {"version": version, "full": full, "phase": "download", "processed": 0, "total": 0}

    def update(self, phase: str | None = None, processed: int | None = None, total: int | None = None) -> None:
        for key, value in (("phase", phase), ("processed", processed), ("total", total)):
            if value is not None:
                self.state[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.state), encoding="utf-8")
        temporary.replace(self.path)  # người đọc không bao giờ thấy file ghi dở


def read_progress(path: Path = PROGRESS_PATH) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
