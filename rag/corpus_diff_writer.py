"""`diff.jsonl.gz`: nguyên văn tài liệu đã thêm / sửa và `doc_id` đã xoá trong một lần index."""
import gzip
import json
from pathlib import Path


class CorpusDiffWriter:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.rows = 0
        # Nối tiếp: file có thể đã chứa diff của lần chạy lỗi trước cùng phiên bản (gzip nhiều member đọc liền được).
        self._file = gzip.open(path, "at", encoding="utf-8")

    def _write(self, row: dict) -> None:
        self._file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.rows += 1

    def added(self, doc: dict) -> None:
        self._write({"op": "add", "doc": doc})

    def updated(self, doc: dict) -> None:
        self._write({"op": "update", "doc": doc})

    def deleted(self, doc_id: str) -> None:
        self._write({"op": "delete", "docId": doc_id})

    def close(self) -> int:
        """Gọi được nhiều lần; trả số dòng đã ghi."""
        self._file.close()
        return self.rows
