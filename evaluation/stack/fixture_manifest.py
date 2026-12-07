"""Ghi và kiểm tra manifest.json của fixture-v1 (số dòng, checksum, thông số embedding)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from evaluation.stack.stack_env import FIXTURE_DIR

MANIFEST_PATH = FIXTURE_DIR / "manifest.json"
FIXTURE_NAME = "fixture-v1"
CORPUS_VERSION = "fixture_v1"
COLLECTION = "drug_corpus_fixture_v1"


def _file_checksums() -> dict[str, str]:
    """sha256 mọi file trong fixture-v1 (trừ manifest.json), khóa là đường dẫn tương đối."""
    sums: dict[str, str] = {}
    for path in sorted(FIXTURE_DIR.rglob("*")):
        if path.is_file() and path != MANIFEST_PATH:
            sums[path.relative_to(FIXTURE_DIR).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return sums


def fixture_fingerprint() -> str:
    """Dấu vân tay nội dung fixture (sha256 của checksum mọi file, không tính manifest.json).

    Database mẫu được đóng dấu bằng giá trị này; `reset` từ chối dùng bản mẫu nếu fixture đã đổi.
    """
    return hashlib.sha256(json.dumps(_file_checksums(), sort_keys=True).encode("utf-8")).hexdigest()


def _embedding_settings() -> dict[str, object]:
    """Model + revision + số chiều embedding lấy từ cấu hình RAG hiện hành."""
    from rag import config

    return {
        "model": config.EMBEDDING_MODEL,
        "revision": config.EMBEDDING_MODEL_REVISION,
        "dim": config.EMBEDDING_DIM,
    }


def write_manifest(row_counts: dict[str, int]) -> None:
    export_meta_path = FIXTURE_DIR / "export-meta.json"
    head = None
    if export_meta_path.exists():
        head = json.loads(export_meta_path.read_text(encoding="utf-8")).get("productionMigrationHead")
    manifest = {
        "fixture": FIXTURE_NAME,
        "corpusVersion": CORPUS_VERSION,
        "createdAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "productionMigrationHead": head,
        "rowCounts": row_counts,
        "files": _file_checksums(),
        "embedding": _embedding_settings(),
        "collection": COLLECTION,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        raise SystemExit(f"Chưa có {MANIFEST_PATH}. Chạy write-manifest sau khi chụp corpus.")
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def verify_row_counts(actual: dict[str, int]) -> list[str]:
    """Danh sách bảng có số dòng lệch manifest (rỗng = khớp)."""
    expected = read_manifest()["rowCounts"]
    return [
        f"{table}: manifest {expected.get(table)}, thực tế {actual.get(table)}"
        for table in sorted(set(expected) | set(actual))
        if expected.get(table) != actual.get(table)
    ]


def verify_checksums() -> list[str]:
    """Danh sách file lệch checksum hoặc thiếu so với manifest."""
    expected = read_manifest()["files"]
    actual = _file_checksums()
    return [
        f"{name}: lệch hoặc thiếu"
        for name in sorted(set(expected) | set(actual))
        if expected.get(name) != actual.get(name)
    ]
