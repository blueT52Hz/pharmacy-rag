"""Kiểm file export trước khi động vào Qdrant, rồi đọc từng tài liệu."""
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Iterator


class CorpusFileMismatch(Exception):
    pass


def verify_export_file(gz_path: Path, export_json: dict) -> dict[str, int]:
    """sha256 tính trên nội dung chưa nén; số dòng từng loại phải khớp `expectedCounts` của backend."""
    digest = hashlib.sha256()
    counts: Counter[str] = Counter()
    with gzip.open(gz_path, "rb") as lines:
        for line in lines:
            digest.update(line)
            counts[json.loads(line)["docType"]] += 1
    expected: dict[str, int] = export_json["expectedCounts"]
    problems = [
        f"{doc_type}: file có {counts.get(doc_type, 0)}, export ghi {expected.get(doc_type, 0)}"
        for doc_type in sorted(set(expected) | set(counts))
        if counts.get(doc_type, 0) != expected.get(doc_type, 0)
    ]
    if digest.hexdigest() != export_json["sha256"]:
        problems.append("sha256 không khớp")
    if problems:
        raise CorpusFileMismatch("; ".join(problems))
    return {doc_type: counts.get(doc_type, 0) for doc_type in expected}


def iter_documents(gz_path: Path) -> Iterator[dict]:
    with gzip.open(gz_path, "rb") as lines:
        for line in lines:
            yield json.loads(line)
