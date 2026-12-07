"""Sinh drug_leaflet_drafts và drug_leaflet_versions cho các thuốc đã export, từ nguồn tờ HDSD (CSV đã tách mục).

Chạy sau khi export `drugs.csv.gz`: ghép thuốc production với dòng CSV theo số đăng ký. UUID sinh theo
uuid5 từ id thuốc nên cố định giữa các lần chạy; ngày giờ cố định để file ổn định.

Mỗi thuốc có một bản nháp (status SAVED, fileKind TEXT, method PASTED_TEXT) và một bản duyệt version 1 với
`finalFields` = các mục tách được. Backend đọc `finalFields` khi dựng corpus.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import uuid
from pathlib import Path

from evaluation.stack.prepare_leaflet_fields_from_csv import load_leaflet_source

# UUID tài khoản eval, khớp fixture-v1/handwritten.sql (tiền tố e0a10000-0000-4000-8000-).
EVAL_USER_ID = "e0a10000-0000-4000-8000-000000000101"
_FIXED_TIME = "2026-01-01 00:00:00+00"
_NS = uuid.UUID("e0a10000-0000-4000-8000-000000000000")

DRAFT_COLUMNS = [
    "id", "status", "imageCount", "fileKind", "files", "method", "machineText", "rawText", "editedText",
    "revision", "drugId", "savedAt", "savedBy", "createdAt", "createdBy",
]
VERSION_COLUMNS = [
    "id", "draftId", "drugId", "version", "fileKind", "files", "method", "machineText", "rawText",
    "approvedText", "textMetrics", "rating", "finalFields", "approvedBy", "approvedAt", "attachedBy", "attachedAt",
]


def _uid(kind: str, drug_id: str) -> str:
    return str(uuid.uuid5(_NS, f"fixture-v1/{kind}/{drug_id}"))


def _write_csv(path: Path, columns: list[str], rows: list[list[str]]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        gz.write(buffer.getvalue().encode("utf-8"))


def build_leaflet_rows(data_dir: Path) -> dict[str, int]:
    """Đọc data_dir/drugs.csv.gz, ghi data_dir/drug_leaflet_drafts.csv.gz và drug_leaflet_versions.csv.gz."""
    by_reg = {row["reg"]: row for row in load_leaflet_source()}
    csv.field_size_limit(1 << 30)
    with gzip.open(data_dir / "drugs.csv.gz", "rt", encoding="utf-8", newline="") as fh:
        drugs = [(r["id"], (r["registrationNumber"] or "").strip()) for r in csv.DictReader(fh)]

    drafts: list[list[str]] = []
    versions: list[list[str]] = []
    for drug_id, reg in sorted(drugs):
        leaflet = by_reg.get(reg)
        if not leaflet:
            continue
        draft_id, version_id = _uid("draft", drug_id), _uid("version", drug_id)
        text = leaflet["rawText"]
        drafts.append([
            draft_id, "SAVED", "0", "TEXT", "[]", "PASTED_TEXT", text, text, text,
            "0", drug_id, _FIXED_TIME, EVAL_USER_ID, _FIXED_TIME, EVAL_USER_ID,
        ])
        versions.append([
            version_id, draft_id, drug_id, "1", "TEXT", "[]", "PASTED_TEXT", text, text, text,
            json.dumps({"source": "csv-import"}), "3",
            json.dumps(leaflet["fields"], ensure_ascii=False), EVAL_USER_ID, _FIXED_TIME, EVAL_USER_ID, _FIXED_TIME,
        ])
    _write_csv(data_dir / "drug_leaflet_drafts.csv.gz", DRAFT_COLUMNS, drafts)
    _write_csv(data_dir / "drug_leaflet_versions.csv.gz", VERSION_COLUMNS, versions)
    return {"drafts": len(drafts), "versions": len(versions), "drugs": len(drugs)}
