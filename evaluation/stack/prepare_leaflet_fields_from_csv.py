"""Chuẩn bị nguồn tờ HDSD cho fixture-v1 từ file CSV người dùng cung cấp (dùng tạm, PHA-80).

DB production gần như không có nội dung tờ HDSD, nên tờ HDSD của fixture lấy từ CSV
(cột: Tên thuốc, Số đăng ký, machineText, rawText), ghép với thuốc production theo số đăng ký.

`rawText` đã là bản làm sạch của pipeline OCR (kiểm: clean_ocr_text(rawText) == rawText). Ta tách mục bằng
`split_sections` của repo pharmacy-ocr (theo tiêu đề, không dùng LLM) với min_found=3 như cấu hình mặc định
của pipeline (`ocr.section_split.min_found`). Kết quả ghi vào fixture-v1/leaflet-source/leaflets.jsonl.gz,
nên lúc chạy fixture không còn phụ thuộc repo pharmacy-ocr hay file CSV gốc.

Giới hạn đã biết: không có mục `han_dung` (splitter không tách); chất lượng từng mục chưa kiểm tay
(vài mục có thể lẫn tiêu đề của mục kế tiếp); dòng không tách được (nhãn hộp, OCR tiếng Anh) bị loại.
"""

from __future__ import annotations

import csv
import gzip
import importlib.util
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

from evaluation.stack.stack_env import FIXTURE_DIR, STACK_DIR

MIN_FOUND = 3
LEAFLET_SOURCE = FIXTURE_DIR / "leaflet-source" / "leaflets.jsonl.gz"
_SECTIONS_PY = STACK_DIR.parents[2] / "pharmacy-ocr" / "src" / "ocr_baseline" / "text" / "sections.py"
_split_sections = None  # nạp lười, mỗi tiến trình con tự nạp


def _load_splitter():
    """Nạp sections.py trực tiếp theo đường dẫn (chỉ dùng stdlib, không kéo cả gói ocr_baseline)."""
    global _split_sections
    if _split_sections is None:
        if not _SECTIONS_PY.exists():
            raise SystemExit(f"Không thấy {_SECTIONS_PY} (cần repo pharmacy-ocr cạnh pharmacy-rag).")
        spec = importlib.util.spec_from_file_location("ocr_sections", _SECTIONS_PY)
        module = importlib.util.module_from_spec(spec)
        sys.modules["ocr_sections"] = module
        spec.loader.exec_module(module)
        _split_sections = module.split_sections
    return _split_sections


def _split_row(row: dict) -> dict:
    fields = _load_splitter()(row["rawText"], MIN_FOUND)
    return {**row, "fields": fields}


def _read_rows(csv_path: Path) -> list[dict]:
    csv.field_size_limit(1 << 30)
    with open(csv_path, encoding="utf-8-sig", newline="") as fh:
        return [
            {"name": r["Tên thuốc"].strip(), "reg": r["Số đăng ký"].strip(), "rawText": r["rawText"]}
            for r in csv.DictReader(fh)
        ]


def prepare_leaflet_source(csv_path: Path) -> dict[str, int]:
    """Tách mục cho mọi dòng CSV, ghi các dòng tách được ra LEAFLET_SOURCE. Trả số liệu tóm tắt."""
    rows = _read_rows(csv_path)
    regs = [r["reg"] for r in rows]
    if len(set(regs)) != len(regs) or "" in regs:
        raise SystemExit("CSV có số đăng ký trùng hoặc rỗng.")
    with Pool(os.cpu_count() or 2) as pool:  # khớp mờ nên chậm, chạy song song
        results = pool.map(_split_row, rows, chunksize=8)
    kept = [r for r in results if r["fields"]]
    LEAFLET_SOURCE.parent.mkdir(parents=True, exist_ok=True)
    with open(LEAFLET_SOURCE, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        for r in sorted(kept, key=lambda x: x["reg"]):
            gz.write((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))
    skipped = [r["name"] for r in results if not r["fields"]]
    print(f"Đã ghi {len(kept)} thuốc vào {LEAFLET_SOURCE}")
    print(f"Loại {len(skipped)} dòng không tách được mục: {', '.join(skipped)}")
    return {"csvRows": len(rows), "kept": len(kept), "skipped": len(skipped)}


def load_leaflet_source() -> list[dict]:
    """Đọc lại leaflets.jsonl.gz (mỗi dòng: name, reg, rawText, fields)."""
    if not LEAFLET_SOURCE.exists():
        raise SystemExit(f"Thiếu {LEAFLET_SOURCE}. Chạy prepare-leaflets --csv <file> trước.")
    with gzip.open(LEAFLET_SOURCE, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
