"""Export dữ liệu danh mục fixture-v1 từ DB production qua SSH (chỉ SELECT).

Mỗi bảng: ssh <host> docker exec -i <container> psql ... với SQL gửi qua stdin (tránh escape ngoặc kép
qua shell), COPY ... TO STDOUT dạng CSV có header, stream vào .csv.gz (mtime=0 để file ổn định).
Phiên psql đặt `default_transaction_read_only = on` làm chốt chặn: mọi câu ghi đều bị từ chối.
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from evaluation.stack.build_leaflet_rows_for_exported_drugs import build_leaflet_rows
from evaluation.stack.fixture_export_queries import (
    MIGRATION_HEAD_SQL,
    drug_set_count_sql,
    export_tables,
)
from evaluation.stack.prepare_leaflet_fields_from_csv import load_leaflet_source
from evaluation.stack.stack_env import FIXTURE_DIR

_REQUIRED_ENV = ("EVAL_EXPORT_SSH_HOST", "EVAL_EXPORT_PG_CONTAINER")


def _check_env(env: dict[str, str]) -> None:
    missing = [key for key in _REQUIRED_ENV if not env.get(key)]
    if missing:
        raise SystemExit(f"Thiếu biến trong evaluation/stack/.env: {', '.join(missing)}")


def _psql_command(env: dict[str, str], *flags: str) -> list[str]:
    """Lệnh ssh -> docker exec -> psql.

    User/DB lấy từ biến EVAL_EXPORT_PG_USER/DB nếu có, không thì dùng POSTGRES_USER/POSTGRES_DB
    ngay trong container (được expand bởi sh trong container, không phải shell của VPS: chuỗi
    sh -c nằm trong nháy đơn vì ssh nối các tham số lại rồi để shell VPS phân tích).
    """
    user = env.get("EVAL_EXPORT_PG_USER") or '"$POSTGRES_USER"'
    db = env.get("EVAL_EXPORT_PG_DB") or '"$POSTGRES_DB"'
    inner = f"exec psql -X -q -v ON_ERROR_STOP=1 -U {user} -d {db} {' '.join(flags)}".strip()
    # BatchMode: không hỏi passphrase/xác nhận host (chạy không tương tác thì treo); ConnectTimeout: không chờ vô hạn.
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
    if env.get("EVAL_EXPORT_SSH_KEY"):
        ssh += ["-i", os.path.expanduser(env["EVAL_EXPORT_SSH_KEY"]), "-o", "IdentitiesOnly=yes"]
    return [
        *ssh, env["EVAL_EXPORT_SSH_HOST"],
        "docker", "exec", "-i", env["EVAL_EXPORT_PG_CONTAINER"],
        "sh", "-c", f"'{inner}'",
    ]


_READ_ONLY_PREAMBLE = "SET default_transaction_read_only = on;\n"


def _query_scalar(env: dict[str, str], sql: str) -> str:
    """Chạy một câu SELECT trả một giá trị."""
    result = subprocess.run(
        _psql_command(env, "-At"),
        input=(_READ_ONLY_PREAMBLE + sql.strip().rstrip(";") + ";\n").encode("utf-8"),
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(f"Lỗi truy vấn production: {result.stderr.decode('utf-8', 'replace')}")
    # Dòng đầu tiên có thể là kết quả của SET nếu psql in; lấy dòng cuối không rỗng.
    lines = [ln for ln in result.stdout.decode("utf-8", "replace").splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _export_table(env: dict[str, str], table: str, select_sql: str, out_dir: Path) -> int:
    """COPY một câu SELECT ra CSV nén; trả số dòng dữ liệu (không tính header)."""
    copy_sql = (
        _READ_ONLY_PREAMBLE
        + f"COPY ({select_sql.strip().rstrip(';')}) TO STDOUT WITH (FORMAT csv, HEADER true);\n"
    )
    target = out_dir / f"{table}.csv.gz"
    proc = subprocess.Popen(
        _psql_command(env),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    proc.stdin.write(copy_sql.encode("utf-8"))
    proc.stdin.close()

    newline_count = 0
    with open(target, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        for chunk in iter(lambda: proc.stdout.read(1 << 20), b""):
            gz.write(chunk)
            newline_count += chunk.count(b"\n")
    stderr = proc.stderr.read().decode("utf-8", "replace")
    if proc.wait() != 0:
        target.unlink(missing_ok=True)
        raise SystemExit(f"Export bảng {table} lỗi: {stderr}")
    # Đếm theo ký tự xuống dòng chỉ gần đúng khi có trường nhiều dòng; số dòng chính xác
    # được đếm lại bằng COUNT trong DB fixture ở bước write-manifest.
    return max(newline_count - 1, 0)


def _matched_regs(data_dir: Path) -> list[str]:
    """Số đăng ký của các thuốc đã export (đọc lại drugs.csv.gz)."""
    csv.field_size_limit(1 << 30)
    with gzip.open(data_dir / "drugs.csv.gz", "rt", encoding="utf-8", newline="") as fh:
        return [(row["registrationNumber"] or "").strip() for row in csv.DictReader(fh)]


def export_production(env: dict[str, str]) -> dict[str, int]:
    """Export mọi bảng trong EXPORT_TABLES và ghi export-meta.json. Chỉ chạm production bằng SELECT."""
    _check_env(env)
    final_dir = FIXTURE_DIR / "data"
    # Ghi vào thư mục tạm, xong hết mới thay bản cũ: SSH rớt giữa chừng không làm mất data/ đang có.
    data_dir = FIXTURE_DIR / "data.tmp"
    if data_dir.exists():
        shutil.rmtree(data_dir)
    data_dir.mkdir(parents=True)

    leaflets = load_leaflet_source()
    regs = [row["reg"] for row in leaflets]
    drug_set_count = int(_query_scalar(env, drug_set_count_sql(regs)))
    migration_head = _query_scalar(env, MIGRATION_HEAD_SQL)
    print(f"Số đăng ký trong nguồn tờ HDSD: {len(regs)}; thuốc production khớp: {drug_set_count}")
    print(f"Migration head production: {migration_head}")

    approx_lines: dict[str, int] = {}
    for table, select_sql in export_tables(regs):
        approx_lines[table] = _export_table(env, table, select_sql, data_dir)
        print(f"  {table}: ~{approx_lines[table]} dòng")

    generated = build_leaflet_rows(data_dir)  # tờ HDSD sinh từ CSV, ghép theo số đăng ký
    unmatched = sorted(set(regs) - {r for r in _matched_regs(data_dir)})
    print(f"  tờ HDSD sinh từ CSV: {generated}; số đăng ký CSV không khớp thuốc nào: {len(unmatched)}")

    if final_dir.exists():
        shutil.rmtree(final_dir)
    data_dir.rename(final_dir)

    meta = {
        "exportedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "productionMigrationHead": migration_head,
        "drugSetCount": drug_set_count,
        "leafletSourceRegs": len(regs),
        "unmatchedRegs": unmatched,
        "generatedLeafletRows": generated,
        "approxLineCounts": approx_lines,
    }
    (FIXTURE_DIR / "export-meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return approx_lines
