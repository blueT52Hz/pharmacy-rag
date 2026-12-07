"""Nạp fixture-v1 vào Postgres eval, tạo database mẫu và reset từ database mẫu.

Luồng `build_database` (dùng khi init): tạo DB trống -> backend tự `prisma migrate deploy` khi khởi động ->
`seed:permissions` -> nạp CSV theo thứ tự khóa ngoại -> chạy handwritten.sql.
`snapshot_template` chụp DB đã nạp thành `pharmacy_eval_template`; `restore_from_template` dựng lại
`pharmacy_eval` từ bản mẫu trong vài giây (dùng cho reset).
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import re
import subprocess
import time
import urllib.error
import urllib.request

from evaluation.stack.fixture_export_queries import LOAD_ORDER, MIGRATION_HEAD_SQL
from evaluation.stack.fixture_manifest import fixture_fingerprint
from evaluation.stack.stack_env import (
    APP_DB,
    FIXTURE_DIR,
    TEMPLATE_DB,
    compose,
    load_stack_env,
    psql,
)

# Bảng do handwritten.sql tạo, đếm thêm để so với manifest.
HANDWRITTEN_TABLES = ["branches", "users", "auths", "products", "stock_batches", "stock_movements"]


def _pg_user() -> str:
    return load_stack_env()["POSTGRES_USER"]


def backend_port() -> int:
    return int(load_stack_env().get("EVAL_BACKEND_PORT", "3890"))


def wait_backend_ready(port: int, timeout_s: int = 180) -> None:
    """Chờ backend trả lời HTTP bất kỳ (kể cả 404). Không gọi /auth/login vì có throttle 10 lần/phút."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3)
            return
        except urllib.error.HTTPError:
            return  # có phản hồi HTTP nghĩa là backend đã lên
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            time.sleep(2)
    raise SystemExit(f"Backend không sẵn sàng sau {timeout_s}s (cổng {port}). Xem: docker logs.")


def _recreate_database(name: str, template: str | None = None) -> None:
    """Drop (ngắt kết nối còn lại) rồi tạo lại một database."""
    psql(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
    suffix = f' TEMPLATE "{template}"' if template else ""
    psql(f'CREATE DATABASE "{name}"{suffix}')


def _run_sql_stdin(sql: bytes, db: str) -> None:
    """Chạy một script SQL qua stdin của psql."""
    compose(
        "exec", "-T", "postgres",
        "psql", "-v", "ON_ERROR_STOP=1", "-U", _pg_user(), "-d", db,
        stdin=sql,
    )


# Node đọc mật khẩu từ stdin để mật khẩu không nằm trong danh sách tiến trình (argv).
_BCRYPT_NODE_SCRIPT = (
    "let s='';process.stdin.on('data',d=>s+=d).on('end',"
    "()=>process.stdout.write(require('bcrypt').hashSync(s,10)))"
)
_USERNAME_RE = re.compile(r"[A-Za-z0-9_.-]+")
_BCRYPT_HASH_RE = re.compile(r"\$2[aby]\$\d\d\$[./A-Za-z0-9]{53}")


def _eval_account_psql_prefix() -> bytes:
    """Hai dòng `\\set` (tên đăng nhập, hash bcrypt cost 10 của EVAL_PASSWORD) để đặt trước handwritten.sql.

    Hash tính trong container backend (có sẵn bcrypt), truyền qua stdin chứ không qua argv.
    Hash không được commit: mỗi máy dùng mật khẩu trong .env của mình.
    """
    env = load_stack_env()
    username, password = env.get("EVAL_USERNAME", ""), env.get("EVAL_PASSWORD", "")
    if not username or not password:
        raise SystemExit("Thiếu EVAL_USERNAME hoặc EVAL_PASSWORD trong evaluation/stack/.env")
    if not _USERNAME_RE.fullmatch(username):
        raise SystemExit("EVAL_USERNAME chỉ được gồm chữ, số, '_', '.', '-'")
    try:
        result = compose(
            "exec", "-T", "backend", "node", "-e", _BCRYPT_NODE_SCRIPT,
            stdin=password.encode("utf-8"),
            capture=True,
        )
    except subprocess.CalledProcessError as exc:
        # Không in exc (chứa lệnh) để khỏi lộ thêm thông tin; stderr của node không chứa mật khẩu.
        raise SystemExit(f"Không tính được hash bcrypt: {exc.stderr.decode('utf-8', 'replace')}") from None
    pw_hash = result.stdout.decode("utf-8").strip()
    if not _BCRYPT_HASH_RE.fullmatch(pw_hash):
        raise SystemExit("Kết quả bcrypt không đúng định dạng hash")
    return f"\\set eval_username '{username}'\n\\set eval_password_hash '{pw_hash}'\n".encode("utf-8")


def _load_csv(table: str, data: bytes) -> None:
    """COPY một CSV (có header) vào bảng; danh sách cột lấy từ header."""
    header = next(csv.reader(io.StringIO(data.split(b"\n", 1)[0].decode("utf-8"))))
    columns = ", ".join(f'"{c}"' for c in header)
    try:
        compose(
            "exec", "-T", "postgres",
            "psql", "-v", "ON_ERROR_STOP=1", "-U", _pg_user(), "-d", APP_DB,
            "-c", f'COPY "{table}" ({columns}) FROM STDIN WITH (FORMAT csv, HEADER true)',
            stdin=data,
            capture=True,
        )
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            f"Nạp bảng {table} lỗi: {exc.stderr.decode('utf-8', 'replace')}\n"
            "Schema backend có thể khác fixture (cột thiếu hoặc cột NOT NULL mới). "
            "Cân nhắc chụp lại thành fixture-v2."
        ) from exc


def count_fixture_rows() -> dict[str, int]:
    """Số dòng từng bảng fixture và bảng viết tay trong pharmacy_eval."""
    tables = LOAD_ORDER + HANDWRITTEN_TABLES
    return {t: int(psql(f'SELECT count(*) FROM "{t}"', db=APP_DB).strip()) for t in tables}


def build_database() -> dict[str, int]:
    """Dựng pharmacy_eval từ đầu và nạp toàn bộ fixture. Trả số dòng từng bảng."""
    _recreate_database(APP_DB)
    # --force-recreate: nếu backend đang chạy từ lần init trước thì nó không tự migrate DB vừa tạo lại.
    # CMD của image: prisma migrate deploy && node dist/main.
    compose("up", "-d", "--force-recreate", "--no-deps", "backend")  # Postgres đã chạy từ _cmd_init
    wait_backend_ready(backend_port())
    compose("exec", "-T", "backend", "npm", "run", "seed:permissions")

    for table in LOAD_ORDER:
        path = FIXTURE_DIR / "data" / f"{table}.csv.gz"
        if not path.exists():
            raise SystemExit(f"Thiếu {path}. Chạy export-production trước.")
        with gzip.open(path, "rb") as fh:
            _load_csv(table, fh.read())
        print(f"  đã nạp {table}")

    handwritten = FIXTURE_DIR / "handwritten.sql"
    if not handwritten.exists():
        raise SystemExit(f"Thiếu {handwritten}.")
    _run_sql_stdin(_eval_account_psql_prefix() + handwritten.read_bytes(), APP_DB)
    print("  đã nạp handwritten.sql")

    _warn_if_migration_head_differs()
    return count_fixture_rows()


def _warn_if_migration_head_differs() -> None:
    meta_path = FIXTURE_DIR / "export-meta.json"
    if not meta_path.exists():
        return
    expected = json.loads(meta_path.read_text(encoding="utf-8")).get("productionMigrationHead")
    actual = psql(MIGRATION_HEAD_SQL, db=APP_DB).strip()
    if expected and actual != expected:
        print(
            f"CẢNH BÁO: migration head image backend ({actual}) khác production lúc chụp ({expected}). "
            "Dữ liệu đã nạp được; nếu có bảng lỗi thì chụp lại fixture-v2."
        )


def snapshot_template() -> None:
    """Chụp pharmacy_eval thành database mẫu rồi đóng dấu nội dung fixture lên bản mẫu.

    VACUUM ANALYZE trước để thống kê giống nhau ở mọi lần reset (kế hoạch truy vấn ổn định).
    Cần dừng backend để không còn kết nối khi dùng làm TEMPLATE.
    """
    psql("VACUUM ANALYZE", db=APP_DB)
    compose("stop", "backend")
    _recreate_database(TEMPLATE_DB, template=APP_DB)
    psql(f"COMMENT ON DATABASE \"{TEMPLATE_DB}\" IS 'fixture:{fixture_fingerprint()}'")


def _template_stamp() -> str:
    return psql(
        f"SELECT coalesce(shobj_description(oid, 'pg_database'), '') FROM pg_database WHERE datname = '{TEMPLATE_DB}'"
    ).strip()


def restore_from_template(require_current_fixture: bool = False) -> None:
    """Dựng lại pharmacy_eval từ database mẫu và bật backend. Phiên đăng nhập cũ mất theo DB.

    `require_current_fixture`: từ chối nếu bản mẫu được chụp từ nội dung fixture khác (reset dùng cờ này).
    """
    exists = psql(f"SELECT 1 FROM pg_database WHERE datname = '{TEMPLATE_DB}'").strip()
    if exists != "1":
        raise SystemExit("Chưa có database mẫu. Chạy `init` trước.")
    if require_current_fixture and _template_stamp() != f"fixture:{fixture_fingerprint()}":
        raise SystemExit(
            "Database mẫu được chụp từ nội dung fixture khác với file hiện tại "
            "(đã sửa fixture hoặc init chưa xong). Chạy `init` lại."
        )
    compose("stop", "backend")
    _recreate_database(APP_DB, template=TEMPLATE_DB)
    compose("up", "-d", "backend")
    wait_backend_ready(backend_port())
