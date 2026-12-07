"""Hằng số đường dẫn, đọc .env của stack eval và chạy docker compose."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import BinaryIO

STACK_DIR = Path(__file__).resolve().parent
FIXTURE_DIR = STACK_DIR / "fixture-v1"
# evaluation/.cache đã nằm trong .gitignore
CACHE_DIR = STACK_DIR.parent / ".cache" / "stack"
ENV_FILE = STACK_DIR / ".env"
COMPOSE_FILE = STACK_DIR / "docker-compose.yml"
COMPOSE_PROJECT = "pharmacy-eval"
APP_DB = "pharmacy_eval"
TEMPLATE_DB = "pharmacy_eval_template"


def load_stack_env() -> dict[str, str]:
    """Đọc evaluation/stack/.env thành dict. Thiếu file thì báo cách tạo."""
    if not ENV_FILE.exists():
        raise SystemExit(
            f"Thiếu {ENV_FILE}. Hãy copy .env.example thành .env rồi điền giá trị."
        )
    env: dict[str, str] = {}
    for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def apply_rag_env() -> None:
    """Trỏ cấu hình RAG (`rag.config`) vào Qdrant eval. Phải gọi trước khi import bất kỳ module `rag.*`.

    `rag.config` đọc biến môi trường lúc import và `load_dotenv` không ghi đè biến đã đặt,
    nên giá trị đặt ở đây thắng `.env` ở gốc repo.
    """
    env = load_stack_env()
    port = env.get("EVAL_QDRANT_PORT", "6433")
    # `publish_collection` xóa mọi collection drug_corpus_*: không để nó trỏ nhầm vào Qdrant dev mặc định.
    if port == "6333":
        raise SystemExit("EVAL_QDRANT_PORT=6333 trùng cổng Qdrant dev mặc định. Đổi sang cổng khác (mặc định 6433).")
    os.environ["QDRANT_URL"] = f"http://127.0.0.1:{port}"
    os.environ["QDRANT_API_KEY"] = ""
    os.environ["QDRANT_ALIAS"] = "drug_corpus"
    os.environ["QDRANT_META_COLLECTION"] = "corpus_meta"
    # Runner eval gọi tool backend của stack eval (BackendToolClient đọc hai biến này lúc import rag.config).
    if not env.get("RAG_INTERNAL_KEY"):
        raise SystemExit("Thiếu RAG_INTERNAL_KEY trong evaluation/stack/.env")
    os.environ["BACKEND_INTERNAL_URL"] = f"http://127.0.0.1:{env.get('EVAL_BACKEND_PORT', '3890')}"
    os.environ["RAG_INTERNAL_KEY"] = env["RAG_INTERNAL_KEY"]


def compose(
    *args: str,
    stdin: BinaryIO | bytes | None = None,
    capture: bool = False,
) -> subprocess.CompletedProcess:
    """Chạy `docker compose` cho stack eval; ném lỗi khi mã thoát khác 0.

    stdin là bytes hoặc file nhị phân để không bị đổi ký tự xuống dòng trên Windows.
    """
    cmd = [
        "docker", "compose",
        "-p", COMPOSE_PROJECT,
        "-f", str(COMPOSE_FILE),
        "--env-file", str(ENV_FILE),
        *args,
    ]
    return subprocess.run(
        cmd,
        input=stdin if isinstance(stdin, bytes) else None,
        stdin=stdin if (stdin is not None and not isinstance(stdin, bytes)) else None,
        capture_output=capture,
        check=True,
    )


def psql(sql: str, db: str = "postgres") -> str:
    """Chạy một câu SQL trong container postgres, trả stdout dạng text."""
    user = load_stack_env()["POSTGRES_USER"]
    result = compose(
        "exec", "-T", "postgres",
        "psql", "-v", "ON_ERROR_STOP=1", "-U", user, "-d", db, "-At", "-c", sql,
        capture=True,
    )
    return result.stdout.decode("utf-8", errors="replace")
