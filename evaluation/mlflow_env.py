"""Môi trường MLflow cho eval: cài đặt nhanh-thất-bại, nạp biến từ .env, thăm dò server, cầu dao.

Không import `mlflow` ở đây (phải đặt biến môi trường trước khi nạp nó) và không import `rag.*`.
Không bao giờ ghi hay in tài khoản MLflow.
"""
from __future__ import annotations

import base64
import os
import urllib.request
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
ENV_FILES = (REPO_ROOT / "evaluation" / "stack" / ".env", REPO_ROOT / ".env")

# Mặc định của MLflow (7 lần thử, timeout 120 giây) làm tiến trình treo hàng trăm giây lúc thoát khi server chết.
FAST_FAIL_ENV = {
    "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "0",
    "MLFLOW_HTTP_REQUEST_TIMEOUT": "5",
    "MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR": "1",
    "MLFLOW_USE_BATCH_SPAN_PROCESSOR": "false",  # trace ghi local ngay khi span gốc kết thúc
    "MLFLOW_DISABLE_AGENT_HINT": "1",
}


def apply_fast_fail_env() -> None:
    """Đặt cài đặt nhanh-thất-bại nếu người dùng chưa đặt. Gọi TRƯỚC khi import mlflow."""
    for key, value in FAST_FAIL_ENV.items():
        os.environ.setdefault(key, value)


def load_mlflow_env() -> None:
    """Nạp các khóa MLFLOW_* từ evaluation/stack/.env rồi .env gốc; biến môi trường có sẵn được ưu tiên."""
    for path in ENV_FILES:
        try:
            lines = path.read_text(encoding="utf-8-sig").splitlines()  # utf-8-sig: bỏ BOM nếu có
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if line.startswith("export "):
                line = line[len("export "):].lstrip()
            if not line.startswith("MLFLOW_") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            value = value.strip()
            if value[:1] in "'\"" and value.count(value[0]) >= 2:  # có ngoặc: lấy phần trong ngoặc, bỏ comment sau đó
                value = value[1:value.index(value[0], 1)]
            else:
                value = value.split(" #", 1)[0].strip()  # không ngoặc: bỏ comment cuối dòng
            os.environ.setdefault(key.strip(), value)


def tracking_uri() -> str | None:
    return (os.environ.get("MLFLOW_TRACKING_URI") or "").strip().rstrip("/") or None


def probe_health(uri: str, timeout: float = 5.0) -> bool:
    """GET {uri}/health kèm Basic auth (nếu có). Mọi lỗi trả False."""
    request = urllib.request.Request(f"{uri}/health")
    user, password = os.environ.get("MLFLOW_TRACKING_USERNAME"), os.environ.get("MLFLOW_TRACKING_PASSWORD")
    if user and password:
        token = base64.b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")
        request.add_header("Authorization", f"Basic {token}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status == 200
    except Exception:  # noqa: BLE001 - mọi lỗi mạng/xác thực đều nghĩa là "không dùng được"
        return False


class CircuitBreaker:
    """Lỗi đầu tiên mở cầu dao; sau đó không gọi gì nữa (mỗi lời gọi lỗi tốn vài giây đến vài phút)."""

    def __init__(self) -> None:
        self.open = False
        self.last_error: str | None = None

    def call(self, fn: Callable, *args, **kwargs) -> tuple[bool, object]:
        if self.open:
            return False, None
        try:
            return True, fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            self.open = True
            self.last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
            return False, None
