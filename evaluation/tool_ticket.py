"""Vé tool cho runner eval: đăng nhập tài khoản eval một lần, rồi tự ký vé `X-Tool-Ticket` cho từng câu.

Backend chỉ cấp vé trong lượt `/chat`, nên runner (chạy in-process) tự ký đúng như backend kiểm
(`feature-assistant/tools/assistant-tool-ticket.service.ts`): HS256, audience `assistant-tools`,
khóa = HMAC-SHA256(JWT_ACCESS_SECRET, "assistant-tools") dạng hex, payload {sub, sid}.
Không in secret, vé hay access token ra log.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
import uuid

import httpx

AUDIENCE = "assistant-tools"
LOGIN_TIMEOUT_S = 15


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _decode_payload(token: str) -> dict:
    try:
        part = token.split(".")[1]
        return json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
    except (IndexError, ValueError) as exc:
        raise RuntimeError("Access token không đúng dạng JWT") from exc


def login_eval_user(base_url: str, username: str, password: str) -> tuple[str, str]:
    """Đăng nhập `/auth/login`, trả (user_id, sid) đọc từ access token. Lỗi thì RuntimeError có thông điệp rõ."""
    try:
        response = httpx.post(f"{base_url}/auth/login", json={"username": username, "password": password},
                              timeout=LOGIN_TIMEOUT_S)
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Không gọi được backend eval ở {base_url} ({type(exc).__name__}). "
                           "Stack đã chạy `init`/`reset` chưa?") from exc
    if response.status_code == 401:
        raise RuntimeError("Đăng nhập tài khoản eval bị từ chối (401): kiểm EVAL_USERNAME/EVAL_PASSWORD "
                           "và stack đã `init` chưa.")
    if not response.is_success:
        raise RuntimeError(f"Đăng nhập tài khoản eval lỗi HTTP {response.status_code}.")
    try:
        body = response.json()
    except ValueError as exc:
        raise RuntimeError("Phản hồi đăng nhập không phải JSON") from exc
    body = body if isinstance(body, dict) else {}
    token = body.get("accessToken") or (body.get("data") or {}).get("accessToken")
    if not isinstance(token, str):
        raise RuntimeError(f"Phản hồi đăng nhập không có accessToken (khóa có: {sorted(body)})")
    claims = _decode_payload(token)
    user_id = claims.get("sub") or claims.get("userId")
    sid = claims.get("sid")
    if not user_id or not sid:
        raise RuntimeError(f"Access token thiếu claim sub/userId hoặc sid (claim có: {sorted(claims)})")
    return str(user_id), str(sid)


def sign_tool_ticket(jwt_access_secret: str, user_id: str, sid: str, ttl_s: int = 180) -> str:
    """Vé HS256 như `AssistantToolTicketService.issue`. 180s khớp CHAT_MAX_DURATION_MS của backend (rag-service.client.ts)."""
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {"sub": user_id, "sid": sid, "aud": AUDIENCE, "jti": str(uuid.uuid4()), "iat": now, "exp": now + ttl_s}
    signing_input = ".".join(_b64url(json.dumps(part, separators=(",", ":")).encode()) for part in (header, payload))
    key = hmac.new(jwt_access_secret.encode(), AUDIENCE.encode(), hashlib.sha256).hexdigest().encode()
    signature = hmac.new(key, signing_input.encode(), hashlib.sha256).digest()
    return f"{signing_input}.{_b64url(signature)}"


class TicketSource:
    """Đăng nhập một lần, ký vé mới cho mỗi câu (tránh giới hạn 10 lần đăng nhập/phút và 5 phiên)."""

    def __init__(self, user_id: str, sid: str, secret: str):
        self.user_id, self.sid, self._secret = user_id, sid, secret

    @classmethod
    def from_stack_env(cls) -> "TicketSource":
        from evaluation.stack.stack_env import load_stack_env

        env = load_stack_env()
        missing = [k for k in ("EVAL_USERNAME", "EVAL_PASSWORD", "JWT_ACCESS_SECRET") if not env.get(k)]
        if missing:
            raise SystemExit(f"Thiếu biến trong evaluation/stack/.env: {', '.join(missing)}")
        base_url = f"http://127.0.0.1:{env.get('EVAL_BACKEND_PORT', '3890')}"
        try:
            user_id, sid = login_eval_user(base_url, env["EVAL_USERNAME"], env["EVAL_PASSWORD"])
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        return cls(user_id, sid, env["JWT_ACCESS_SECRET"])

    def new_ticket(self) -> str:
        return sign_tool_ticket(self._secret, self.user_id, self.sid)
