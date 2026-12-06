"""Gọi công cụ dữ liệu ở backend thay người đang hỏi. Mọi lỗi trả về dạng {ok: False}, không ném."""
import logging

import httpx

from rag.config import BACKEND_INTERNAL_URL, RAG_INTERNAL_KEY, TOOL_HTTP_TIMEOUT_S

logger = logging.getLogger("pharmacy-rag.tools")

_PATH_PREFIX = "/internal/assistant-tools/"
_UNREACHABLE = "Không lấy được dữ liệu từ hệ thống"
# Mã lỗi của backend -> câu cho AI / người dùng.
_BY_ERROR_CODE = {
    1600: "Sản phẩm không tồn tại",
    1602: "Có sản phẩm không tồn tại",
    1611: "Dữ liệu tương tác thuốc chưa được nạp",
}
_BY_STATUS = {
    400: "Tham số không hợp lệ: productId phải lấy từ ngữ cảnh hoặc từ kết quả tim_san_pham",
    401: "Phiên làm việc đã hết hạn",
    403: "Bạn không có quyền xem dữ liệu này",
}


class BackendToolClient:
    def __init__(self, ticket: str | None):
        self.ticket = ticket

    def call(self, tool_path: str, body: dict) -> dict:
        if not BACKEND_INTERNAL_URL or not RAG_INTERNAL_KEY:
            logger.error("Thiếu BACKEND_INTERNAL_URL hoặc RAG_INTERNAL_KEY nên không gọi được công cụ")
            return {"ok": False, "error": _UNREACHABLE}
        if not self.ticket:
            return {"ok": False, "error": _BY_STATUS[401]}
        try:
            response = httpx.post(
                f"{BACKEND_INTERNAL_URL}{_PATH_PREFIX}{tool_path}",
                json=body,
                headers={"X-Internal-Key": RAG_INTERNAL_KEY, "X-Tool-Ticket": self.ticket},
                timeout=TOOL_HTTP_TIMEOUT_S,
            )
            payload = response.json()
        except (httpx.HTTPError, ValueError):
            logger.warning("Gọi công cụ %s thất bại", tool_path, exc_info=True)
            return {"ok": False, "error": _UNREACHABLE}
        if not isinstance(payload, dict):
            logger.warning("Công cụ %s trả HTTP %s với body không đúng dạng", tool_path, response.status_code)
            return {"ok": False, "error": _UNREACHABLE}
        if response.is_success:
            # Backend bọc kết quả trong {data: ...}.
            return {"ok": True, "data": payload.get("data")}
        code = payload.get("errorCode")
        logger.warning("Công cụ %s trả HTTP %s, mã %s", tool_path, response.status_code, code)
        return {"ok": False, "error": _BY_ERROR_CODE.get(code) or _BY_STATUS.get(response.status_code) or _UNREACHABLE}
