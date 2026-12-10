"""Ghi trace mỗi câu hỏi lên MLflow, đã che dữ liệu khách.

Mọi lỗi của MLflow chỉ ghi log: không được làm hỏng hay làm chậm câu trả lời. Trace gửi nền; kết nối lần đầu cũng
chạy ở thread riêng. Span truyền cha tường minh vì generator SSE đổi thread giữa các lần `next`.
"""
import logging
import os
import re
import threading
import time

from rag.chat.openrouter_llm_client import ToolCall
from rag.chat.sse_payloads import DEBUG_MAX_CHARS
from rag.chat.tool_definitions import CUSTOMER_TOOL
from rag.chat.usage_record import UsageRecord
from rag.config import MLFLOW_TRACKING_URI, RAG_CHAT_TRACE

logger = logging.getLogger("pharmacy-rag.trace")

EXPERIMENT_NAME = "pharmacy-rag-chat"
_HIDDEN = "đã ẩn"
_RETRY_SECONDS = 60
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Số Việt Nam: đầu 0 hoặc +84 rồi tới chữ số 2-9, nên không nuốt số thập phân kiểu "0.000125".
_PHONE = re.compile(r"(?<![\d.,])(?:\+?84[ .\-]?\)?[ .\-]?|0)[2-9](?:[ .\-]?\d){7,9}(?!\d)")

_lock = threading.Lock()
_experiment_id: str | None = None
_connecting = False
_last_attempt = float("-inf")


def _mask(value):
    """Che email, số điện thoại rồi mới cắt độ dài (cắt trước có thể để lọt nửa số)."""
    if isinstance(value, str):
        return _PHONE.sub("[sđt]", _EMAIL.sub("[email]", value))[:DEBUG_MAX_CHARS]
    if isinstance(value, dict):
        return {key: _mask(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_mask(item) for item in value]
    return value


def _connect() -> None:
    global _experiment_id, _connecting
    try:
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
        os.environ.setdefault("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "true")
        import mlflow  # chỉ nạp khi đã bật

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        _experiment_id = mlflow.set_experiment(EXPERIMENT_NAME).experiment_id
    except Exception:
        logger.warning("Chưa kết nối được MLflow, sẽ thử lại", exc_info=True)
    finally:
        _connecting = False


def _ready() -> bool:
    """Chưa kết nối thì mở thread kết nối (cách nhau ít nhất một phút) và bỏ qua trace của câu này."""
    global _connecting, _last_attempt
    if _experiment_id:
        return True
    with _lock:
        if not _connecting and time.monotonic() - _last_attempt >= _RETRY_SECONDS:
            _connecting = True
            _last_attempt = time.monotonic()
            threading.Thread(target=_connect, name="mlflow-connect", daemon=True).start()
    return False


class TurnTrace:
    """Trace của một lượt hỏi. `hide_answer`: lượt có hồ sơ khách, ẩn mọi thứ model sinh ra."""

    def __init__(self, question: str, hide_answer: bool):
        import mlflow

        self._hide_answer = hide_answer
        self._root = mlflow.start_span_no_context(
            "chat_turn", span_type="CHAIN", inputs={"question": _mask(question)}, experiment_id=_experiment_id
        )

    def _model_text(self, text: str) -> str:
        return _HIDDEN if self._hide_answer and text else _mask(text)

    def _child(
        self, name: str, span_type: str, inputs: dict, outputs: dict, start_ns: int, attributes: dict | None = None
    ) -> None:
        import mlflow

        span = mlflow.start_span_no_context(
            name, span_type=span_type, parent_span=self._root, inputs=inputs, start_time_ns=start_ns,
            attributes=attributes,
        )
        span.end(outputs=outputs)

    def llm_round(
        self, messages: list[dict], tools: list[dict], tool_choice: str | dict, model: str,
        usage: UsageRecord | None, text: str, calls: list[ToolCall], start_ns: int,
    ) -> None:
        """Một lời gọi model chính: prompt đúng như đã gửi, chữ và lời gọi công cụ model trả về.

        Lượt có hồ sơ khách ẩn cả `messages`, vì trong đó có hồ sơ và lịch sử nhắc bệnh sử.
        """
        try:
            inputs = {
                "messages": _HIDDEN if self._hide_answer else _mask(messages),
                "tools": tools,
                "tool_choice": tool_choice,
            }
            outputs = {
                "text": self._model_text(text),
                "tool_calls": [{"name": c.name, "arguments": self._model_text(c.arguments)} for c in calls],
            }
            # Hai khoá chuẩn của MLflow để giao diện hiện model và cộng token cho cả trace.
            attributes = {"mlflow.llm.model": model}
            if usage:
                attributes["mlflow.chat.tokenUsage"] = {
                    "input_tokens": usage.input_tokens,
                    "output_tokens": usage.output_tokens,
                    "total_tokens": usage.input_tokens + usage.output_tokens,
                }
            self._child("llm", "LLM", inputs, outputs, start_ns, attributes)
        except Exception:
            logger.warning("Không ghi được span LLM", exc_info=True)

    def tool_call(self, call: ToolCall, result: str, refused: bool, start_ns: int) -> None:
        try:
            # Lượt có hồ sơ: đoạn tra được cũng do bệnh sử quyết định (ví dụ "thận trọng khi suy thận").
            result = _HIDDEN if self._hide_answer or call.name == CUSTOMER_TOOL else _mask(result)
            inputs = {"arguments": self._model_text(call.arguments)}
            self._child(call.name, "TOOL", inputs, {"result": result, "refused": refused}, start_ns)
        except Exception:
            logger.warning("Không ghi được span công cụ", exc_info=True)

    def end(self, answer: str, usage: list[dict], corpus_version: str | None, error: bool) -> None:
        try:
            self._root.end(
                outputs={"answer": self._model_text(answer)},
                attributes={"usage": usage, "corpusVersion": corpus_version},
                status="ERROR" if error else "OK",
            )
        except Exception:
            logger.warning("Không đóng được trace", exc_info=True)


def start_turn_trace(question: str, hide_answer: bool) -> TurnTrace | None:
    """None khi tắt, chưa kết nối được hoặc lỗi."""
    if not (RAG_CHAT_TRACE and MLFLOW_TRACKING_URI) or not _ready():
        return None
    try:
        return TurnTrace(question, hide_answer)
    except Exception:
        logger.warning("Không mở được trace", exc_info=True)
        return None
