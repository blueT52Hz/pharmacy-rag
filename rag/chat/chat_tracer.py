"""Ghi trace mỗi câu hỏi lên MLflow, đã che dữ liệu khách.

Mọi lỗi của MLflow chỉ ghi log: không được làm hỏng hay làm chậm câu trả lời. Trace gửi nền; kết nối lần đầu cũng
chạy ở thread riêng. Span truyền cha tường minh vì generator SSE đổi thread giữa các lần `next`.
"""
import logging
import os
import re
import threading
import time
from typing import TYPE_CHECKING

from rag.chat.openrouter_llm_client import ToolCall
from rag.chat.sse_payloads import DEBUG_MAX_CHARS
from rag.chat.tool_definitions import CUSTOMER_TOOL
from rag.chat.usage_record import UsageRecord
from rag.config import MLFLOW_TRACKING_URI, RAG_CHAT_TRACE
from rag.retrieval.context_grade_record import GradeRecord
from rag.settings.settings_models import RouterSettings

if TYPE_CHECKING:  # chỉ dùng cho chú thích kiểu
    from rag.chat.semantic_router import RouteDecision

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


def _model_attributes(model: str, usage: UsageRecord | None) -> dict:
    """Hai khoá chuẩn của MLflow để giao diện hiện model và cộng token cho cả trace."""
    attributes = {"mlflow.llm.model": model}
    if usage:
        attributes["mlflow.chat.tokenUsage"] = {
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "total_tokens": usage.input_tokens + usage.output_tokens,
        }
    return attributes


def _jev_attributes(model: str, usage: UsageRecord | None) -> dict:
    """Span router và chấm ngữ cảnh ghi thêm chi phí OpenRouter trả về."""
    attributes = _model_attributes(model, usage)
    if usage and usage.cost_usd is not None:
        attributes["costUsd"] = usage.cost_usd
    return attributes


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

    def _start_child(
        self, name: str, span_type: str, inputs: dict, start_ns: int, attributes: dict | None = None, parent=None
    ):
        """Mở span con (mặc định của span gốc); nơi gọi tự `end`."""
        import mlflow

        return mlflow.start_span_no_context(
            name, span_type=span_type, parent_span=parent or self._root, inputs=inputs, start_time_ns=start_ns,
            attributes=attributes,
        )

    def _child(
        self, name: str, span_type: str, inputs: dict, outputs: dict, start_ns: int, attributes: dict | None = None
    ) -> None:
        self._start_child(name, span_type, inputs, start_ns, attributes).end(outputs=outputs)

    def router(
        self, question: str, decision: "RouteDecision", config: RouterSettings, usage: UsageRecord | None,
        start_ns: int,
    ) -> None:
        """Quyết định của semantic router. Không ghi `state` gửi Jev, vì trong đó có câu trả lời cũ."""
        try:
            outputs = {
                "decision": decision.verdict,
                "unsafe": decision.unsafe,
                "inScope": decision.in_scope,
                "unsafeThreshold": config.unsafe_threshold,
                "inScopeThreshold": config.in_scope_threshold,
                "error": decision.error,
            }
            attributes = _jev_attributes(config.model, usage)
            self._child("router", "GUARDRAIL", {"question": _mask(question)}, outputs, start_ns, attributes)
        except Exception:
            logger.warning("Không ghi được span router", exc_info=True)

    def _context_grade(self, record: GradeRecord, parent) -> None:
        """Điểm từng đoạn của một lần chấm. Lượt có hồ sơ khách ẩn nguồn và mục, vì chúng có thể lộ bệnh sử."""
        try:
            passages = [
                {
                    "source": _HIDDEN if self._hide_answer else _mask(passage.source),
                    "section": _HIDDEN if self._hide_answer else _mask(passage.section),
                    "score": passage.score,
                    "confidence": passage.confidence,
                    "kept": passage.kept,
                }
                for passage in record.passages
            ]
            outputs = {
                "minScore": record.min_score,
                "rerank": record.rerank,
                "errors": record.errors,
                "passages": passages,
            }
            attributes = _jev_attributes(record.model, record.usage)
            span = self._start_child("context_grade", "RERANKER", {}, record.start_ns, attributes, parent)
            span.end(outputs=outputs, end_time_ns=record.end_ns)  # thời điểm chấm xong, không phải lúc ghi
        except Exception:
            logger.warning("Không ghi được span chấm ngữ cảnh", exc_info=True)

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
            self._child("llm", "LLM", inputs, outputs, start_ns, _model_attributes(model, usage))
        except Exception:
            logger.warning("Không ghi được span LLM", exc_info=True)

    def tool_call(
        self, call: ToolCall, result: str, refused: bool, start_ns: int, grades: list[GradeRecord] | None = None
    ) -> None:
        """Span công cụ; các lần chấm ngữ cảnh diễn ra trong lời gọi này nằm bên trong nó."""
        try:
            # Lượt có hồ sơ: đoạn tra được cũng do bệnh sử quyết định (ví dụ "thận trọng khi suy thận").
            result = _HIDDEN if self._hide_answer or call.name == CUSTOMER_TOOL else _mask(result)
            inputs = {"arguments": self._model_text(call.arguments)}
            span = self._start_child(call.name, "TOOL", inputs, start_ns)
            for record in grades or []:
                self._context_grade(record, span)
            span.end(outputs={"result": result, "refused": refused})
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
