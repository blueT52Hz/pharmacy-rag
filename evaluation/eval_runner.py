"""Runner eval: chạy một Golden qua vòng agent đủ 4 tool, trên backend thật của stack eval.

Gọi trực tiếp `run_tool_loop` trong tiến trình (không qua `/chat`). Không chấm điểm: chỉ thu bài làm
(`RunResult`) cho PHA-83. Một câu lỗi được ghi vào `error`, không ném.
"""
from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field

from evaluation.recording_tool_executor import RecordingToolExecutor
from evaluation.tool_ticket import TicketSource
from rag.chat.chat_turn_context import ChatTurnContext
from rag.chat.tool_definitions import INTERACTION_TOOL, KNOWLEDGE_TOOL, PRODUCT_TOOL, STOCK_TOOL
from rag.chat.tool_loop import run_tool_loop
from rag.retrieval.rag_pipeline import RagPipeline
from rag.settings.settings_models import Settings

ALL_TOOLS = (KNOWLEDGE_TOOL, PRODUCT_TOOL, STOCK_TOOL, INTERACTION_TOOL)
ERROR_MAX_CHARS = 500
SESSION_EXPIRED = "Phiên làm việc đã hết hạn"  # câu BackendToolClient trả khi backend từ chối vé (HTTP 401)


@dataclass
class RunResult:
    actual_output: str = ""
    retrieval_context: list[str] = field(default_factory=list)  # gồm cả đoạn tổng quan
    doc_ids: list[str] = field(default_factory=list)  # doc_id các đoạn đã truy xuất, theo thứ tự, không trùng
    tools_called: list[dict] = field(default_factory=list)  # {name, input_parameters, ok, error}
    usage: list[dict] = field(default_factory=list)
    latency_s: float = 0.0
    error: str | None = None
    corpus_version: str | None = None


def _meta(golden) -> dict:
    return golden.additional_metadata or {}


class EvalRunner:
    def __init__(self, pipeline: RagPipeline, settings: Settings, tickets: TicketSource):
        self.pipeline = pipeline
        self.tickets = tickets
        # Luôn bật đủ 4 tool: expected_tools của golden giả định đủ bộ, thiếu tool làm điểm lệch theo cấu hình eval.
        self.settings = dataclasses.replace(
            settings, generation=dataclasses.replace(settings.generation, enabled_tools=ALL_TOOLS))

    def run(self, golden) -> RunResult:
        meta = _meta(golden)
        result = RunResult()
        executor = RecordingToolExecutor(self.pipeline)
        turn = None
        started = time.perf_counter()
        try:
            turn = ChatTurnContext(
                question=golden.input.strip(),
                history=meta.get("history") or [],
                context={"mentions": meta.get("mentions") or [], "earlierMentions": [], "cart": meta.get("cart") or []},
                command=meta.get("command"),
                ticket=self.tickets.new_ticket(),
                top_k=self.settings.retrieval.top_k,
            )
            for event, data in run_tool_loop(turn, executor, self.settings):
                if event == "delta":
                    result.actual_output += data["text"]
        except Exception as exc:  # noqa: BLE001 - một câu lỗi không được dừng cả lượt chạy
            result.error = f"{type(exc).__name__}: {exc}"[:ERROR_MAX_CHARS]
        result.latency_s = time.perf_counter() - started
        result.tools_called = executor.calls
        # Phiên eval bị thu hồi/hết hạn giữa chừng (vd có người đăng nhập tài khoản eval): tool trả 401 chỉ là
        # `ok: False` nên phải đánh dấu lỗi, kẻo câu bị chấm như thể hệ thống trả lời sai.
        if not result.error and any(c.get("error") == SESSION_EXPIRED for c in executor.calls):
            result.error = "Phiên tài khoản eval hết hạn hoặc bị thu hồi khi gọi tool (xem tools_called)"
        if turn is not None:
            result.retrieval_context = [chunk.text for chunk in turn.sources]
            result.doc_ids = list(dict.fromkeys(chunk.doc_id for chunk in turn.sources))
            result.usage = [record.to_dict() for record in turn.usage]
            result.corpus_version = turn.corpus_version
        return result


def to_test_case(golden, result: RunResult):
    """`deepeval.test_case.LLMTestCase` cho PHA-83 (import trễ để module nhẹ khi không chấm)."""
    from deepeval.test_case import LLMTestCase, ToolCall

    return LLMTestCase(
        input=golden.input,
        actual_output=result.actual_output,
        expected_output=golden.expected_output,
        context=golden.context or None,
        retrieval_context=result.retrieval_context or None,
        tools_called=[ToolCall(name=t["name"], input_parameters=t["input_parameters"], output=t.get("output"))
                      for t in result.tools_called] or None,
        expected_tools=golden.expected_tools or None,
        metadata=golden.additional_metadata,  # LLMTestCase (deepeval 4.3.7) dùng `metadata`, không có `additional_metadata`
    )
