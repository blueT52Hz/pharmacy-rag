"""ToolExecutor ghi lại từng lời gọi tool (tên, tham số, kết quả) để eval chấm `tools_called`.

Sự kiện `tool-start` của vòng chat không có tham số, nên bọc ở đây thay vì sửa code production.
"""
import json

from rag.chat.chat_turn_context import ChatTurnContext
from rag.chat.openrouter_llm_client import ToolCall
from rag.chat.tool_executor import ToolExecutor, ToolOutcome


TOOL_OUTPUT_MAX_CHARS = 4000  # cắt nội dung kết quả tool khi ghi (đủ cho judge, không phình file kết quả)


class RecordingToolExecutor(ToolExecutor):
    def __init__(self, pipeline):
        super().__init__(pipeline)
        # Mỗi phần tử: {name, input_parameters, ok, error, output}, theo thứ tự gọi.
        self.calls: list[dict] = []

    def run(self, call: ToolCall, turn: ChatTurnContext) -> ToolOutcome:
        outcome = super().run(call, turn)
        try:
            arguments = json.loads(call.arguments or "{}")
            if not isinstance(arguments, dict):
                raise ValueError
        except ValueError:
            arguments = {"_raw": call.arguments}  # JSON hỏng: giữ nguyên chuỗi
        event = outcome.event  # tool tìm kiến thức không có event (kết quả nằm ở turn.sources)
        self.calls.append({
            "name": call.name,
            "input_parameters": arguments,
            "ok": event.get("ok") if event else None,
            "error": event.get("error") if event else None,
            "output": outcome.content[:TOOL_OUTPUT_MAX_CHARS],  # Tool Result Handling cần nội dung tool đã trả
        })
        return outcome
