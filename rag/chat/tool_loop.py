"""Vòng LLM <-> công cụ của một lượt hỏi, sinh ra các sự kiện (tên, dữ liệu) để gửi về backend."""
from typing import Iterator

from rag.chat.chat_messages import build_messages
from rag.chat.chat_turn_context import ChatTurnContext
from rag.chat.openrouter_llm_client import ToolCall, stream_completion
from rag.settings.settings_models import Settings
from rag.chat.sse_payloads import to_source
from rag.chat.tool_definitions import TOOL_LABELS, build_tool_choice, build_tools
from rag.chat.tool_executor import ToolExecutor

_EMPTY_ANSWER = "Tôi chưa soạn được câu trả lời, vui lòng hỏi lại."


def _assistant_message(text: str, calls: list[ToolCall]) -> dict:
    return {
        "role": "assistant",
        "content": text or None,
        "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}} for c in calls
        ],
    }


def run_tool_loop(turn: ChatTurnContext, executor: ToolExecutor, settings: Settings) -> Iterator[tuple[str, dict]]:
    generation = settings.generation
    tools = build_tools(settings, turn.context)
    messages = build_messages(turn, settings)
    choice = build_tool_choice(turn.command, turn.context, generation.enabled_tools)
    calls_used = 0
    answered = False
    while True:
        if calls_used >= generation.max_tool_calls:
            choice = "none"  # hết lượt công cụ: model phải trả lời
        text = ""
        calls: list[ToolCall] = []
        for kind, value in stream_completion(messages, tools, choice, turn.usage, generation):
            if kind == "text":
                # Chữ của vòng sau tách đoạn với chữ đã hiện ở vòng trước.
                separator = "\n\n" if answered and not text else ""
                text += value
                yield "delta", {"text": separator + value}
            else:
                calls = value
        answered = answered or bool(text)
        if not calls or choice == "none":
            break
        # Mỗi tool_call nêu trong message phải có message trả lời, nên chỉ giữ số còn được chạy.
        calls = calls[: generation.max_tool_calls - calls_used]
        messages.append(_assistant_message(text, calls))
        for call in calls:
            yield "tool-start", {"callId": call.id, "name": call.name, "label": TOOL_LABELS.get(call.name, "Đang xử lý...")}
            outcome = executor.run(call, turn)
            if outcome.event is not None:
                yield "tool-result", {"callId": call.id, "name": call.name, **outcome.event}
            if outcome.sources_changed:
                sources = [to_source(chunk, turn.corpus_version) for chunk in turn.sources]
                yield "sources", {"sources": sources}
            messages.append({"role": "tool", "tool_call_id": call.id, "content": outcome.content})
        calls_used += len(calls)
        choice = "auto"
    if not answered:
        yield "delta", {"text": _EMPTY_ANSWER}
