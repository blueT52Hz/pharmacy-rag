"""Vòng LLM <-> công cụ của một lượt hỏi, sinh ra các sự kiện (tên, dữ liệu) để gửi về backend."""
import time
from typing import Iterator

from rag.chat.chat_messages import build_messages
from rag.chat.chat_turn_context import ChatTurnContext
from rag.chat.openrouter_llm_client import ToolCall, stream_completion
from rag.chat.semantic_router import route_question
from rag.settings.settings_models import Settings
from rag.chat.sse_payloads import to_source, to_tool_debug
from rag.chat.tool_definitions import KNOWLEDGE_TOOL, TOOL_LABELS, build_tool_choice, build_tools
from rag.chat.tool_executor import ToolExecutor
from rag.retrieval.context_grade_record import GradeRecord

_EMPTY_ANSWER = "Tôi chưa soạn được câu trả lời, vui lòng hỏi lại."
# Model hay tra kiến thức nhiều lần cho từng hoạt chất và ăn hết lượt, không còn lượt cho de_xuat_thuoc.
_MAX_KNOWLEDGE_CALLS = 2
_KNOWLEDGE_LIMIT = "Đã hết lượt tra kiến thức cho câu hỏi này. Dùng kết quả đã có và làm bước tiếp theo."
# Chỉ hiện trong debug: lời gọi bị cắt không có message trả lời gửi cho model.
_TOOL_LIMIT = "Đã hết lượt gọi công cụ, lời gọi này không được chạy."
# Phải chứa đúng cụm `evaluation.metrics.REFUSAL_PHRASE` để eval nhận ra câu từ chối.
_NO_DATA_REPLY = "Không tìm thấy thông tin này trong dữ liệu của kho kiến thức nhà thuốc."


def _split_calls(calls: list[ToolCall], knowledge_used: int) -> tuple[list[ToolCall], list[ToolCall]]:
    """Tách lời gọi được chạy và lời gọi tra kiến thức vượt giới hạn."""
    allowed: list[ToolCall] = []
    refused: list[ToolCall] = []
    for call in calls:
        if call.name != KNOWLEDGE_TOOL:
            allowed.append(call)
        elif knowledge_used < _MAX_KNOWLEDGE_CALLS:
            knowledge_used += 1
            allowed.append(call)
        else:
            refused.append(call)
    return allowed, refused


def _assistant_message(text: str, calls: list[ToolCall]) -> dict:
    return {
        "role": "assistant",
        "content": text or None,
        "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}} for c in calls
        ],
    }


def _report_call(
    turn: ChatTurnContext, call: ToolCall, result: str, refused: bool = False, start_ns: int | None = None,
    grades: list[GradeRecord] | None = None,
) -> Iterator[tuple[str, dict]]:
    """Báo một lời gọi công cụ cho trace MLflow và cho khối Debug (chỉ phát sự kiện khi `turn.debug`)."""
    if turn.trace:
        turn.trace.tool_call(call, result, refused, start_ns or time.time_ns(), grades)
    if turn.debug:
        yield "tool-debug", to_tool_debug(call, result, refused)


def run_tool_loop(turn: ChatTurnContext, executor: ToolExecutor, settings: Settings) -> Iterator[tuple[str, dict]]:
    router_start_ns = time.time_ns()
    router_usage_before = len(turn.usage)
    decision = route_question(turn, settings)
    if turn.trace and settings.router.enabled:  # ghi trước nhánh trả lời sẵn, để câu bị chặn vẫn có span
        record = turn.usage[router_usage_before] if len(turn.usage) > router_usage_before else None
        turn.trace.router(turn.question, decision, settings.router, record, router_start_ns)
    if decision.reply:  # bị chặn hoặc ngoài phạm vi: dừng trước khi truy xuất và gọi LLM
        yield "delta", {"text": decision.reply}
        return
    generation = settings.generation
    tools = build_tools(settings, turn.context)
    messages = build_messages(turn, settings)
    choice = build_tool_choice(turn.command, turn.context, generation.enabled_tools)
    calls_used = 0
    knowledge_used = 0
    answered = False
    used_other_tool = False
    while True:
        if calls_used >= generation.max_tool_calls:
            choice = "none"  # hết lượt công cụ: model phải trả lời
        text = ""
        calls: list[ToolCall] = []
        round_start_ns = time.time_ns()
        usage_before = len(turn.usage)
        for kind, value in stream_completion(messages, tools, choice, turn.usage, generation):
            if kind == "text":
                # Chữ của vòng sau tách đoạn với chữ đã hiện ở vòng trước.
                separator = "\n\n" if answered and not text else ""
                text += value
                yield "delta", {"text": separator + value}
            else:
                calls = value
        answered = answered or bool(text)
        if turn.trace:
            # Gọi trước khi nối thêm vào `messages`, nên đây đúng là prompt của vòng này.
            record = turn.usage[usage_before] if len(turn.usage) > usage_before else None
            turn.trace.llm_round(messages, tools, choice, generation.model, record, text, calls, round_start_ns)
        if not calls or choice == "none":
            for call in calls:
                yield from _report_call(turn, call, _TOOL_LIMIT, refused=True)
            break
        # Mỗi tool_call nêu trong message phải có message trả lời, nên chỉ giữ số còn được chạy.
        allowed, refused = _split_calls(calls, knowledge_used)
        budget = generation.max_tool_calls - calls_used
        allowed, over_budget = allowed[:budget], allowed[budget:]
        messages.append(_assistant_message(text, allowed + refused))
        outcomes = []
        for call in allowed:
            used_other_tool = used_other_tool or call.name != KNOWLEDGE_TOOL
            yield "tool-start", {"callId": call.id, "name": call.name, "label": TOOL_LABELS.get(call.name, "Đang xử lý...")}
            call_start_ns = time.time_ns()
            graded_before = len(turn.grade_log)
            outcome = executor.run(call, turn)
            outcomes.append(outcome)
            yield from _report_call(
                turn, call, outcome.content, start_ns=call_start_ns, grades=turn.grade_log[graded_before:]
            )
            if outcome.event is not None:
                yield "tool-result", {"callId": call.id, "name": call.name, **outcome.event}
            if outcome.sources_changed:
                sources = [to_source(chunk, turn.corpus_version) for chunk in turn.sources]
                yield "sources", {"sources": sources}
            messages.append({"role": "tool", "tool_call_id": call.id, "content": outcome.content})
        # Phát trước nhánh từ chối bên dưới, vì nhánh đó kết thúc lượt luôn.
        for call in refused:
            yield from _report_call(turn, call, _KNOWLEDGE_LIMIT, refused=True)
        for call in over_budget:
            yield from _report_call(turn, call, _TOOL_LIMIT, refused=True)
        # Lượt chỉ tra kiến thức và không có đoạn nào đạt: từ chối, không gọi LLM thêm.
        if not used_other_tool and not turn.sources and outcomes and all(o.no_context for o in outcomes):
            yield "delta", {"text": ("\n\n" if answered else "") + _NO_DATA_REPLY}
            return
        for call in refused:
            messages.append({"role": "tool", "tool_call_id": call.id, "content": _KNOWLEDGE_LIMIT})
        # Vòng chỉ toàn lời gọi bị từ chối vẫn tính một lượt, để vòng lặp luôn dừng.
        calls_used += len(allowed) or 1
        knowledge_used += sum(call.name == KNOWLEDGE_TOOL for call in allowed)
        if knowledge_used >= _MAX_KNOWLEDGE_CALLS:
            # Bỏ khỏi danh sách tool; chỉ giữ nguyên khi đó là tool duy nhất (API không nhận danh sách rỗng).
            tools = [t for t in tools if t["function"]["name"] != KNOWLEDGE_TOOL] or tools
        choice = "auto"
    if not answered:
        yield "delta", {"text": _EMPTY_ANSWER}
