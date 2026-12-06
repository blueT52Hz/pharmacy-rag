"""Gọi LLM qua OpenRouter (API tương thích OpenAI) có công cụ, trả kết quả dạng stream."""
import logging
from dataclasses import dataclass
from typing import Iterator

from openai import OpenAI

from rag.config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL
from rag.settings.settings_models import GenerationSettings
from rag.chat.usage_record import UsageRecord

logger = logging.getLogger("base-rag.llm")

_client: OpenAI | None = None


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON do model sinh, chưa kiểm


def _get_client() -> OpenAI:
    global _client
    if not OPENROUTER_API_KEY:
        raise RuntimeError("Thiếu OPENROUTER_API_KEY trong file .env")
    if _client is None:
        _client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=OPENROUTER_API_KEY)
    return _client


def _read_usage(usage, model: str) -> UsageRecord | None:
    """Lỗi đọc số liệu chỉ ghi log: không được làm hỏng câu trả lời."""
    try:
        cost = getattr(usage, "cost", None)  # OpenRouter: tính bằng credit, 1 credit = 1 USD
        return UsageRecord(
            kind="llm",
            model=model,
            input_tokens=int(usage.prompt_tokens),
            output_tokens=int(usage.completion_tokens),
            cost_usd=None if cost is None else float(cost),
        )
    except (AttributeError, TypeError, ValueError):
        logger.warning("Không đọc được usage của LLM", exc_info=True)
        return None


def _collect_tool_call(calls: dict[int, ToolCall], delta) -> None:
    """Một lời gọi công cụ đến thành nhiều mảnh, ghép theo `index`."""
    call = calls.setdefault(delta.index, ToolCall(id="", name="", arguments=""))
    if delta.id:
        call.id = delta.id
    if delta.function:
        call.name = call.name or delta.function.name or ""  # tên đến trọn trong một mảnh, có nơi gửi lặp lại
        call.arguments += delta.function.arguments or ""


def complete_text(messages: list[dict], model: str, temperature: float, usage: list[UsageRecord]) -> str:
    """Một lời gọi model không stream, không công cụ; thêm một bản ghi usage. Lỗi mạng/API để bên gọi xử lý."""
    response = _get_client().chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        extra_headers={"X-Title": "Baseline RAG hoi dap thuoc"},
    )
    record = _read_usage(response.usage, model)
    if record:
        usage.append(record)
    return response.choices[0].message.content or ""


def stream_completion(
    messages: list[dict], tools: list[dict], tool_choice: str | dict, usage: list[UsageRecord],
    generation: GenerationSettings,
) -> Iterator[tuple[str, object]]:
    """Một lời gọi model: yield ("text", str) khi chữ về, cuối cùng ("tool_calls", list[ToolCall]) nếu có.

    Mỗi lần gọi thêm một bản ghi usage của riêng nó.
    """
    calls: dict[int, ToolCall] = {}
    record: UsageRecord | None = None
    try:
        params = {"max_tokens": generation.max_tokens} if generation.max_tokens is not None else {}
        # `with`: người hỏi ngắt giữa chừng (generator bị đóng) thì đóng luôn kết nối tới LLM, không sinh tiếp token.
        with _get_client().chat.completions.create(
            model=generation.model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            temperature=generation.temperature,
            stream=True,
            # OpenRouter luôn trả usage và bỏ qua cờ này; nhà cung cấp tương thích OpenAI khác thì cần.
            stream_options={"include_usage": True},
            extra_headers={"X-Title": "Baseline RAG hoi dap thuoc"},
            **params,
        ) as stream:
            for event in stream:
                # Chunk mang usage có thể có hoặc không có `choices`; giữ số liệu mới nhất vì có nơi gửi cộng dồn.
                if getattr(event, "usage", None) is not None:
                    record = _read_usage(event.usage, generation.model) or record
                if not event.choices:
                    continue
                delta = event.choices[0].delta
                for part in delta.tool_calls or []:
                    _collect_tool_call(calls, part)
                if delta.content:
                    yield "text", delta.content
    finally:
        if record:
            usage.append(record)
    if calls:
        ordered = [calls[index] for index in sorted(calls)]
        for number, call in enumerate(ordered):
            call.id = call.id or f"call_{number}"
        yield "tool_calls", ordered
