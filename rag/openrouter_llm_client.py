"""Gọi LLM qua OpenRouter (API tương thích OpenAI), trả kết quả dạng stream."""
import logging
from typing import Iterator

from openai import OpenAI

from rag.config import LLM_MODEL, LLM_TEMPERATURE, OPENROUTER_API_KEY, OPENROUTER_BASE_URL
from rag.usage_record import UsageRecord

logger = logging.getLogger("base-rag.llm")

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if not OPENROUTER_API_KEY:
        raise RuntimeError("Thiếu OPENROUTER_API_KEY trong file .env")
    if _client is None:
        _client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=OPENROUTER_API_KEY)
    return _client


def _read_usage(usage) -> UsageRecord | None:
    """Lỗi đọc số liệu chỉ ghi log: không được làm hỏng câu trả lời."""
    try:
        cost = getattr(usage, "cost", None)  # OpenRouter: tính bằng credit, 1 credit = 1 USD
        return UsageRecord(
            kind="llm",
            model=LLM_MODEL,
            input_tokens=int(usage.prompt_tokens),
            output_tokens=int(usage.completion_tokens),
            cost_usd=None if cost is None else float(cost),
        )
    except (AttributeError, TypeError, ValueError):
        logger.warning("Không đọc được usage của LLM", exc_info=True)
        return None


def stream_chat(messages: list[dict], usage: list[UsageRecord] | None = None) -> Iterator[str]:
    """Yield từng đoạn text của câu trả lời; có `usage` thì thêm số liệu token / chi phí vào đó."""
    # `with`: người hỏi ngắt giữa chừng (generator bị đóng) thì đóng luôn kết nối tới LLM, không sinh tiếp token.
    with _get_client().chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=LLM_TEMPERATURE,
        stream=True,
        # OpenRouter luôn trả usage và bỏ qua cờ này; nhà cung cấp tương thích OpenAI khác thì cần.
        stream_options={"include_usage": True},
        extra_headers={"X-Title": "Baseline RAG hoi dap thuoc"},
    ) as stream:
        for event in stream:
            # Chunk mang usage có thể có hoặc không có `choices`.
            if usage is not None and getattr(event, "usage", None) is not None:
                record = _read_usage(event.usage)
                if record:
                    # Giữ số liệu mới nhất: có nhà cung cấp gửi usage cộng dồn ở nhiều chunk.
                    usage[:] = [u for u in usage if u.kind != "llm"] + [record]
            if event.choices and event.choices[0].delta.content:
                yield event.choices[0].delta.content
