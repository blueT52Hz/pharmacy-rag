"""Viết lại câu hỏi thành câu truy vấn tìm kiếm (tùy chọn, bật bằng query_rewrite.enabled trong YAML)."""
import logging

from rag.chat.openrouter_llm_client import complete_text
from rag.settings.prompt_files import load_text
from rag.settings.settings_models import Settings
from rag.chat.usage_record import UsageRecord

logger = logging.getLogger("pharmacy-rag.query-rewrite")


def rewrite_query(question: str, settings: Settings, usage: list[UsageRecord]) -> str:
    """Trả câu truy vấn đã viết lại; trả câu gốc nếu tắt, LLM lỗi hoặc kết quả rỗng."""
    config = settings.query_rewrite
    if not config.enabled:
        return question
    try:
        rewritten = complete_text(
            [
                {"role": "system", "content": load_text(settings, config.prompt_file)},
                {"role": "user", "content": question},
            ],
            config.model or settings.generation.model,
            0.0,  # viết lại truy vấn cần ổn định, không cần sáng tạo
            usage,
        ).strip()
    except Exception:  # viết lại hỏng thì tìm bằng câu gốc, không làm hỏng việc trả lời
        logger.warning("Viết lại câu hỏi thất bại, dùng câu gốc", exc_info=True)
        return question
    return rewritten or question
