"""Trích `key_facts` (ý bắt buộc phải có trong câu trả lời) cho một câu golden bằng LLM."""
from __future__ import annotations

import json
import logging

log = logging.getLogger(__name__)

_PROMPT = """Bạn chuẩn bị đáp án chấm điểm cho chatbot dược. Cho câu hỏi, câu trả lời chuẩn và ngữ cảnh (tờ hướng dẫn sử dụng).
Liệt kê 1 đến 5 ý bắt buộc phải có trong một câu trả lời đúng: liều, đơn vị, tần suất, đối tượng chống chỉ định,
tên thuốc/hoạt chất, mức độ tương tác. Mỗi ý ngắn gọn, giữ nguyên số, đơn vị và tên như trong ngữ cảnh, chỉ lấy ý
có trong ngữ cảnh.

Câu hỏi: {question}

Câu trả lời chuẩn: {answer}

Ngữ cảnh:
{context}

Chỉ trả về JSON dạng {{"key_facts": ["...", "..."]}}."""


def extract_key_facts(judge, question: str, answer: str, context: list[str]) -> list[str]:
    """Danh sách ý bắt buộc; LLM lỗi hoặc trả sai dạng thì trả [] (người duyệt tự điền) và ghi cảnh báo."""
    prompt = _PROMPT.format(question=question, answer=answer, context="\n---\n".join(context))
    try:
        text = judge.generate(prompt)
        start, end = text.find("{"), text.rfind("}")
        facts = json.loads(text[start:end + 1]).get("key_facts")
    except Exception:  # noqa: BLE001 - lỗi mạng/JSON đều không được làm mất câu đã sinh
        log.warning("Không trích được key_facts cho câu: %s", question, exc_info=True)
        return []
    if not isinstance(facts, list):
        return []
    return [str(f).strip() for f in facts if str(f).strip()][:5]
