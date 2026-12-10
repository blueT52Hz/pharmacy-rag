"""Semantic router: hỏi Jev (OpenRouter Decisions API) hai câu Noul trước khi truy xuất và gọi LLM."""
import logging
import time
from dataclasses import dataclass
from typing import Literal

import httpx

from rag.chat.chat_turn_context import ChatTurnContext
from rag.chat.usage_record import UsageRecord
from rag.config import OPENROUTER_API_KEY
from rag.settings.prompt_files import load_yaml
from rag.settings.settings_models import RouterSettings, Settings

logger = logging.getLogger("pharmacy-rag.router")

_QUESTION_IDS = ("unsafe", "in_scope")
_REPLIES = {
    "unsafe": "Tôi không thể hỗ trợ yêu cầu này. Nếu có người đang gặp nguy hiểm, hãy gọi cấp cứu 115.",
    "out_of_scope": "Tôi chỉ hỗ trợ công việc của nhà thuốc: thuốc, tương tác, hàng hoá, tồn kho và hồ sơ khách.",
}


@dataclass(frozen=True)
class RouteDecision:
    verdict: Literal["allow", "unsafe", "out_of_scope"]
    unsafe: float | None = None
    in_scope: float | None = None
    error: bool = False  # gọi Jev hỏng, câu được cho qua

    @property
    def reply(self) -> str | None:
        """Câu trả lời cố định khi chặn hoặc từ chối; None = chạy tiếp như bình thường."""
        return _REPLIES.get(self.verdict)


def build_router_state(turn: ChatTurnContext, config: RouterSettings) -> dict:
    """Chỉ gửi câu hỏi, vài lượt gần nhất và tên thuốc được @; không gửi giỏ hàng hay hồ sơ khách."""
    recent = turn.history[-2 * config.history_turns:] if config.history_turns > 0 else []
    # Câu trả lời dài giữ phần cuối: câu bot hỏi lại ("loại 5g hay 10g?") nằm ở đó.
    previous = [
        {
            "role": message["role"],
            "content": message["content"][-config.answer_max_chars:]
            if message["role"] == "assistant"
            else message["content"],
        }
        for message in recent
        if message["content"]
    ]
    state: dict = {"current_message": turn.question, "previous_turns": previous}
    drugs = [product["name"] for product in turn.context.get("mentions") or []]
    if drugs:
        state["mentioned_drugs"] = drugs
    if turn.command:
        state["command"] = turn.command
    return state


def _probability(answers: dict, question_id: str) -> float | None:
    answer = answers.get(question_id) or {}
    # `refusal` hoặc thiếu câu trả lời: coi như không có ý kiến.
    return answer.get("noul") if answer.get("type") == "noul" else None


def _decide(unsafe: float | None, in_scope: float | None, config: RouterSettings) -> RouteDecision:
    verdict = "allow"
    if unsafe is not None and unsafe >= config.unsafe_threshold:
        verdict = "unsafe"
    elif in_scope is not None and in_scope <= config.in_scope_threshold:
        verdict = "out_of_scope"
    return RouteDecision(verdict, unsafe, in_scope)


def _record_usage(turn: ChatTurnContext, model: str, usage: dict) -> None:
    try:
        turn.usage.append(
            UsageRecord("llm", model, usage["input_tokens"], usage["output_tokens"], usage.get("cost"))
        )
    except Exception:  # số liệu hỏng không được làm hỏng quyết định
        logger.warning("Không đọc được usage của router", exc_info=True)


def route_question(turn: ChatTurnContext, settings: Settings) -> RouteDecision:
    """Tắt hoặc lỗi thì cho qua: chỉ dẫn hệ thống của LLM vẫn là lớp bảo vệ thứ hai."""
    config = settings.router
    if not config.enabled:
        return RouteDecision("allow")
    started = time.perf_counter()
    try:
        questions = load_yaml(settings, config.questions_file)
        response = httpx.post(
            config.url,
            headers={"Authorization": f"Bearer {OPENROUTER_API_KEY}"},
            json={
                "model": config.model,
                "state": build_router_state(turn, config),
                "questions": {qid: {"type": "noul", **questions[qid]} for qid in _QUESTION_IDS},
            },
            timeout=config.timeout_s,
        )
        response.raise_for_status()
        body = response.json()
        _record_usage(turn, config.model, body.get("usage") or {})
        decision = _decide(*(_probability(body["answers"], qid) for qid in _QUESTION_IDS), config)
    except Exception:
        logger.warning("Router lỗi, cho câu đi tiếp", exc_info=True)
        return RouteDecision("allow", error=True)
    logger.info(
        "route=%s unsafe=%s in_scope=%s ms=%.0f",
        decision.verdict, decision.unsafe, decision.in_scope, (time.perf_counter() - started) * 1000,
    )
    return decision
