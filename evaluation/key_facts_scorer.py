"""Chấm độ phủ `key_facts`: judge cho biết câu trả lời có nêu từng ý bắt buộc hay không. Import trễ."""
import logging

from rag.settings.settings_models import Settings

log = logging.getLogger(__name__)

ATTEMPTS = 3  # judge đôi khi trả JSON hỏng hoặc sai số phần tử: thử lại vài lần
_PROMPT = (
    "Bạn chấm một câu trả lời của trợ lý nhà thuốc.\n"
    "Câu hỏi: {question}\n"
    "Câu trả lời cần chấm:\n{answer}\n\n"
    "Danh sách ý bắt buộc (đánh số từ 1):\n{facts}\n\n"
    "Với từng ý, cho biết câu trả lời có nêu ý đó không (đúng nghĩa, không cần đúng từ). "
    "Nếu câu trả lời nêu điều trái với ý đó thì tính là không. "
    "Trả về JSON {{\"covered\": [true hoặc false cho từng ý, đúng thứ tự, đúng {count} phần tử]}}."
)


def score_key_facts(cases: list[dict], settings: Settings) -> list[float | None]:
    """cases: [{question, answer, key_facts}]. Trả tỉ lệ ý được nêu (0..1) cho từng câu; None nếu judge lỗi."""
    from pydantic import BaseModel

    from evaluation.deepeval_scorer import _judge_class

    class Verdicts(BaseModel):
        covered: list[bool]

    judge = _judge_class()(settings.evaluation.judge_model, 0)
    scores: list[float | None] = []
    for case in cases:
        facts = case["key_facts"]
        prompt = _PROMPT.format(
            question=case["question"], answer=case["answer"] or "(trống)", count=len(facts),
            facts="\n".join(f"{n}. {fact}" for n, fact in enumerate(facts, start=1)),
        )
        score = None
        for attempt in range(1, ATTEMPTS + 1):
            try:
                covered = judge.generate(prompt, Verdicts).covered
                if len(covered) == len(facts):
                    score = sum(covered) / len(facts)
                    break
            except Exception:  # noqa: BLE001
                log.warning("Judge key_facts lỗi (lần %d/%d) ở %r", attempt, ATTEMPTS, case["question"][:80])
        scores.append(score)
    return scores
