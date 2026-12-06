"""Chấm điểm: RAGAS, DeepEval và tỉ lệ từ chối. Samples: dict {question, answer, contexts, ground_truth}."""
from rag.settings.settings_models import Settings

REFUSAL_PHRASE = "Không tìm thấy thông tin này trong dữ liệu"


def score_ragas(samples: list[dict], settings: Settings) -> dict[str, float]:
    from evaluation.ragas_scorer import ragas_scores
    return ragas_scores(samples, settings)


def score_deepeval(samples: list[dict], settings: Settings) -> dict[str, float]:
    from evaluation.deepeval_scorer import deepeval_scores
    return deepeval_scores(samples, settings)


def refusal_rate(answers: list[str]) -> float:
    """Tỉ lệ câu trả lời chứa cụm từ chối; danh sách rỗng trả 0.0."""
    if not answers:
        return 0.0
    return sum(REFUSAL_PHRASE in answer for answer in answers) / len(answers)
