"""Rào chắn: judge không được là model sinh câu trả lời (tránh tự chấm mình)."""
from rag.settings.settings_models import Settings


def assert_judge_differs(settings: Settings) -> None:
    """SystemExit nếu judge trùng model sinh (so sánh không phân biệt hoa thường và khoảng trắng)."""
    judge = settings.evaluation.judge_model.strip().lower()
    generation = settings.generation.model.strip().lower()
    if judge == generation:
        raise SystemExit(
            f"Judge ({settings.evaluation.judge_model}) trùng model sinh ({settings.generation.model}): "
            "đổi evaluation.judge_model trong YAML sang model khác để không tự chấm mình."
        )
