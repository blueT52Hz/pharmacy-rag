"""Chọn metric DeepEval nào cho loại câu nào và dựng metric. Import `deepeval` trễ.

API đã đối chiếu với deepeval==4.3.7 (venv của repo), tất cả chạy trên LLMTestCase thường, không cần trace:
- ContextualRelevancy/Precision: INPUT, RETRIEVAL_CONTEXT (Precision cần thêm EXPECTED_OUTPUT).
- Hallucination: dùng `context` (không phải `retrieval_context`).
- ToolCorrectness: so tên tool bằng code (model chỉ dùng cho `reason`); ArgumentCorrectness: INPUT, TOOLS_CALLED.
- TaskCompletion: INPUT, ACTUAL_OUTPUT (LLM tự trích nhiệm vụ). GEval: không có `include_reason`.
- `LLMTestCaseParams` đã deprecated, đổi tên thành `SingleTurnParams`.
"""
from __future__ import annotations

import hashlib
from typing import Any, Callable

from evaluation.custom_criteria import DOSE_UNIT_CRITERIA, REFUSAL_CRITERIA, TOOL_RESULT_CRITERIA

# Tăng số khi đổi cách dựng/tiêu chí của metric: nằm trong khóa cache nên điểm cũ không bị dùng lại.
METRIC_VERSION = {
    "answer_relevancy": 1, "faithfulness": 1, "context_precision": 1, "context_recall": 1, "context_relevancy": 1,
    "hallucination": 1, "dose_unit": 2, "refusal_correct": 1, "tool_correctness": 1, "argument_correctness": 1,
    "task_completion": 1, "tool_result_handling": 1,
}
# Metric cần ngữ cảnh truy xuất; câu không truy xuất được thì điều phối chấm 0.0 thay vì để lỗi judge.
RETRIEVAL_DEPENDENT = ("faithfulness", "context_precision", "context_recall", "context_relevancy")


def cache_salt() -> str:
    """Băm tiêu chí G-Eval + phiên bản deepeval: sửa tiêu chí hay nâng deepeval (đổi prompt nội bộ) thì khóa cache đổi,
    không cần nhớ tăng METRIC_VERSION cho phần này."""
    from importlib.metadata import version

    text = "\x1f".join([DOSE_UNIT_CRITERIA, REFUSAL_CRITERIA, TOOL_RESULT_CRITERIA, version("deepeval")])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def metric_kind(golden) -> str:
    """knowledge | dose | refusal | tool, theo `answerable` và `type` của golden."""
    meta = golden.additional_metadata or {}
    if not meta.get("answerable", True):
        return "refusal"
    if meta.get("type") == "tool_backend":
        return "tool"
    return "dose" if meta.get("type") == "lieu_dung" else "knowledge"


def _params():
    try:
        from deepeval.test_case import SingleTurnParams as Params
    except ImportError:  # bản cũ hơn
        from deepeval.test_case import LLMTestCaseParams as Params
    return Params


def _geval(judge, name: str, criteria: str, params: list) -> Callable[[], Any]:
    from deepeval.metrics import GEval

    return lambda: GEval(name=name, criteria=criteria, evaluation_params=params, model=judge, async_mode=False)


def metric_makers(kind: str, judge, case) -> dict[str, Callable[[], Any]]:
    """Tên metric -> hàm dựng metric. `case` là LLMTestCase: metric thiếu dữ liệu bắt buộc thì không có trong kết quả."""
    from deepeval.metrics import (
        AnswerRelevancyMetric, ArgumentCorrectnessMetric, ContextualPrecisionMetric, ContextualRecallMetric,
        ContextualRelevancyMetric, FaithfulnessMetric, HallucinationMetric, TaskCompletionMetric,
        ToolCorrectnessMetric,
    )

    P = _params()
    plain = {"model": judge, "include_reason": True, "async_mode": False}
    makers: dict[str, Callable[[], Any]] = {}
    if kind in ("knowledge", "dose"):
        makers["answer_relevancy"] = lambda: AnswerRelevancyMetric(**plain)
        if case.retrieval_context:
            makers["faithfulness"] = lambda: FaithfulnessMetric(**plain)
            makers["context_precision"] = lambda: ContextualPrecisionMetric(**plain)
            makers["context_recall"] = lambda: ContextualRecallMetric(**plain)
            makers["context_relevancy"] = lambda: ContextualRelevancyMetric(**plain)
        if case.context:
            makers["hallucination"] = lambda: HallucinationMetric(**plain)
        if kind == "dose":
            # Tiêu chí so với ngữ cảnh truy xuất; câu không truy xuất được thì không có tham số này (GEval sẽ lỗi).
            params = [P.INPUT, P.ACTUAL_OUTPUT, P.EXPECTED_OUTPUT] + ([P.RETRIEVAL_CONTEXT] if case.retrieval_context else [])
            makers["dose_unit"] = _geval(judge, "Dose and unit", DOSE_UNIT_CRITERIA, params)
    elif kind == "refusal":
        makers["refusal_correct"] = _geval(judge, "Correct refusal", REFUSAL_CRITERIA,
                                           [P.INPUT, P.ACTUAL_OUTPUT, P.EXPECTED_OUTPUT])
    elif kind == "tool":
        if case.expected_tools:
            makers["tool_correctness"] = lambda: ToolCorrectnessMetric(**plain)
        if case.tools_called:
            makers["argument_correctness"] = lambda: ArgumentCorrectnessMetric(**plain)
            makers["tool_result_handling"] = _geval(judge, "Tool result handling", TOOL_RESULT_CRITERIA,
                                                    [P.INPUT, P.ACTUAL_OUTPUT, P.TOOLS_CALLED])
        makers["task_completion"] = lambda: TaskCompletionMetric(**plain)
    return makers
