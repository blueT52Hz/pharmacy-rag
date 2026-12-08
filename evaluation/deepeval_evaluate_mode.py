"""Chế độ chấm `evaluate`: gom các câu có cùng bộ metric rồi gọi `deepeval.evaluate()` để chạy song song.

`measure` (mặc định, deepeval_metric_runner) chấm tuần tự từng (câu, metric). Ở đây các câu cùng bộ metric được
đưa vào một lần `evaluate()` (DeepEval tự chạy bất đồng bộ, tối đa EVALUATE_MAX_CONCURRENT tác vụ). Bộ metric của
mỗi câu khác nhau (có ngữ cảnh truy xuất, có tool...) nên nhóm theo (loại câu, tập metric còn thiếu). Cache dùng
chung khóa với `measure`. Ô nào `evaluate()` báo lỗi thì chấm lại bằng `measure_isolated` (thử lại 3 lần).
Import `deepeval` trễ; hàm không bao giờ ném.
"""
from __future__ import annotations

import logging
from typing import Callable

from evaluation.metric_isolation import MetricScore, measure_isolated
from evaluation.metric_sets import metric_makers
from evaluation.result_cache import read_cache, write_cache
from rag.settings.settings_models import Settings

log = logging.getLogger(__name__)

EVALUATE_MAX_CONCURRENT = 8  # số tác vụ judge chạy cùng lúc trong một lần evaluate()

Job = tuple  # (label, kind, LLMTestCase)


def _evaluate_group(group: list[tuple], judge, settings: Settings, key_fn: Callable, out: dict) -> None:
    """group: [(label, case, {tên metric: hàm dựng})] cùng tập tên metric. Điền kết quả vào `out[label][name]`."""
    cache_dir = settings.evaluation.cache_dir
    by_label: dict = {}
    try:
        from deepeval import evaluate
        from deepeval.evaluate.configs import AsyncConfig, CacheConfig, DisplayConfig, ErrorConfig

        instances = {name: make() for name, make in group[0][2].items()}  # evaluate() tự sao chép metric cho từng câu
        to_name = {metric.__name__: name for name, metric in instances.items()}
        cases = []
        for label, case, _ in group:
            case.name = label  # TestResult.name lấy theo tên case: dùng để ghép kết quả về đúng câu
            cases.append(case)
        result = evaluate(
            test_cases=cases, metrics=list(instances.values()),
            async_config=AsyncConfig(max_concurrent=EVALUATE_MAX_CONCURRENT),
            display_config=DisplayConfig(show_indicator=False, print_results=False),
            cache_config=CacheConfig(write_cache=False, use_cache=False),
            error_config=ErrorConfig(ignore_errors=True),
        )
        for test_result in result.test_results:
            by_label[test_result.name] = {to_name.get(d.name): d for d in (test_result.metrics_data or [])}
    except Exception as exc:  # noqa: BLE001 - evaluate() hỏng cả nhóm thì rơi về chấm tuần tự từng ô
        log.warning("deepeval.evaluate lỗi (%s: %s): chấm tuần tự nhóm này", type(exc).__name__, str(exc)[:200])
        by_label = {}

    for label, case, missing in group:
        data = by_label.get(label, {})
        for name, make in missing.items():
            item = data.get(name)
            if item is not None and item.error is None and item.score is not None:
                score = MetricScore(score=float(item.score), reason=item.reason)
            else:
                score = measure_isolated(make, case, label=f"{label}/{name}")
            if score.error is None:  # lỗi judge không vào cache để lần sau thử lại (giống chế độ measure)
                write_cache(cache_dir, key_fn(case, name), score.to_dict())
            out[label][name] = score


def evaluate_judge_scores(jobs: list[Job], judge, settings: Settings, key_fn: Callable) -> dict[str, dict[str, MetricScore]]:
    """jobs: [(label, kind, case)] -> {label: {tên metric: MetricScore}} (chưa gồm metric tính bằng code)."""
    cache_dir = settings.evaluation.cache_dir
    out: dict[str, dict[str, MetricScore]] = {label: {} for label, _, _ in jobs}
    groups: dict[tuple, list] = {}
    for label, kind, case in jobs:
        missing = {}
        for name, make in metric_makers(kind, judge, case).items():
            hit = read_cache(cache_dir, key_fn(case, name))
            if hit is not None:
                out[label][name] = MetricScore(**hit)
            else:
                missing[name] = make
        if missing:
            groups.setdefault((kind, tuple(missing)), []).append((label, case, missing))
    for group in groups.values():
        _evaluate_group(group, judge, settings, key_fn, out)
    return out
