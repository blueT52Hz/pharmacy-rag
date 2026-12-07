"""Điều phối chấm: mỗi câu golden + bài làm của runner -> điểm từng metric (judge, code, key_facts) + tổng hợp.

Lỗi judge được cô lập theo (câu, metric) và đếm ở `judge_errors`; không bao giờ ném. Câu runner đã lỗi (`error`)
không vào mẫu chấm. Import `deepeval` trễ.
"""
from __future__ import annotations

import hashlib
import json
from typing import Callable

from evaluation.eval_runner import RunResult, to_test_case
from evaluation.metric_isolation import MetricScore, measure_isolated
from evaluation.metric_sets import METRIC_VERSION, RETRIEVAL_DEPENDENT, cache_salt, metric_kind, metric_makers
from evaluation.metric_summary import summarize
from evaluation.result_cache import cached
from evaluation.tool_code_metrics import strict_args_match, tool_sequence, unnecessary_tool_calls
from rag.settings.settings_models import Settings

KNOWLEDGE_DEFAULT_TOOLS = ["tim_kien_thuoc"]  # câu kiến thức không khai expected_tools: mong đợi tra kho kiến thức
KeyFactsFn = Callable[[list[dict]], "list[float | None]"]


def _case_fingerprint(case) -> str:
    """Băm mọi thứ ảnh hưởng điểm: đổi bài làm, ngữ cảnh, tool hay đáp án chuẩn thì không dùng điểm cũ."""
    payload = {
        "i": case.input, "a": case.actual_output, "e": case.expected_output, "c": case.context,
        "r": case.retrieval_context,
        "t": [(t.name, t.input_parameters, t.output) for t in case.tools_called or []],
        "x": [(t.name, t.input_parameters) for t in case.expected_tools or []],
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _judge_scores(case, kind: str, judge, settings: Settings, label: str) -> dict[str, MetricScore]:
    evaluation = settings.evaluation
    fingerprint = _case_fingerprint(case)
    salt = cache_salt()
    scores: dict[str, MetricScore] = {}
    for name, make in metric_makers(kind, judge, case).items():
        key = [fingerprint, evaluation.judge_model, str(evaluation.judge_temperature), name, str(METRIC_VERSION[name]), salt]
        raw = cached(evaluation.cache_dir, key, lambda make=make, name=name: measure_isolated(
            make, case, label=f"{label}/{name}").to_dict(), keep=lambda result: result.get("error") is None)
        scores[name] = MetricScore(**raw)
    if kind in ("knowledge", "dose") and not case.retrieval_context:
        # Không truy xuất được thì không có căn cứ: tính 0.0 (không để biến mất khỏi mẫu làm điểm cao giả).
        for name in RETRIEVAL_DEPENDENT:
            scores[name] = MetricScore(score=0.0, reason="Không truy xuất được ngữ cảnh nào để làm căn cứ")
    return scores


def _code_scores(golden, result: RunResult, kind: str) -> dict[str, MetricScore]:
    meta = golden.additional_metadata or {}
    expected_calls = [{"name": t.name, "input_parameters": t.input_parameters or {}} for t in golden.expected_tools or []]
    expected_names = [c["name"] for c in expected_calls] or (KNOWLEDGE_DEFAULT_TOOLS if kind != "tool" else [])
    called = result.tools_called
    scores = {}
    if kind in ("knowledge", "dose", "tool"):
        for name, value in (
            ("tool_sequence", tool_sequence(expected_names, [c["name"] for c in called])),
            ("unnecessary_tool_calls", unnecessary_tool_calls(expected_names, [c["name"] for c in called])),
        ):
            if value is not None:
                scores[name] = MetricScore(score=value)
    if kind == "tool":
        value = strict_args_match(expected_calls, called, meta.get("strict_args") or [])
        if value is not None:
            scores["strict_args_match"] = MetricScore(score=value)
    return scores


def score_items(pairs: list[tuple], settings: Settings, key_facts_fn: KeyFactsFn) -> dict:
    """pairs: [(Golden, RunResult)]. Trả {metrics_by_item, metrics_summary, skipped_runner_errors}."""
    from evaluation.deepeval_scorer import _judge_class

    judge = _judge_class()(settings.evaluation.judge_model, settings.evaluation.judge_temperature)
    ok = [(g, r) for g, r in pairs if not r.error]
    items: list[dict] = []
    for golden, result in ok:
        meta = golden.additional_metadata or {}
        case = to_test_case(golden, result)
        kind = metric_kind(golden)
        scores = {**_judge_scores(case, kind, judge, settings, str(meta.get("id"))), **_code_scores(golden, result, kind)}
        items.append({"id": meta.get("id"), "type": meta.get("type"), "kind": kind, "scores": scores})

    # Độ phủ key_facts chấm một lượt cho cả lô (key_facts_scorer có retry và cache riêng).
    with_facts = [(item, g, r) for item, (g, r) in zip(items, ok) if (g.additional_metadata or {}).get("key_facts")]
    if with_facts:
        covers = key_facts_fn([{"question": g.input, "answer": r.actual_output, "key_facts": g.additional_metadata["key_facts"]}
                               for _, g, r in with_facts])
        for (item, _, _), cover in zip(with_facts, covers):
            item["scores"]["key_facts_coverage"] = (MetricScore(score=cover) if cover is not None
                                                    else MetricScore(error="judge key_facts lỗi"))

    serial = [{**item, "scores": {k: v.to_dict() for k, v in item["scores"].items()}} for item in items]
    return {"metrics_by_item": serial, "metrics_summary": summarize(serial),
            "skipped_runner_errors": len(pairs) - len(ok)}
