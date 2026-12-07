"""Consistency: chạy lại mỗi câu trong một tập con N lần, đo độ ổn định của độ phủ key_facts và của dãy tool gọi."""
from __future__ import annotations

import statistics
from contextlib import nullcontext
from typing import Callable

from evaluation.eval_runner import EvalRunner, RunResult

KeyFactsFn = Callable[[list[dict]], "list[float | None]"]


def _meta(golden) -> dict:
    return golden.additional_metadata or {}


def pick_subset(goldens: list, size: int) -> list:
    """Chọn xác định tối đa `size` câu, luân phiên theo nhóm `type` (theo thứ tự xuất hiện trong dataset)."""
    if size <= 0:
        return []
    groups: dict[str, list] = {}
    for golden in goldens:
        groups.setdefault(_meta(golden).get("type") or "", []).append(golden)
    picked: list = []
    queues = [list(items) for items in groups.values()]
    while len(picked) < size and any(queues):
        for queue in queues:
            if queue and len(picked) < size:
                picked.append(queue.pop(0))
    return picked


def run_consistency(runner: EvalRunner, goldens: list, first_results: dict[str, RunResult], runs: int,
                    subset_size: int, key_facts_fn: KeyFactsFn, item_wrapper=None) -> dict | None:
    """Lần 1 dùng kết quả đã có (`first_results` theo id), chạy thêm `runs - 1` lần. None khi tắt hoặc tập con rỗng.

    Trả {runs, subset_size, key_facts_std_mean, key_facts_items, tool_sequence_agreement_rate, run_errors}:
    - key_facts_std_mean: độ lệch chuẩn quần thể của độ phủ key_facts qua các lần, trung bình theo câu (thấp = ổn định).
    - tool_sequence_agreement_rate: tỉ lệ câu có dãy tên tool giống nhau ở mọi lần chạy.
    """
    # Câu lần 1 đã lỗi bị loại: thiếu dữ liệu tool/đáp án sẽ làm sai số đo độ ổn định.
    subset = [g for g in pick_subset(goldens, subset_size)
              if _meta(g).get("id") in first_results and not first_results[_meta(g)["id"]].error]
    if runs <= 1 or not subset:
        return None
    all_runs: dict[str, list[RunResult]] = {}
    for golden in subset:
        gid = _meta(golden)["id"]
        reruns = []
        for _ in range(runs - 1):
            with item_wrapper(golden) if item_wrapper else nullcontext():  # span gốc để MLflow gom trace (nếu bật)
                reruns.append(runner.run(golden))
        all_runs[gid] = [first_results[gid]] + reruns

    stds, agree, run_errors = [], 0, 0
    for golden in subset:
        results = all_runs[_meta(golden)["id"]]
        run_errors += sum(1 for r in results if r.error)
        if len({tuple(c["name"] for c in r.tools_called) for r in results if not r.error}) <= 1:
            agree += 1
        facts = _meta(golden).get("key_facts")
        if facts:
            covers = key_facts_fn([{"question": golden.input, "answer": r.actual_output, "key_facts": facts}
                                   for r in results if not r.error])
            covers = [c for c in covers if c is not None]
            if len(covers) >= 2:
                stds.append(statistics.pstdev(covers))
    return {
        "runs": runs, "subset_size": len(subset), "run_errors": run_errors,
        "key_facts_std_mean": sum(stds) / len(stds) if stds else None, "key_facts_items": len(stds),
        "tool_sequence_agreement_rate": agree / len(subset),
    }
