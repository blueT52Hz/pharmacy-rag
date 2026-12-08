"""Chạy đánh giá: python -m evaluation.run_eval --config <experiment.yaml> --dataset <path> (từ gốc dự án)."""
import dataclasses
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import yaml

from evaluation.golden_dataset import load_dataset
from evaluation.golden_metrics import compute_golden_metrics
from evaluation.judge_guard import assert_judge_differs
from evaluation.key_facts_cached_scorer import _key_facts_scorer  # noqa: F401 (re-export cho smoke_run)
from evaluation.metrics import refusal_rate, score_deepeval
from evaluation.result_cache import cached
from evaluation.stack.stack_env import apply_rag_env
from rag.settings.settings_models import Settings

THRESHOLDS_PATH = Path(__file__).parent / "thresholds.yaml"
EXIT_NO_DATA = 2
EMPTY_MESSAGE = "Chua co du lieu de danh gia (dataset rong hoac khong co cau answerable=true)."


def _meta(golden) -> dict:
    return golden.additional_metadata or {}


def _check(scores: dict[str, float], refusal: float | None, thresholds: dict) -> list[str]:
    failures = []
    for name, minimum in (thresholds.get("metrics") or {}).items():
        if name in scores and scores[name] < minimum:
            failures.append(f"{name}={scores[name]:.3f} < {minimum}")
    minimum = thresholds.get("refusal_rate_min", 0.0)
    if refusal is not None and refusal < minimum:
        failures.append(f"refusal_rate={refusal:.3f} < {minimum}")
    return failures


def _run_eval_core(settings: Settings, dataset_path: Path, framework: str, deep: bool, session, holder: dict,
                   ids: list[str] | None = None, metric_mode: str = "measure") -> dict:
    """Thân của run_eval. `holder["results"]` được điền dần để khi bị ngắt, phiên MLflow vẫn ghi được phần đã có."""
    from evaluation import judge_usage_meter
    judge_usage_meter.reset()  # đếm token/tiền judge của riêng lượt này
    items = load_dataset(dataset_path)
    if ids:  # chạy thử một vài câu theo id (vd g083,g001)
        items = [i for i in items if _meta(i).get("id") in ids]
    answerable = [i for i in items if _meta(i).get("answerable", True)]
    if not answerable:
        print(EMPTY_MESSAGE)
        return {"empty": True, "scores": {}, "refusal_rate": None, "passed": False, "failures": [EMPTY_MESSAGE]}

    # Chỉ dựng pipeline (Qdrant + embedding) và đăng nhập backend eval khi chắc chắn có việc để làm.
    from evaluation.eval_runner import EvalRunner
    from evaluation.tool_ticket import TicketSource
    from rag.corpus.qdrant_corpus_store import create_client
    from rag.retrieval.rag_pipeline import RagPipeline
    from rag.retrieval.text_embedder import TextEmbedder
    tickets = TicketSource.from_stack_env()  # đăng nhập trước khi nạp model embedding: sai mật khẩu báo lỗi ngay
    runner = EvalRunner(RagPipeline(create_client(), TextEmbedder(), settings), settings, tickets)

    results = holder.setdefault("results", [])
    for item in items:
        with session.trace_item(item) if session else nullcontext() as trace:  # span gốc: một trace mỗi câu
            run = runner.run(item)
            if trace is not None:
                trace.output = run.actual_output
            results.append((item, run))
    errors = [(i, r) for i, r in results if r.error]
    ok = [(i, r) for i, r in results if not r.error]  # câu lỗi (LLM/tool) không vào điểm; số lượng ở counts.errors
    answered = [(i, r) for i, r in ok if _meta(i).get("answerable", True)]
    refused = [(i, r) for i, r in ok if not _meta(i).get("answerable", True)]
    # Metric RAG dựa trên context nhận mọi câu kiến thức (kể cả câu model không truy xuất: ngữ cảnh rỗng phải kéo điểm
    # xuống, không được biến mất khỏi mẫu); câu tool_backend không vào (đáp án là tồn kho/tương tác, không phải tờ HDSD).
    samples = [{"question": i.input, "answer": r.actual_output, "contexts": r.retrieval_context,
                "ground_truth": i.expected_output or ""} for i, r in answered if _meta(i).get("type") != "tool_backend"]
    refusal = refusal_rate([r.actual_output for _, r in refused]) if refused else None  # chỉ tìm cụm từ chối

    effective = repr(settings)
    # Khóa cache gồm cả đáp án chuẩn, câu trả lời và ngữ cảnh: đổi tham chiếu hoặc corpus thì không dùng điểm cũ.
    questions = hashlib.sha256(json.dumps(samples, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    scorers = {"deepeval": score_deepeval}
    if framework is None:
        # Mặc định: chạy `deep` thì bộ metric theo loại câu đã chấm 4 metric RAG này (tránh chấm trùng, điểm vào
        # `metrics_summary` và vẫn được áp ngưỡng); không `deep` (sweep) thì cần đường nhẹ này để xếp hạng.
        framework = "none" if deep else "deepeval"
    chosen = [] if framework == "none" else [framework]
    scores: dict[str, dict[str, float]] = {}
    no_samples = ["không có câu nào để chấm bằng metric RAG (mọi câu lỗi hoặc dataset toàn tool_backend)"] \
        if chosen and not samples else []
    for name in chosen if samples else []:  # scorer ném lỗi khi mẫu rỗng: bỏ qua, không làm mất cả lượt chạy
        scores[name] = cached(settings.evaluation.cache_dir, [questions, effective, name],
                              lambda scorer=scorers[name]: scorer(samples, settings))
    key_facts_fn = _key_facts_scorer(settings, effective)
    golden = compute_golden_metrics(answered, refused, key_facts_fn)
    golden["counts"].update(total=len(items), errors=len(errors), scored_by_content_metrics=len(samples))
    # Bộ metric DeepEval theo loại câu (PHA-83); import trễ vì kéo theo `rag.*` (phải sau apply_rag_env).
    from evaluation.nonfunctional_metrics import nonfunctional_summary
    metrics = {"metrics_by_item": [], "metrics_summary": {"by_metric": {}, "by_type": {}}}
    consistency = None
    extra_failures = []
    if deep:
        # Tiền runner đã chi: lỗi bất ngờ ở bước chấm/Consistency không được làm mất cả kết quả, chỉ ghi vào failures.
        try:
            from evaluation.deepeval_metric_runner import score_items
            metrics = score_items(results, settings, key_facts_fn, mode=metric_mode)
        except Exception as exc:
            extra_failures.append(f"bộ metric DeepEval lỗi: {type(exc).__name__}: {str(exc)[:200]}")
        try:
            from evaluation.consistency_check import run_consistency
            wrapper = (lambda g: session.trace_item(g, "consistency")) if session else None
            consistency = run_consistency(runner, items, {_meta(i).get("id"): r for i, r in results},
                                          settings.evaluation.consistency_runs,
                                          settings.evaluation.consistency_subset_size, key_facts_fn, wrapper)
        except Exception as exc:
            extra_failures.append(f"Consistency lỗi: {type(exc).__name__}: {str(exc)[:200]}")
    summary = metrics["metrics_summary"]["by_metric"]
    judge_errors = sum(cell["judge_errors"] for cell in summary.values())
    thresholds = yaml.safe_load(THRESHOLDS_PATH.read_text(encoding="utf-8")) or {}
    failures = [*no_samples, *extra_failures, *(f"{fw}: {f}" for fw, s in scores.items() for f in _check(s, None, thresholds))]
    failures += [f"metrics: {f}" for f in
                 _check({m: c["mean"] for m, c in summary.items() if c["mean"] is not None}, None, thresholds)]
    if judge_errors:
        failures.append(f"judge lỗi ở {judge_errors} lượt chấm (xem metrics_summary.judge_errors); điểm chỉ tính trên mẫu chấm được")
    failures += _check({}, refusal, thresholds)
    failures += _check({k: v for k, v in golden.items() if isinstance(v, float)}, None,
                       {"metrics": thresholds.get("golden_metrics")})
    gated = any(v > 0 for v in [*(thresholds.get("metrics") or {}).values(), *(thresholds.get("golden_metrics") or {}).values(),
                                thresholds.get("refusal_rate_min", 0.0)])
    # gating_enabled=False: mọi ngưỡng đang 0.0 nên `passed` chưa có nghĩa chất lượng (chờ đo baseline).
    # Bài làm từng câu (tool đã gọi, latency, lỗi) để tra lại; không chứa vé hay secret.
    per_item = [{"id": _meta(i).get("id"), "tools_called": r.tools_called, "latency_s": round(r.latency_s, 2),
                 "error": r.error, "doc_ids": r.doc_ids} for i, r in results]
    result = {"scores": scores, "golden_metrics": golden, "refusal_rate": refusal, "passed": not failures,
              "gating_enabled": gated, "failures": failures, "items": per_item,
              "metrics_by_item": metrics["metrics_by_item"], "metrics_summary": metrics["metrics_summary"],
              "nonfunctional": nonfunctional_summary([r for _, r in results]), "consistency": consistency,
              "judge_usage": judge_usage_meter.snapshot(),
              "settings": dataclasses.asdict(settings)}
    return result


def run_eval(settings: Settings, dataset_path: Path, out_path: Path | None = None, framework: str | None = None,
             deep: bool = True, run_name: str | None = None, parent_key: str | None = None,
             use_mlflow: bool = True, ids: list[str] | None = None, metric_mode: str = "measure") -> dict:
    """`deep=False` bỏ bộ metric DeepEval theo loại câu và Consistency (sweep chỉ cần đường chấm cũ để xếp hạng).

    `metric_mode`: `measure` chấm tuần tự từng (câu, metric); `evaluate` chạy song song qua `deepeval.evaluate()`.

    Có MLFLOW_TRACKING_URI thì mỗi lượt là một MLflow run (xem mlflow_session); `use_mlflow=False` tắt hẳn.
    """
    assert_judge_differs(settings)  # chặn judge trùng model sinh trước khi tốn tiền
    # Gọi ở đây (không chỉ ở main) để sweep/run_experiment cũng trỏ RAG vào stack eval; phải chạy trước khi
    # `rag.config` được nạp (load_dataset -> kiểm fixture đã có thể nạp nó).
    apply_rag_env()
    session = None
    if use_mlflow:
        from evaluation.mlflow_session import MlflowSession
        session = MlflowSession.open(run_name or "eval", settings, parent_key=parent_key)
    holder: dict = {}
    try:
        result = _run_eval_core(settings, dataset_path, framework, deep, session, holder, ids, metric_mode)
    except BaseException:  # kể cả Ctrl+C: giữ lại trace và phần kết quả đã có
        if session:
            if holder.get("results"):
                session.finish({"settings": dataclasses.asdict(settings)}, holder["results"], dataset_path, status="aborted")
            else:
                session.discard()  # chưa có câu nào chạy: không có gì để ghi
        raise
    if session and result.get("empty"):
        session.discard()  # không có gì để ghi: đừng để lại spool "đang chạy" cho replay
    if session and not result.get("empty"):
        result["mlflow"] = {"status": "pending"}
        _write_out(result, out_path)  # ghi trước: upload lên server có thể lâu hoặc bị Ctrl+C, kết quả đắt tiền không được mất
        result["mlflow"] = session.finish(result, holder.get("results", []), dataset_path)
    else:
        result["mlflow"] = {"status": "disabled"}
    if not result.get("empty"):
        _write_out(result, out_path)
    return result


def _write_out(result: dict, out_path: Path | None) -> None:
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    from evaluation.run_eval_cli import main

    main()
