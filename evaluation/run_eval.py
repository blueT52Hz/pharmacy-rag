"""Chạy đánh giá: python -m evaluation.run_eval --config <experiment.yaml> --dataset <path> (từ gốc dự án)."""
import argparse
import dataclasses
import hashlib
import json
import logging
import sys
from pathlib import Path

import yaml

from evaluation.golden_dataset import load_dataset
from evaluation.golden_metrics import compute_golden_metrics
from evaluation.judge_guard import assert_judge_differs
from evaluation.key_facts_scorer import score_key_facts
from evaluation.nonfunctional_metrics import nonfunctional_summary
from evaluation.metrics import refusal_rate, score_deepeval, score_ragas
from evaluation.result_cache import cached
from evaluation.stack.stack_env import apply_rag_env
from rag.settings.settings_loader import load_settings
from rag.settings.settings_models import Settings

THRESHOLDS_PATH = Path(__file__).parent / "thresholds.yaml"
EXIT_NO_DATA = 2
EMPTY_MESSAGE = "Chua co du lieu de danh gia (dataset rong hoac khong co cau answerable=true)."


def _meta(golden) -> dict:
    return golden.additional_metadata or {}


def _key_facts_scorer(settings: Settings, effective: str):
    """Hàm chấm key_facts có cache đĩa (khóa gồm câu hỏi, câu trả lời, ý bắt buộc, cấu hình)."""
    def score(cases: list[dict]) -> list[float | None]:
        key = hashlib.sha256(json.dumps(cases, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        return cached(settings.evaluation.cache_dir, [key, effective, "key_facts"],
                      lambda: {"scores": score_key_facts(cases, settings)})["scores"]
    return score


def _check(scores: dict[str, float], refusal: float | None, thresholds: dict) -> list[str]:
    failures = []
    for name, minimum in (thresholds.get("metrics") or {}).items():
        if name in scores and scores[name] < minimum:
            failures.append(f"{name}={scores[name]:.3f} < {minimum}")
    minimum = thresholds.get("refusal_rate_min", 0.0)
    if refusal is not None and refusal < minimum:
        failures.append(f"refusal_rate={refusal:.3f} < {minimum}")
    return failures


def run_eval(settings: Settings, dataset_path: Path, out_path: Path | None = None, framework: str = "ragas") -> dict:
    assert_judge_differs(settings)  # chặn judge trùng model sinh trước khi tốn tiền
    # Gọi ở đây (không chỉ ở main) để sweep/run_experiment cũng trỏ RAG vào stack eval; phải chạy trước khi
    # `rag.config` được nạp (load_dataset -> kiểm fixture đã có thể nạp nó).
    apply_rag_env()
    items = load_dataset(dataset_path)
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

    results = [(item, runner.run(item)) for item in items]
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
    scorers = {"ragas": score_ragas, "deepeval": score_deepeval}
    chosen = [] if framework == "none" else list(scorers) if framework == "both" else [framework]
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
    from evaluation.consistency_check import run_consistency
    from evaluation.deepeval_metric_runner import score_items
    metrics = score_items(results, settings, key_facts_fn)
    summary = metrics["metrics_summary"]["by_metric"]
    judge_errors = sum(cell["judge_errors"] for cell in summary.values())
    consistency = run_consistency(runner, items, {_meta(i).get("id"): r for i, r in results},
                                  settings.evaluation.consistency_runs, settings.evaluation.consistency_subset_size,
                                  key_facts_fn)
    thresholds = yaml.safe_load(THRESHOLDS_PATH.read_text(encoding="utf-8")) or {}
    failures = [*no_samples, *(f"{fw}: {f}" for fw, s in scores.items() for f in _check(s, None, thresholds))]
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
              "settings": dataclasses.asdict(settings)}
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Đánh giá RAG trên bộ câu hỏi vàng")
    parser.add_argument("--config", type=Path, default=None, help="file experiment YAML")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--framework", choices=["ragas", "deepeval", "both", "none"], default="ragas",
                        help="đường chấm cũ; `none` bỏ qua (bộ metric DeepEval theo loại câu luôn chạy)")
    args = parser.parse_args()
    settings = load_settings(args.config)
    result = run_eval(settings, args.dataset or Path(settings.evaluation.dataset), args.out, args.framework)
    if result.get("empty"):
        sys.exit(EXIT_NO_DATA)
    print(json.dumps({k: result[k] for k in ("scores", "golden_metrics", "metrics_summary", "nonfunctional", "consistency",
                                             "refusal_rate", "passed", "gating_enabled", "failures")},
                     ensure_ascii=False, indent=2))
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
