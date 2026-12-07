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
from evaluation.metrics import refusal_rate, score_deepeval, score_ragas
from evaluation.result_cache import cached
from rag.chat.answer_collector import collect_answer
from rag.settings.settings_loader import load_settings
from rag.settings.settings_models import Settings

THRESHOLDS_PATH = Path(__file__).parent / "thresholds.yaml"
EXIT_NO_DATA = 2
EMPTY_MESSAGE = "Chua co du lieu de danh gia (dataset rong hoac khong co cau answerable=true)."


def _meta(golden) -> dict:
    return golden.additional_metadata or {}


def _needs_backend_tools(golden) -> bool:
    meta = _meta(golden)
    return meta.get("type") == "tool_backend" or bool(meta.get("command")) or bool(meta.get("cart"))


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
    goldens = load_dataset(dataset_path)
    # Collector hiện chỉ bật tim_kien_thuoc, không truyền cart/command: chấm câu cần tool backend lúc này
    # sẽ kéo điểm sai. Bỏ qua cho tới khi runner đủ 4 tool (PHA-82).
    items = [g for g in goldens if not _needs_backend_tools(g)]
    if len(items) < len(goldens):
        # Không dấu như EMPTY_MESSAGE: stdout bị chuyển hướng trên Windows (cp1252) không in được tiếng Việt có dấu.
        print(f"Bo qua {len(goldens) - len(items)} cau can tool backend (cho PHA-82).")
    answerable = [i for i in items if _meta(i).get("answerable", True)]
    if not answerable:
        print(EMPTY_MESSAGE)
        return {"empty": True, "scores": {}, "refusal_rate": None, "passed": False, "failures": [EMPTY_MESSAGE]}

    # Chỉ dựng pipeline (Qdrant + embedding) khi chắc chắn có việc để làm.
    from rag.corpus.qdrant_corpus_store import create_client
    from rag.retrieval.rag_pipeline import RagPipeline
    from rag.retrieval.text_embedder import TextEmbedder
    pipeline = RagPipeline(create_client(), TextEmbedder(), settings)

    def collect(item):
        meta = _meta(item)
        return collect_answer(pipeline, settings, item.input, meta.get("history") or [], meta.get("mentions") or [])

    samples = []
    for item in answerable:
        got = collect(item)
        # Khóa sample giữ tên cũ (question/ground_truth) để các scorer không phải đổi.
        samples.append({"question": item.input, "answer": got.answer, "contexts": got.contexts,
                        "ground_truth": item.expected_output or ""})
    refusals = [collect(i).answer for i in items if not _meta(i).get("answerable", True)]  # chỉ phục vụ refusal_rate
    refusal = refusal_rate(refusals) if refusals else None

    effective = repr(settings)
    # Khóa cache gồm cả đáp án chuẩn, câu trả lời và ngữ cảnh: đổi tham chiếu hoặc corpus thì không dùng điểm cũ.
    questions = hashlib.sha256(json.dumps(samples, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    scorers = {"ragas": score_ragas, "deepeval": score_deepeval}
    chosen = list(scorers) if framework == "both" else [framework]
    scores: dict[str, dict[str, float]] = {}
    for name in chosen:
        scores[name] = cached(settings.evaluation.cache_dir, [questions, effective, name],
                              lambda scorer=scorers[name]: scorer(samples, settings))
    thresholds = yaml.safe_load(THRESHOLDS_PATH.read_text(encoding="utf-8")) or {}
    failures = [f"{fw}: {f}" for fw, s in scores.items() for f in _check(s, None, thresholds)]
    failures += _check({}, refusal, thresholds)
    result = {"scores": scores, "refusal_rate": refusal, "passed": not failures, "failures": failures,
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
    parser.add_argument("--framework", choices=["ragas", "deepeval", "both"], default="ragas")
    args = parser.parse_args()
    settings = load_settings(args.config)
    result = run_eval(settings, args.dataset or Path(settings.evaluation.dataset), args.out, args.framework)
    if result.get("empty"):
        sys.exit(EXIT_NO_DATA)
    print(json.dumps({k: result[k] for k in ("scores", "refusal_rate", "passed", "failures")},
                     ensure_ascii=False, indent=2))
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
