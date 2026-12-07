"""Giao diện dòng lệnh của run_eval: python -m evaluation.run_eval (tách khỏi run_eval.py cho gọn)."""
import argparse
import dataclasses
import json
import logging
import sys
from pathlib import Path

from evaluation.run_eval import EXIT_NO_DATA, run_eval
from rag.settings.settings_loader import load_settings


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Đánh giá RAG trên bộ câu hỏi vàng")
    parser.add_argument("--config", type=Path, default=None, help="file experiment YAML")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--framework", choices=["ragas", "deepeval", "both", "none"], default="ragas",
                        help="đường chấm cũ; `none` bỏ qua (bộ metric DeepEval theo loại câu vẫn chạy trừ khi --no-deep)")
    parser.add_argument("--no-deep", action="store_true", help="bỏ bộ metric DeepEval theo loại câu và Consistency")
    parser.add_argument("--consistency-runs", type=int, default=None,
                        help="ghi đè evaluation.consistency_runs (1 = tắt Consistency)")
    parser.add_argument("--no-mlflow", action="store_true", help="không ghi kết quả vào MLflow")
    parser.add_argument("--run-name", default=None, help="tên MLflow run (mặc định: eval)")
    parser.add_argument("--ids", default=None, help="chỉ chạy các id golden này, cách nhau bằng dấu phẩy (vd g083,g001)")
    args = parser.parse_args()
    settings = load_settings(args.config)
    if args.consistency_runs is not None:
        settings = dataclasses.replace(settings, evaluation=dataclasses.replace(
            settings.evaluation, consistency_runs=args.consistency_runs))
    result = run_eval(settings, args.dataset or Path(settings.evaluation.dataset), args.out, args.framework,
                      deep=not args.no_deep, run_name=args.run_name, use_mlflow=not args.no_mlflow,
                      ids=[i.strip() for i in args.ids.split(",") if i.strip()] if args.ids else None)
    if result.get("empty"):
        sys.exit(EXIT_NO_DATA)
    print(json.dumps({k: result[k] for k in ("scores", "golden_metrics", "metrics_summary", "nonfunctional", "consistency",
                                             "refusal_rate", "passed", "gating_enabled", "failures", "mlflow")},
                     ensure_ascii=False, indent=2))
    sys.exit(0 if result["passed"] else 1)
