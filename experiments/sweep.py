"""Quét lưới tham số: python -m experiments.sweep experiments/sweep-grid-example.yaml (từ gốc dự án)."""
import argparse
import itertools
import json
import logging
import sys
from pathlib import Path

import yaml

from evaluation.run_eval import EXIT_NO_DATA, run_eval
from rag.settings.settings_loader import SettingsError, deep_merge, load_settings

RESULTS_DIR = Path(__file__).parent / "results"


def expand_grid(grid: dict[str, list]) -> list[dict]:
    """Tích Descartes của lưới; khóa chấm 'retrieval.top_k' thành dict lồng nhau. Khóa 'index.*' báo lỗi."""
    for key, values in grid.items():
        if key.split(".")[0] == "index":
            raise SettingsError(f"lưới không được chứa khóa index: {key}")
        if not isinstance(values, list) or not values:
            raise SettingsError(f"lưới: {key} phải là danh sách không rỗng")
    configs = []
    for combo in itertools.product(*grid.values()):
        config: dict = {}
        for key, value in zip(grid.keys(), combo):
            nested = value
            for part in reversed(key.split(".")):
                nested = {part: nested}
            config = deep_merge(config, nested)
        configs.append(config)
    return configs


def _flat_scores(scores: dict) -> dict[str, float]:
    """Gộp điểm theo metric; nếu có nhiều framework (scores[fw][metric]) thì lấy trung bình mỗi metric."""
    buckets: dict[str, list[float]] = {}
    for key, value in scores.items():
        pairs = value.items() if isinstance(value, dict) else [(key, value)]
        for metric, score in pairs:
            buckets.setdefault(metric, []).append(float(score))
    return {m: sum(v) / len(v) for m, v in buckets.items()}


def rank(results: list[dict], weights: dict[str, float]) -> list[dict]:
    """Thêm khóa 'weighted_score' (trung bình có trọng số các metric có trong weights), sắp giảm dần."""
    ranked = []
    for result in results:
        flat = _flat_scores(result.get("scores") or {})
        used = {m: w for m, w in weights.items() if m in flat}
        total = sum(used.values())
        score = sum(flat[m] * w for m, w in used.items()) / total if total else 0.0
        ranked.append({**result, "weighted_score": score})
    return sorted(ranked, key=lambda r: r["weighted_score"], reverse=True)


def run_sweep(grid_path: Path, dataset_path: Path | None = None) -> list[dict]:
    """Chạy run_eval cho từng cấu hình trong lưới, xếp hạng theo evaluation.metrics và ghi sweep-<tên>.json."""
    try:
        grid = yaml.safe_load(Path(grid_path).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as e:
        raise SettingsError(f"không đọc được {grid_path}: {e}") from e
    if not isinstance(grid, dict):
        raise SettingsError(f"{grid_path}: gốc file phải là mapping")
    overrides = expand_grid(grid)
    results = []
    # Trọng số xếp hạng đọc một lần từ cấu hình mặc định; lưới không được dùng để đổi chúng.
    base = load_settings({})
    weights = base.evaluation.metrics
    parent = None  # run cha MLflow của cả lưới (None nếu không có MLFLOW_TRACKING_URI)
    try:
        from evaluation.mlflow_session import MlflowSession
        parent = MlflowSession.open(f"sweep-{Path(grid_path).stem}", base)
    except Exception:  # noqa: BLE001 - MLflow không bao giờ được làm hỏng sweep
        parent = None
    try:
        for index, override in enumerate(overrides):
            settings = load_settings(override)
            # Sweep xếp hạng bằng `scores` (đường cũ): bỏ bộ metric theo loại câu và Consistency để khỏi nhân chi phí theo lưới.
            result = run_eval(settings, dataset_path or Path(settings.evaluation.dataset), deep=False,
                              run_name=f"cfg-{index:02d}", parent_key=parent.run_key if parent else None,
                              use_mlflow=parent is not None)
            if result.get("empty"):
                if parent:
                    parent.discard()
                return []  # dataset rỗng: dừng sớm, không chạy các cấu hình còn lại
            results.append({"overrides": override, "scores": result["scores"],
                            "refusal_rate": result["refusal_rate"], "passed": result["passed"]})
    except BaseException:  # lỗi/Ctrl+C giữa lưới: chốt run cha là aborted với các cấu hình đã xong, không để RUNNING mãi
        if parent and not results:
            parent.discard()  # chưa cấu hình nào xong (vd sai dataset): không để lại run cha rỗng trên server
        elif parent:
            parent.finish({"passed": None}, [], dataset_path or Path(base.evaluation.dataset), status="aborted",
                          items=[{"overrides": r["overrides"], "scores": r["scores"]} for r in results])
        raise
    ranked = rank(results, weights)
    if parent:
        best = ranked[0]["weighted_score"] if ranked else None
        parent.finish({"passed": None}, [], dataset_path or Path(base.evaluation.dataset),
                      extra_metrics={"sweep/best_weighted_score": best} if best is not None else None,
                      items=[{"rank": n + 1, "weighted_score": r["weighted_score"], "overrides": r["overrides"],
                              "scores": r["scores"], "refusal_rate": r["refusal_rate"], "passed": r["passed"]}
                             for n, r in enumerate(ranked)])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"sweep-{Path(grid_path).stem}.json"
    out_path.write_text(json.dumps(ranked, ensure_ascii=False, indent=2), encoding="utf-8")
    return ranked


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Quét lưới tham số retrieval/generation qua run_eval")
    parser.add_argument("grid", type=Path, help="file lưới YAML")
    parser.add_argument("--dataset", type=Path, default=None)
    args = parser.parse_args()
    ranked = run_sweep(args.grid, args.dataset)
    if not ranked:
        sys.exit(EXIT_NO_DATA)
    print(json.dumps(ranked, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
