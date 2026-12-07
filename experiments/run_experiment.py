"""Chạy một experiment: python -m experiments.run_experiment configs/experiments/exp_002.yaml (từ gốc dự án)."""
import argparse
import json
import logging
import sys
from pathlib import Path

import yaml

from evaluation.run_eval import EXIT_NO_DATA, run_eval
from rag.settings.settings_loader import SettingsError, load_settings

RESULTS_DIR = Path(__file__).parent / "results"


def run_experiment(config_path: Path, dataset_path: Path | None = None) -> dict:
    """Nạp experiment, chạy run_eval, ghi experiments/results/<name>.json và trả kết quả."""
    config_path = Path(config_path)
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as e:
        raise SettingsError(f"không đọc được {config_path}: {e}") from e
    name = str(raw.get("name") or config_path.stem) if isinstance(raw, dict) else config_path.stem
    settings = load_settings(config_path)
    out_path = RESULTS_DIR / f"{name}.json"
    result = run_eval(settings, dataset_path or Path(settings.evaluation.dataset), out_path, run_name=name)
    if result.get("empty"):
        # run_eval không ghi file khi không có dữ liệu; ghi tối thiểu để biết experiment đã được thử.
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"name": name, **result}, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"name": name, **result}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Chạy một experiment YAML qua run_eval")
    parser.add_argument("config", type=Path, help="file experiment YAML")
    parser.add_argument("--dataset", type=Path, default=None)
    args = parser.parse_args()
    result = run_experiment(args.config, args.dataset)
    if result.get("empty"):
        sys.exit(EXIT_NO_DATA)
    print(json.dumps({k: result[k] for k in ("name", "scores", "refusal_rate", "passed", "failures")},
                     ensure_ascii=False, indent=2))
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
