"""Dựng params, metrics, bảng từng câu, báo cáo của một lượt eval và ghi ra spool trên đĩa (trước mọi lời gọi mạng).

Hàm thuần, không import `mlflow`/`rag.*`. Spool: evaluation/.cache/mlflow-spool/<run_key>/ gồm
run.json, items.json, report.json, traces/ (trace do mlflow_trace_capture ghi) và state.json (do uploader ghi).
"""
from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path

import yaml

from evaluation.golden_dataset import manifest_path_for

CACHE_DIR = Path(__file__).parent / ".cache"
THRESHOLDS_PATH = Path(__file__).parent / "thresholds.yaml"
MAX_PARAM_VALUE = 6000
MAX_KEY = 250
TRUNCATED = "...[cắt]"
_BAD_KEY_CHARS = re.compile(r"[^0-9A-Za-z_\-./ ]")


def spool_root() -> Path:
    return CACHE_DIR / "mlflow-spool"


def make_run_key(slug: str, now: float | None = None) -> str:
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(now))
    # Hậu tố ngẫu nhiên: hai tiến trình cùng tên bắt đầu cùng giây không được dùng chung thư mục spool.
    return f"{stamp}-{re.sub(r'[^a-z0-9-]+', '-', slug.lower()).strip('-') or 'run'}-{uuid.uuid4().hex[:6]}"


def sanitize_key(key: str) -> str:
    """MLflow chỉ nhận chữ, số, `_-./` và dấu cách; không có `/` đầu/cuối, `//`, `..`; tối đa 250 ký tự."""
    key = _BAD_KEY_CHARS.sub("_", key).replace("//", "_").replace("..", "_").strip("/")
    return key[:MAX_KEY] or "_"


def _clip(value) -> str:
    text = "" if value is None else str(value)
    return text if len(text) <= MAX_PARAM_VALUE else text[: MAX_PARAM_VALUE - len(TRUNCATED)] + TRUNCATED


def flatten_params(data, prefix: str = "") -> dict[str, str]:
    """Làm phẳng dict/list lồng nhau bằng dấu `.` (danh sách thành `a.0.b`), khóa và giá trị đã hợp lệ với MLflow."""
    out: dict[str, str] = {}
    if isinstance(data, dict):
        items = data.items()
    elif isinstance(data, (list, tuple)):
        items = enumerate(data)
    else:
        return {sanitize_key(prefix): _clip(data)} if prefix else {}
    for key, value in items:
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, (dict, list, tuple)) and value:
            out.update(flatten_params(value, name))
        else:
            out[sanitize_key(name)] = _clip(value)
    return out


def dataset_params(dataset_path: Path, corpus_version: str | None, settings) -> dict[str, str]:
    """Phiên bản golden/fixture/corpus + model; manifest thiếu thì bỏ các khóa đó, không ném."""
    params = {"judge.model": settings.evaluation.judge_model, "generation.model": settings.generation.model}
    if corpus_version:
        params["corpus.version"] = corpus_version
    try:
        manifest = json.loads(manifest_path_for(Path(dataset_path)).read_text(encoding="utf-8"))
    except (OSError, ValueError, SystemExit):
        return params
    for key, value in (("golden.version", manifest.get("goldenVersion")), ("fixture.version", manifest.get("fixtureVersion")),
                       ("fixture.fingerprint", manifest.get("fixtureFingerprint")),
                       ("corpus.sha256", manifest.get("corpusSha256")),
                       ("golden.sha256", (manifest.get("files") or {}).get(Path(dataset_path).name))):
        if value:
            params[key] = str(value)
    return params


def _number(value) -> float | None:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    return float(value) if isinstance(value, (int, float)) else None


def build_metrics(result: dict, ts_ms: int) -> list[dict]:
    """Danh sách {key, value, timestamp_ms, step} theo khóa dùng `/` để UI gom nhóm; bỏ giá trị không phải số."""
    flat: dict[str, float | None] = {}
    summary = result.get("metrics_summary") or {}
    for name, cell in (summary.get("by_metric") or {}).items():
        flat[f"metric/{name}"] = _number(cell.get("mean"))
        flat[f"metric_n/{name}"] = _number(cell.get("n"))
        flat[f"metric_judge_errors/{name}"] = _number(cell.get("judge_errors"))
    for type_name, cells in (summary.get("by_type") or {}).items():
        for name, cell in cells.items():
            flat[f"type/{type_name}/{name}"] = _number(cell.get("mean"))
    for section, prefix in (("nonfunctional", "nonfunc"), ("consistency", "consistency"), ("judge_usage", "judge")):
        for name, value in (result.get(section) or {}).items():
            flat[f"{prefix}/{name}"] = _number(value)
    for name, value in (result.get("golden_metrics") or {}).items():
        if isinstance(value, float):
            flat[f"golden/{name}"] = value
    for framework, scores in (result.get("scores") or {}).items():
        for name, value in (scores.items() if isinstance(scores, dict) else [(framework, scores)]):
            flat[f"legacy/{framework}/{name}"] = _number(value)
    flat["passed"] = _number(result.get("passed"))
    flat["failures_count"] = float(len(result.get("failures") or []))
    return [{"key": sanitize_key(k), "value": v, "timestamp_ms": ts_ms, "step": 0} for k, v in flat.items() if v is not None]


def build_items(results: list[tuple], metrics_by_item: list[dict], trace_ids: dict[str, str | None]) -> list[dict]:
    """Bảng từng câu; `scores` giữ NGUYÊN lý do judge (không cắt)."""
    by_id = {m["id"]: m for m in metrics_by_item}
    rows = []
    for golden, run in results:
        meta = golden.additional_metadata or {}
        gid = meta.get("id")
        scored = by_id.get(gid) or {}
        rows.append({
            "id": gid, "type": meta.get("type"), "kind": scored.get("kind"), "question": golden.input,
            "error": run.error, "latency_s": round(run.latency_s, 2), "tools_called": run.tools_called,
            "doc_ids": run.doc_ids, "trace_id": trace_ids.get(gid), "scores": scored.get("scores") or {},
        })
    return rows


def build_report(result: dict, trace_capture_ok: bool) -> dict:
    try:
        thresholds = yaml.safe_load(THRESHOLDS_PATH.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        thresholds = {}
    return {"passed": result.get("passed"), "gating_enabled": result.get("gating_enabled"),
            "failures": result.get("failures") or [], "trace_capture_ok": trace_capture_ok, "thresholds": thresholds}


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def write_spool(run_key: str, run: dict, items: list | None = None, report: dict | None = None) -> Path:
    """Ghi (atomic từng file) run.json, items.json, report.json và tạo traces/. Trả thư mục spool."""
    directory = spool_root() / run_key
    (directory / "traces").mkdir(parents=True, exist_ok=True)
    _write_json(directory / "run.json", run)
    if items is not None:
        _write_json(directory / "items.json", items)
    if report is not None:
        _write_json(directory / "report.json", report)
    return directory


def read_run(spool_dir: Path) -> dict:
    return json.loads((Path(spool_dir) / "run.json").read_text(encoding="utf-8"))
