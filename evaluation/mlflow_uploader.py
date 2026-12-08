"""Đẩy một spool (xem mlflow_run_spool) lên MLflow server theo từng bước có ghi trạng thái, để replay chạy tiếp được.

Mọi lời gọi server đi qua CircuitBreaker; `upload_spool` không bao giờ ném. Không ghi tài khoản/URI vào state.json.
`log_table` cần pandas (không có trong mlflow-skinny) nên bảng từng câu ghi bằng `log_dict` (items.json).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from evaluation.mlflow_env import CircuitBreaker, tracking_uri
from evaluation.mlflow_run_spool import read_run, spool_root

logger = logging.getLogger("eval.mlflow")
DEFAULT_EXPERIMENT = "pharmacy-rag-eval"


def _state_path(spool_dir: Path) -> Path:
    return Path(spool_dir) / "state.json"


def load_state(spool_dir: Path) -> dict:
    try:
        return json.loads(_state_path(spool_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_state(spool_dir: Path, state: dict) -> None:
    path = _state_path(spool_dir)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _spools(finished: bool) -> list[Path]:
    root = spool_root()
    if not root.exists():
        return []
    found = []
    for d in sorted(root.iterdir()):
        try:
            run = read_run(d)
        except (OSError, ValueError):
            continue
        if bool(run.get("end_time_ms")) == finished and (not finished or load_state(d).get("status") != "uploaded"):
            found.append(d)
    return found


def pending_spools() -> list[Path]:
    """Spool đã chốt nhưng chưa đẩy xong, sắp tăng theo tên."""
    return _spools(finished=True)


def unfinished_spools() -> list[Path]:
    """Spool chưa chốt (tiến trình bị kill giữa chừng): không tự replay để khỏi tạo run RUNNING mãi mãi."""
    return _spools(finished=False)


def _step(state: dict, spool_dir: Path, breaker: CircuitBreaker, name: str, fn) -> bool:
    """Chạy một bước nếu chưa xong; thành công thì đánh dấu và lưu ngay. Trả True khi bước đã xong."""
    if state.get(name):
        return True
    ok, _ = breaker.call(fn)
    if ok:
        state[name] = True
        _save_state(spool_dir, state)
    return ok


def _ensure_run(client, spool_dir: Path, state: dict, run: dict, experiment: str, breaker: CircuitBreaker) -> bool:
    if state.get("run_id"):
        return True

    def create() -> None:
        found = client.get_experiment_by_name(experiment)
        state["experiment_id"] = found.experiment_id if found else client.create_experiment(experiment)
        # Tiến trình chết giữa create_run và lưu state (hoặc mất phản hồi) thì lần replay sau dùng lại run đã tạo.
        existing = client.search_runs([state["experiment_id"]], max_results=1,
                                      filter_string=f"tags.`eval.run_key` = '{spool_dir.name}'")
        if existing:
            state["run_id"] = existing[0].info.run_id
            return
        tags = {**(run.get("tags") or {}), "eval.run_key": spool_dir.name}
        if run.get("parent_run_key"):
            parent_state = load_state(spool_root() / run["parent_run_key"])
            if parent_state.get("run_id"):
                tags["mlflow.parentRunId"] = parent_state["run_id"]
        created = client.create_run(state["experiment_id"], start_time=run.get("start_time_ms"), tags=tags,
                                    run_name=run.get("run_name"))
        state["run_id"] = created.info.run_id

    ok, _ = breaker.call(create)
    if ok:
        _save_state(spool_dir, state)
    return ok


def _upload_traces(client, spool_dir: Path, state: dict, breaker: CircuitBreaker) -> bool:
    """Nạp trace chưa có trên server (giữ nguyên trace_id), đặt tag, liên kết với run. True khi mọi trace đã xong."""
    from mlflow.entities import Trace

    traces = state.setdefault("traces", {})
    all_done = True
    for path in sorted((spool_dir / "traces").glob("*.json")):
        trace_id = path.stem
        if traces.get(trace_id):
            continue

        def push(path=path, trace_id=trace_id) -> None:
            exists = False
            try:
                exists = client.get_trace(trace_id, display=False) is not None
            except Exception:  # noqa: BLE001 - không tìm thấy trace nghĩa là cần nạp
                exists = False
            if not exists:
                trace = Trace.from_json(path.read_text(encoding="utf-8"))
                client._tracing_client.log_spans(state["experiment_id"], trace.data.spans)
            client.set_trace_tag(trace_id, "eval.run_key", spool_dir.name)
            client.set_trace_tag(trace_id, "mlflow.traceName", "eval_item")
            client.link_traces_to_run([trace_id], state["run_id"])

        ok, _ = breaker.call(push)
        if ok:
            traces[trace_id] = True
            _save_state(spool_dir, state)
        else:
            all_done = False
    return all_done


def upload_spool(spool_dir: Path, breaker: CircuitBreaker, experiment: str = DEFAULT_EXPERIMENT) -> dict:
    """Trả {status: uploaded|partial|failed, run_id}. Replay lặp lại an toàn: bước đã xong được bỏ qua."""
    spool_dir = Path(spool_dir)
    state = load_state(spool_dir)
    try:
        run = read_run(spool_dir)
        uri = tracking_uri()
        if not uri or breaker.open:
            return {"status": "failed", "run_id": state.get("run_id")}
        from mlflow import MlflowClient
        from mlflow.entities import Metric, Param, RunTag

        client = MlflowClient(tracking_uri=uri)
        if run.get("parent_run_key"):  # run con cần run_id của cha: đẩy cha trước
            parent_dir = spool_root() / run["parent_run_key"]
            if parent_dir.exists() and not load_state(parent_dir).get("run_id"):
                upload_spool(parent_dir, breaker, experiment)
        if not _ensure_run(client, spool_dir, state, run, experiment, breaker):
            return {"status": "failed", "run_id": None}
        rid = state["run_id"]
        if not run.get("end_time_ms"):  # spool chưa chốt (vd run cha của sweep): chỉ cần run tồn tại để run con trỏ tới
            return {"status": "partial", "run_id": rid}
        _step(state, spool_dir, breaker, "params", lambda: client.log_batch(
            rid, params=[Param(k, v) for k, v in (run.get("params") or {}).items()]))
        _step(state, spool_dir, breaker, "metrics", lambda: client.log_batch(rid, metrics=[
            Metric(m["key"], m["value"], m["timestamp_ms"], m.get("step", 0)) for m in run.get("metrics") or []]))
        _step(state, spool_dir, breaker, "tags", lambda: client.log_batch(rid, tags=[
            RunTag(k, str(v)) for k, v in (run.get("tags") or {}).items()]))

        def artifacts() -> None:
            for name in ("items.json", "report.json"):
                if (spool_dir / name).exists():
                    # Tải nguyên file: `log_dict` ghi lại bằng json.dump mặc định (ensure_ascii=True) nên tiếng Việt
                    # thành \uXXXX khó đọc trên UI; file spool đã là UTF-8 giữ nguyên dấu.
                    client.log_artifact(rid, str(spool_dir / name))

        _step(state, spool_dir, breaker, "artifacts", artifacts)
        traces_done = _upload_traces(client, spool_dir, state, breaker)
        if state.get("params") and state.get("metrics") and state.get("artifacts") and traces_done and run.get("end_time_ms"):
            status = "KILLED" if (run.get("tags") or {}).get("eval.status") == "aborted" else "FINISHED"
            _step(state, spool_dir, breaker, "terminated", lambda: client.set_terminated(
                rid, status, end_time=run["end_time_ms"]))
        done = all(state.get(k) for k in ("params", "metrics", "tags", "artifacts", "terminated")) and traces_done
        if done:
            state["status"] = "uploaded"
            _save_state(spool_dir, state)
        return {"status": "uploaded" if done else "partial", "run_id": rid}
    except Exception as exc:  # noqa: BLE001 - upload không được làm hỏng lượt eval
        logger.warning("Upload MLflow lỗi: %s", type(exc).__name__)
        return {"status": "failed", "run_id": state.get("run_id")}
