"""Phiên MLflow của một lượt eval: mở spool, bắt trace từng câu, và cuối lượt ghi spool rồi đẩy lên server.

Không import `rag.*`. Mọi lỗi MLflow bị nuốt (chỉ log): eval không bao giờ hỏng hay mất kết quả vì MLflow.
Tracing chỉ bật bên trong `trace_item` (từng câu), nên lời gọi judge ở giai đoạn chấm không bao giờ vào trace.
"""
from __future__ import annotations

import logging
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

from evaluation.mlflow_env import (
    CircuitBreaker, apply_fast_fail_env, load_mlflow_env, probe_health, tracking_uri,
)
from evaluation.mlflow_run_spool import (
    build_items, build_metrics, build_report, dataset_params, flatten_params, make_run_key, write_spool,
)
from evaluation.mlflow_trace_capture import (
    install_trace_capture, item_trace, set_capture_dir, tracing_off, tracing_on,
)

logger = logging.getLogger("eval.mlflow")
REPLAY_HINT = "MLflow: chưa đẩy được lên server. Khi server về lại, chạy: python -m evaluation.mlflow_replay"


class MlflowSession:
    def __init__(self, settings, run_key: str, spool_dir: Path, run_name: str, tags: dict, parent_key: str | None,
                 online: bool, capture_ok: bool, breaker: CircuitBreaker, start_ms: int) -> None:
        self.settings, self.run_key, self.spool_dir, self.run_name = settings, run_key, spool_dir, run_name
        self.tags, self.parent_key, self.online, self.capture_ok = tags, parent_key, online, capture_ok
        self.breaker, self.start_ms = breaker, start_ms
        self.trace_ids: dict[str, str | None] = {}

    @classmethod
    def open(cls, run_name: str, settings, tags: dict | None = None, parent_key: str | None = None):
        """None khi không có MLFLOW_TRACKING_URI hoặc không khởi tạo được (eval vẫn chạy bình thường)."""
        try:
            load_mlflow_env()
            uri = tracking_uri()
            if not uri:
                return None
            apply_fast_fail_env()
            online = probe_health(uri)
            capture_ok = install_trace_capture()
            start_ms = int(time.time() * 1000)
            run_key = make_run_key(run_name)
            breaker = CircuitBreaker()
            base_tags = {"eval.status": "running", **(tags or {})}
            spool_dir = write_spool(run_key, {"run_name": run_name, "tags": base_tags, "start_time_ms": start_ms,
                                              "end_time_ms": None, "params": {}, "metrics": [],
                                              "parent_run_key": parent_key})
            set_capture_dir(spool_dir / "traces")
            if online:
                import mlflow
                from evaluation.mlflow_uploader import DEFAULT_EXPERIMENT

                mlflow.set_tracking_uri(uri)
                breaker.call(mlflow.set_experiment, DEFAULT_EXPERIMENT)
            else:
                print("MLflow: không tới được server, chạy ở chế độ chỉ ghi spool local.")
            return cls(settings, run_key, spool_dir, run_name, base_tags, parent_key, online, capture_ok, breaker, start_ms)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Không mở được phiên MLflow: %s", type(exc).__name__)
            return None

    @contextmanager
    def trace_item(self, golden, kind: str = "item"):
        """Bọc một lần chạy câu: tracing bật trong khối; ghi nhớ trace_id của câu (chỉ kind `item`)."""
        gid = (golden.additional_metadata or {}).get("id")
        tracing_on()
        try:
            with item_trace(str(gid), golden.input, kind) as holder:
                try:
                    yield holder
                finally:
                    if kind == "item":
                        self.trace_ids[gid] = holder.trace_id
        finally:
            tracing_off()

    def discard(self) -> None:
        """Bỏ spool của phiên không có việc để ghi (vd dataset rỗng), để replay không đẩy một run trống."""
        shutil.rmtree(self.spool_dir, ignore_errors=True)

    def finish(self, result: dict, results: list[tuple], dataset_path: Path, status: str = "completed",
               extra_metrics: dict | None = None, items: list | None = None) -> dict:
        """Ghi spool đầy đủ rồi (nếu online) đẩy lên server. Không bao giờ ném.

        `extra_metrics` thêm metric (khóa đã hợp lệ); `items` thay bảng từng câu (sweep cha ghi bảng xếp hạng).
        """
        outcome = {"status": "spooled", "run_id": None, "spool_dir": str(self.spool_dir)}
        try:
            now = int(time.time() * 1000)
            corpus = next((r.corpus_version for _, r in results if getattr(r, "corpus_version", None)), None)
            params = {**flatten_params(result.get("settings") or {}), **dataset_params(dataset_path, corpus, self.settings)}
            run = {"run_name": self.run_name, "tags": {**self.tags, "eval.status": status}, "start_time_ms": self.start_ms,
                   "end_time_ms": now, "params": params, "metrics": build_metrics(result, now),
                   "parent_run_key": self.parent_key}
            run["metrics"] += [{"key": k, "value": float(v), "timestamp_ms": now, "step": 0}
                               for k, v in (extra_metrics or {}).items()]
            rows = items if items is not None else build_items(results, result.get("metrics_by_item") or [], self.trace_ids)
            write_spool(self.run_key, run, rows, build_report(result, self.capture_ok))
            if self.online and not self.breaker.open:
                try:  # đẩy nốt trace đang chờ trong hàng đợi async để kiểm `get_trace` bên dưới chính xác
                    import mlflow
                    mlflow.flush_trace_async_logging()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Không flush được hàng đợi trace: %s", type(exc).__name__)
                from evaluation.mlflow_uploader import upload_spool

                uploaded = upload_spool(self.spool_dir, self.breaker)
                outcome.update(status="uploaded" if uploaded["status"] == "uploaded" else "partial",
                               run_id=uploaded.get("run_id"))
            if outcome["status"] != "uploaded":
                print(REPLAY_HINT)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Ghi/đẩy MLflow lỗi: %s", type(exc).__name__)
            print(REPLAY_HINT)
        return outcome
