"""Bắt trace local trước khi MLflow xuất lên server, và gom lời gọi LLM của từng câu vào một trace.

MLflow không có hook công khai đáng tin cậy để lấy trace khi server chết (`mlflow.get_trace` trả None), nên ta
bọc `InMemoryTraceManager.pop_trace` (API nội bộ, đã xác nhận ở mlflow 3.18.0): ghi `trace.to_json()` ra đĩa rồi gọi
hàm gốc. Phải ghim phiên bản client = server. Import `mlflow` trễ; lỗi MLflow không bao giờ lan ra người gọi.
"""
from __future__ import annotations

import logging
from contextlib import contextmanager, nullcontext
from pathlib import Path

logger = logging.getLogger("eval.mlflow")

_capture_dir: Path | None = None
_installed = False
_autologged = False


class ItemTrace:
    """Kết quả của `item_trace`: `trace_id` có sau khi span gốc được mở (None nếu tracing không hoạt động)."""

    def __init__(self) -> None:
        self.trace_id: str | None = None
        self.output: str | None = None  # người gọi đặt câu trả lời cuối để ghi vào outputs của span gốc


def set_capture_dir(path: Path | None) -> None:
    """Thư mục ghi `<trace_id>.json`; None thì không ghi."""
    global _capture_dir
    _capture_dir = path
    if path is not None:
        path.mkdir(parents=True, exist_ok=True)


def install_trace_capture() -> bool:
    """Bọc `pop_trace` một lần. Trả False (không ném) nếu API nội bộ không có (đổi phiên bản MLflow)."""
    global _installed
    if _installed:
        return True
    try:
        from mlflow.tracing.trace_manager import InMemoryTraceManager

        original = InMemoryTraceManager.pop_trace
    except Exception as exc:  # noqa: BLE001
        logger.warning("Không móc được pop_trace của MLflow (%s): trace sẽ không được lưu local", type(exc).__name__)
        return False

    def pop_trace(self, trace_id):
        manager_trace = original(self, trace_id)
        try:
            if _capture_dir is not None and manager_trace is not None:
                # Tham số `trace_id` của pop_trace là khóa nội bộ (số nguyên otel), không phải `tr-...` mà server dùng.
                target = _capture_dir / f"{manager_trace.trace.info.trace_id}.json"
                tmp = target.with_suffix(".tmp")
                tmp.write_text(manager_trace.trace.to_json(), encoding="utf-8")
                tmp.replace(target)
        except Exception as exc:  # noqa: BLE001 - lưu local hỏng không được làm hỏng luồng của MLflow
            logger.warning("Không ghi được trace local: %s", type(exc).__name__)
        return manager_trace

    InMemoryTraceManager.pop_trace = pop_trace
    _installed = True
    return True


def tracing_on() -> None:
    """Bật tracing; autolog OpenAI chỉ gắn một lần cho cả tiến trình (gọi lặp lại chỉ bật lại tracing)."""
    global _autologged
    try:
        import mlflow
        import mlflow.openai

        mlflow.tracing.enable()
        if not _autologged:
            mlflow.openai.autolog()
            _autologged = True
    except Exception as exc:  # noqa: BLE001
        logger.warning("Không bật được tracing MLflow: %s", type(exc).__name__)


def tracing_off() -> None:
    """Xuất nốt trace của câu rồi tắt tracing, để lời gọi judge (giai đoạn chấm) không vào trace.

    Mỗi lần `enable()` MLflow tạo exporter + hàng đợi async + thread mới; không flush/đóng trước khi `disable()` thì
    chúng rò cho tới lúc thoát (và flush ở cuối lượt không còn tác dụng vì provider hiện tại đã là NoOp).
    """
    try:
        import mlflow

        mlflow.flush_trace_async_logging(terminate=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Không flush được hàng đợi trace: %s", type(exc).__name__)
    try:
        import mlflow

        mlflow.tracing.disable()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Không tắt được tracing MLflow: %s", type(exc).__name__)


@contextmanager
def item_trace(golden_id: str, question: str, kind: str = "item"):
    """Span gốc `eval_item` để các lời gọi LLM của vòng agent gộp thành một trace mỗi câu.

    Lỗi MLflow lúc mở/đóng span chỉ được log; khối `with` của người gọi luôn chạy.
    """
    holder = ItemTrace()
    try:
        import mlflow

        # start_span (3.18.0) không nhận `inputs`: đặt sau khi mở span.
        span_cm = mlflow.start_span(name="eval_item", attributes={"eval.item_id": golden_id, "eval.kind": kind})
        span = span_cm.__enter__()
        try:  # lỗi ở đây không được làm span gốc treo mở (các câu sau sẽ lồng vào nó)
            span.set_inputs({"question": question})
        except Exception as exc:  # noqa: BLE001
            logger.warning("Không đặt được inputs cho span gốc: %s", type(exc).__name__)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Không mở được span gốc: %s", type(exc).__name__)
        with nullcontext():
            yield holder
        return
    trace_id = getattr(span, "trace_id", None)
    # Tracing không hoạt động thì MLflow trả NoOpSpan với id giả: không ghi vào bảng kết quả.
    holder.trace_id = trace_id if isinstance(trace_id, str) and trace_id.startswith("tr-") else None
    try:
        yield holder
    except BaseException as exc:
        try:
            span_cm.__exit__(type(exc), exc, exc.__traceback__)
        except Exception:  # noqa: BLE001
            pass
        raise
    else:
        try:
            if holder.output is not None:  # câu trả lời cuối: root span có outputs để xem nhanh trong UI
                span.set_outputs({"answer": holder.output})
        except Exception as exc:  # noqa: BLE001
            logger.warning("Không đặt được outputs cho span gốc: %s", type(exc).__name__)
        try:
            span_cm.__exit__(None, None, None)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Không đóng được span gốc: %s", type(exc).__name__)
