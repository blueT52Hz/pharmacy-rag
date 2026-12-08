"""Đếm token và tiền của mọi lời gọi judge trong một lượt eval (mọi lời gọi đi qua OpenRouterJudge).

Bộ đếm toàn cục theo tiến trình, an toàn đa luồng (chế độ `evaluate` gọi judge song song). Lượt chạy gọi `reset()` ở đầu
và `snapshot()` ở cuối để đưa vào kết quả và MLflow (khóa `judge/*`).
Chỉ đếm lời gọi có trả `usage`; lời gọi hết hạn (TimeoutError) hoặc lỗi không có usage nên không được cộng: số liệu có
thể thấp hơn thực tế đúng bằng phần tiền của các lời gọi đó.
"""
import logging
import threading

log = logging.getLogger(__name__)
_lock = threading.Lock()
_state: dict = {}


def reset() -> None:
    with _lock:
        _state.clear()
        _state.update(calls=0, input_tokens=0, output_tokens=0, cost_usd_total=0.0, cost_unknown_calls=0)


def record(usage) -> None:
    """`usage` của response OpenAI/OpenRouter (có thể None). Lỗi đọc chỉ ghi log, không làm hỏng lời gọi chấm."""
    try:
        cost = getattr(usage, "cost", None)  # OpenRouter: tính bằng credit, 1 credit = 1 USD
        prompt, completion = int(usage.prompt_tokens), int(usage.completion_tokens)
    except (AttributeError, TypeError, ValueError):
        log.warning("Không đọc được usage của judge", exc_info=True)
        return
    with _lock:
        if not _state:
            reset()
        _state["calls"] += 1
        _state["input_tokens"] += prompt
        _state["output_tokens"] += completion
        if cost is None:
            _state["cost_unknown_calls"] += 1  # nhà cung cấp không trả giá: không tự đoán
        else:
            _state["cost_usd_total"] += float(cost)


def snapshot() -> dict:
    with _lock:
        return dict(_state) if _state else {"calls": 0, "input_tokens": 0, "output_tokens": 0,
                                            "cost_usd_total": 0.0, "cost_unknown_calls": 0}
