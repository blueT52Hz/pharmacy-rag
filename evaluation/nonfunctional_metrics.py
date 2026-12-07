"""Chỉ số phi chức năng từ bài làm của runner: latency, token, cost, error rate. Hàm thuần, không gọi mạng."""
from __future__ import annotations

from evaluation.eval_runner import RunResult
from evaluation.metric_summary import percentile


def nonfunctional_summary(results: list[RunResult]) -> dict:
    """usage lấy khóa `kind`, `inputTokens`, `outputTokens`, `costUsd` như `UsageRecord.to_dict()`.

    Latency chỉ tính câu không lỗi. Cost cộng các lượt có giá; lượt LLM thiếu giá (nhà cung cấp không trả) đếm riêng
    ở `cost_unknown_calls`, không tự đoán. Embedding chạy local nên token embedding tách riêng.
    """
    ok = [r for r in results if not r.error]
    usage = [u for r in results for u in r.usage]
    llm = [u for u in usage if u.get("kind") == "llm"]
    tokens_in = sum(u.get("inputTokens") or 0 for u in llm)
    tokens_out = sum(u.get("outputTokens") or 0 for u in llm)
    latencies = [r.latency_s for r in ok]
    return {
        "n": len(results),
        "latency_p50": percentile(latencies, 0.5),
        "latency_p95": percentile(latencies, 0.95),
        "tokens_input_total": tokens_in,
        "tokens_output_total": tokens_out,
        "tokens_per_question_mean": (tokens_in + tokens_out) / len(results) if results else None,
        "embedding_tokens_total": sum(u.get("inputTokens") or 0 for u in usage if u.get("kind") == "embedding"),
        "cost_usd_total": sum(u["costUsd"] for u in llm if u.get("costUsd") is not None),
        "cost_unknown_calls": sum(1 for u in llm if u.get("costUsd") is None),
        "error_rate": (len(results) - len(ok)) / len(results) if results else None,
    }
