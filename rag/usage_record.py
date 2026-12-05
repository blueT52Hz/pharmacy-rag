"""Số liệu một lời gọi mô hình, gửi kèm sự kiện SSE `done` / `error` để BE lưu thống kê."""
from dataclasses import dataclass
from typing import Literal


@dataclass
class UsageRecord:
    kind: Literal["embedding", "llm"]
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None  # None = nhà cung cấp không trả giá, không tự đoán

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "model": self.model,
            "inputTokens": self.input_tokens,
            "outputTokens": self.output_tokens,
            "costUsd": self.cost_usd,
        }
