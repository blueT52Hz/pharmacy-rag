"""Trạng thái của một lượt hỏi, dùng chung giữa các vòng gọi công cụ."""
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from rag.retrieval.context_grade_record import GradeRecord
from rag.retrieval.hybrid_retriever import RetrievedChunk
from rag.chat.usage_record import UsageRecord

if TYPE_CHECKING:
    from rag.chat.chat_tracer import TurnTrace

_CONTEXT_GROUPS = ("mentions", "earlierMentions", "cart")


@dataclass
class ChatTurnContext:
    question: str
    history: list[dict]
    context: dict  # {mentions, earlierMentions, cart}: mỗi mục {productId, name, drugId}
    command: str | None
    ticket: str | None
    top_k: int
    usage: list[UsageRecord] = field(default_factory=list)
    grade_log: list[GradeRecord] = field(default_factory=list)  # mỗi lần chấm ngữ cảnh một bản ghi, cho trace
    sources: list[RetrievedChunk] = field(default_factory=list)  # cộng dồn, số [n] = vị trí + 1
    corpus_version: str | None = None
    drug_ids: dict[str, str] = field(default_factory=dict)  # productId -> drug_id của corpus
    debug: bool = False  # phát sự kiện `tool-debug` cho từng lời gọi công cụ
    trace: "TurnTrace | None" = None  # trace MLflow của lượt này; None khi không ghi

    def __post_init__(self) -> None:
        for group in _CONTEXT_GROUPS:
            self.learn_products(self.context.get(group, []))

    def learn_products(self, products: list[dict]) -> None:
        for product in products:
            if product.get("productId") and product.get("drugId"):
                self.drug_ids[product["productId"]] = product["drugId"]

    def drug_ids_of(self, product_ids: list[str]) -> list[str]:
        return list(dict.fromkeys(self.drug_ids[i] for i in product_ids if i in self.drug_ids))

    def add_sources(self, chunks: list[RetrievedChunk]) -> list[tuple[int, RetrievedChunk]]:
        """Thêm đoạn mới vào danh sách nguồn; trả (số thứ tự, đoạn) cho đúng các đoạn của lần tìm này."""
        numbers = {chunk.chunk_id: number for number, chunk in enumerate(self.sources, start=1)}
        numbered = []
        for chunk in chunks:
            if chunk.chunk_id not in numbers:
                self.sources.append(chunk)
                numbers[chunk.chunk_id] = len(self.sources)
            numbered.append((numbers[chunk.chunk_id], chunk))
        return numbered
