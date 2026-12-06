"""Tìm kiến thức: xác định thuốc (id cho trước hoặc nhận diện theo tên) -> hybrid search Qdrant -> chèn tổng quan."""
import logging
import time
from dataclasses import dataclass

from qdrant_client import QdrantClient

from rag.config import EMBEDDING_MODEL
from rag.corpus_meta_store import read_meta
from rag.drug_mention_detector import DetectedDrugs, build_drug_filter, detect_drugs
from rag.hybrid_retriever import HybridRetriever, RetrievedChunk
from rag.text_embedder import TextEmbedder
from rag.usage_record import UsageRecord

logger = logging.getLogger("pharmacy-rag.pipeline")
META_CACHE_SECONDS = 30


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    corpus_version: str
    notes: list[str]


class CorpusNotReady(Exception):
    """Chưa có `corpus_meta`: kho kiến thức chưa build xong lần đầu."""


class RagPipeline:
    def __init__(self, client: QdrantClient, embedder: TextEmbedder):
        self.client = client
        self.embedder = embedder
        self.retriever = HybridRetriever(client, embedder)
        self._meta: dict | None = None
        self._meta_read_at = 0.0

    def meta(self) -> dict | None:
        # Chỉ cache khi đã có corpus, để lần build đầu xong là dùng được ngay.
        if self._meta is None or time.monotonic() - self._meta_read_at > META_CACHE_SECONDS:
            self._meta = read_meta(self.client)
            self._meta_read_at = time.monotonic()
        return self._meta

    def stats(self) -> dict:
        meta = self.meta()
        return {key: meta["stats"][key] if meta else 0 for key in ("drugs", "chunks")}

    def _embedding_usage(self, question: str) -> UsageRecord:
        # Model chạy local nên không tốn tiền.
        return UsageRecord(
            kind="embedding",
            model=EMBEDDING_MODEL,
            input_tokens=self.embedder.count_query_tokens(question),
            output_tokens=0,
            cost_usd=0.0,
        )

    def _pinned_drugs(self, drug_ids: list[str]) -> DetectedDrugs:
        """Thuốc đã biết chính xác id (người dùng `@`): lấy payload tổng quan thay vì đoán theo tên."""
        representatives: dict[str, dict] = {}
        for chunk in self.retriever.overview_chunks(drug_ids):
            representatives.setdefault(chunk.payload["drug_id"], chunk.payload)
        drugs = list(representatives.values())
        ddinter_ids = sorted({item for drug in drugs for item in drug.get("ddinter_ids") or []})
        return DetectedDrugs(drugs=drugs, ddinter_ids=ddinter_ids)

    def knowledge_search(
        self, question: str, drug_ids: list[str], top_k: int, usage: list[UsageRecord]
    ) -> RetrievalResult:
        meta = self.meta()
        if meta is None:
            raise CorpusNotReady()
        try:
            usage.append(self._embedding_usage(question))
        except Exception:  # đếm token hỏng không được làm hỏng việc trả lời
            logger.warning("Không đếm được token embedding", exc_info=True)
        detected = self._pinned_drugs(drug_ids) if drug_ids else DetectedDrugs()
        if not detected.drugs:  # không chỉ định, hoặc thuốc chưa có trong corpus
            detected = detect_drugs(question, self.retriever)
        found = self.retriever.search(question, top_k, build_drug_filter(detected))
        # Tổng quan của thuốc được hỏi luôn đứng đầu, để AI thấy dòng "Chưa có dữ liệu trong corpus".
        overviews = self.retriever.overview_chunks([drug["drug_id"] for drug in detected.drugs])
        by_id = {chunk.chunk_id: chunk for chunk in found}
        merged = {chunk.chunk_id: by_id.get(chunk.chunk_id, chunk) for chunk in overviews}
        for chunk in found:
            merged.setdefault(chunk.chunk_id, chunk)
        return RetrievalResult(list(merged.values()), meta["currentVersion"], detected.notes)
