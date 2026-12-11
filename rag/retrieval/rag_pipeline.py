"""Tìm kiến thức: xác định thuốc -> hybrid search Qdrant -> chèn tổng quan -> Jev đánh giá ngữ cảnh."""
import logging
import time
from dataclasses import dataclass

from qdrant_client import QdrantClient

from rag.corpus.corpus_meta_store import read_meta
from rag.retrieval.context_grade_record import GradeRecord
from rag.retrieval.context_grader import grade_chunks
from rag.retrieval.drug_mention_detector import DetectedDrugs, build_drug_filter, detect_drugs
from rag.retrieval.hybrid_retriever import HybridRetriever, RetrievedChunk
from rag.retrieval.query_rewriter import rewrite_query
from rag.settings.settings_models import Settings
from rag.retrieval.text_embedder import TextEmbedder
from rag.chat.usage_record import UsageRecord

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
    def __init__(self, client: QdrantClient, embedder: TextEmbedder, settings: Settings):
        self.client = client
        self.embedder = embedder
        self.settings = settings
        self.retriever = HybridRetriever(client, embedder, settings.retrieval)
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
            model=self.settings.index.embedding_model,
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
        self,
        question: str,
        drug_ids: list[str],
        top_k: int,
        usage: list[UsageRecord],
        grade_log: list[GradeRecord] | None = None,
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
            detected = detect_drugs(question, self.retriever, self.settings.retrieval)
        # Chỉ câu truy vấn tìm kiếm được viết lại; nhận diện thuốc ở trên dùng câu gốc của người dùng.
        query = rewrite_query(question, self.settings, usage)
        found = self._search(query, top_k, build_drug_filter(detected))
        # Chấm theo câu truy vấn của công cụ, không theo câu đã viết lại; tổng quan cũng bị chấm.
        chunks = grade_chunks(question, self._merge_overviews(found, detected), self.settings, usage, grade_log)
        return RetrievalResult(chunks, meta["currentVersion"], detected.notes)

    def _search(self, query: str, top_k: int, drug_filter) -> list[RetrievedChunk]:
        # Bật rerank: lấy nhiều ứng viên hơn, số giữ lại do top_n quyết định (top_k của request không áp dụng).
        config = self.settings.retrieval.reranker
        return self.retriever.search(query, config.candidates if config.enabled else top_k, drug_filter)

    def _merge_overviews(self, found: list[RetrievedChunk], detected: DetectedDrugs) -> list[RetrievedChunk]:
        """Chèn tổng quan của thuốc được hỏi lên đầu (bước đánh giá ngữ cảnh sau đó vẫn có thể loại hay xếp lại)."""
        if not self.settings.retrieval.prepend_overview:
            return list(found)
        overviews = self.retriever.overview_chunks([drug["drug_id"] for drug in detected.drugs])
        by_id = {chunk.chunk_id: chunk for chunk in found}
        merged = {chunk.chunk_id: by_id.get(chunk.chunk_id, chunk) for chunk in overviews}
        for chunk in found:
            merged.setdefault(chunk.chunk_id, chunk)
        return list(merged.values())
