"""Tìm trong Qdrant: prefetch dense (ngữ nghĩa) và sparse (BM25), gộp thứ hạng bằng RRF."""
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from rag.retrieval.bm25_sparse_encoder import encode_query
from rag.config import QDRANT_ALIAS
from rag.settings.settings_models import RetrievalSettings
from rag.retrieval.text_embedder import TextEmbedder

_OVERVIEW_SCROLL_LIMIT = 100


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    doc_type: str
    section: str
    title: str
    text: str
    score: float  # điểm RRF; 0 với chunk tổng quan được chèn thêm
    payload: dict


def to_chunk(payload: dict, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=payload["chunk_id"],
        doc_id=payload["doc_id"],
        doc_type=payload["doc_type"],
        section=payload["section"],
        title=payload["title"],
        text=payload["text"],
        score=score,
        payload=payload,
    )


class HybridRetriever:
    def __init__(self, client: QdrantClient, embedder: TextEmbedder, settings: RetrievalSettings):
        self.client = client
        self.embedder = embedder
        self.settings = settings

    def search(self, question: str, limit: int, query_filter: models.Filter | None = None) -> list[RetrievedChunk]:
        dense = self.embedder.embed_query(question)
        prefetch_limit = self.settings.prefetch_limit
        prefetch = [models.Prefetch(query=dense, using="dense", limit=prefetch_limit, filter=query_filter)]
        sparse = encode_query(question)
        if sparse.indices:  # câu hỏi toàn ký tự đặc biệt thì chỉ còn dense
            vector = models.SparseVector(indices=sparse.indices, values=sparse.values)
            prefetch.append(models.Prefetch(query=vector, using="sparse", limit=prefetch_limit, filter=query_filter))
        response = self.client.query_points(
            QDRANT_ALIAS,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return [to_chunk(point.payload, point.score) for point in response.points]

    def overview_chunks(self, drug_ids: list[str]) -> list[RetrievedChunk]:
        """Chunk tổng quan của các thuốc, theo thứ tự `drug_ids` rồi thứ tự chunk."""
        if not drug_ids:
            return []
        scroll_filter = models.Filter(
            must=[
                models.FieldCondition(key="doc_type", match=models.MatchValue(value="drug_overview")),
                models.FieldCondition(key="drug_id", match=models.MatchAny(any=drug_ids)),
            ]
        )
        points, _ = self.client.scroll(
            QDRANT_ALIAS,
            scroll_filter=scroll_filter,
            limit=_OVERVIEW_SCROLL_LIMIT,
            with_payload=True,
            with_vectors=False,
        )
        ordered = sorted(
            (point.payload for point in points),
            key=lambda payload: (drug_ids.index(payload["drug_id"]), payload["chunk_index"]),
        )
        return [to_chunk(payload, 0.0) for payload in ordered]
