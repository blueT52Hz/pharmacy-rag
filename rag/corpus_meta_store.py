"""`corpus_meta`: một point duy nhất mô tả corpus đang phục vụ (model, tham số, phiên bản, thống kê)."""
import uuid
from datetime import datetime, timezone

from qdrant_client import QdrantClient, models

from rag.config import (
    BM25_B,
    BM25_K1,
    CHUNK_OVERLAP_SENTENCES,
    CHUNK_SIZE,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    EMBEDDING_MODEL_REVISION,
    QDRANT_META_COLLECTION,
)

_POINT_ID = str(uuid.uuid5(uuid.NAMESPACE_URL, "corpus_meta"))


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def chunk_config() -> dict:
    return {"size": CHUNK_SIZE, "overlapSentences": CHUNK_OVERLAP_SENTENCES}


def is_compatible(meta: dict) -> bool:
    """Model hoặc cách chunk khác cấu hình hiện tại thì vector cũ không dùng tiếp được."""
    return (
        meta.get("model") == EMBEDDING_MODEL
        and meta.get("modelRevision") == EMBEDDING_MODEL_REVISION
        and meta.get("chunk") == chunk_config()
    )


def build_meta(version: str, collection: str, avg_len: float, documents_by_type: dict[str, int], chunks: int) -> dict:
    return {
        "model": EMBEDDING_MODEL,
        "modelRevision": EMBEDDING_MODEL_REVISION,
        "dim": EMBEDDING_DIM,
        "chunk": chunk_config(),
        "bm25": {"k1": BM25_K1, "b": BM25_B, "avgLen": avg_len},
        "currentVersion": version,
        "collection": collection,
        "stats": {
            "drugs": documents_by_type.get("drug_overview", 0),
            "chunks": chunks,
            "documentsByType": documents_by_type,
        },
        "updatedAt": now_iso(),
        "lastCheckedAt": now_iso(),
    }


def read_meta(client: QdrantClient) -> dict | None:
    if not client.collection_exists(QDRANT_META_COLLECTION):
        return None
    points = client.retrieve(QDRANT_META_COLLECTION, ids=[_POINT_ID], with_payload=True)
    return points[0].payload if points else None


def write_meta(client: QdrantClient, meta: dict) -> None:
    if not client.collection_exists(QDRANT_META_COLLECTION):
        # Qdrant bắt buộc có vector; vector 1 chiều giả, không dùng để tìm.
        client.create_collection(
            QDRANT_META_COLLECTION,
            vectors_config={"dense": models.VectorParams(size=1, distance=models.Distance.DOT)},
        )
    client.upsert(
        QDRANT_META_COLLECTION,
        points=[models.PointStruct(id=_POINT_ID, vector={"dense": [1.0]}, payload=meta)],
        wait=True,
    )
