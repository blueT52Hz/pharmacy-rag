"""Thao tác trên collection tài liệu trong Qdrant."""
import time

from qdrant_client import QdrantClient, models

from rag.corpus.chunk_encoder import EncodedChunk
from rag.config import EMBEDDING_DIM, QDRANT_API_KEY, QDRANT_URL

DENSE = "dense"
SPARSE = "sparse"
_KEYWORD_FIELDS = ("doc_id", "doc_type", "section", "drug_id", "ddinter_ids", "registration_number")
_DELETE_BATCH = 500
_SCROLL_BATCH = 2000
# Chờ Qdrant merge segment và dựng HNSW. Build 374k chunk trên VPS 4 vCPU mất khoảng 27 phút.
GREEN_TIMEOUT_S = 2 * 60 * 60


def create_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None, timeout=60)


class QdrantCorpusStore:
    def __init__(self, client: QdrantClient):
        self.client = client

    def create_collection(self, name: str) -> None:
        """Tạo mới; collection cùng tên còn sót từ lần chạy hỏng thì xoá trước."""
        if self.client.collection_exists(name):
            self.client.delete_collection(name)
        self.client.create_collection(
            name,
            vectors_config={
                DENSE: models.VectorParams(size=EMBEDDING_DIM, distance=models.Distance.COSINE, on_disk=False)
            },
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        for field in _KEYWORD_FIELDS:
            self.client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)
        self.client.create_payload_index(
            name,
            "drug_name",
            models.TextIndexParams(type=models.TextIndexType.TEXT, tokenizer=models.TokenizerType.WORD, lowercase=True),
        )

    def upsert(self, collection: str, chunks: list[EncodedChunk]) -> None:
        if not chunks:
            return
        points = [
            models.PointStruct(
                id=chunk.point_id,
                vector={
                    DENSE: chunk.dense.tolist(),
                    SPARSE: models.SparseVector(indices=chunk.sparse.indices, values=chunk.sparse.values),
                },
                payload=chunk.payload,
            )
            for chunk in chunks
        ]
        self.client.upsert(collection, points=points, wait=True)

    def delete_docs(self, collection: str, doc_ids: list[str]) -> None:
        for start in range(0, len(doc_ids), _DELETE_BATCH):
            match = models.MatchAny(any=doc_ids[start : start + _DELETE_BATCH])
            selector = models.Filter(must=[models.FieldCondition(key="doc_id", match=match)])
            self.client.delete(collection, points_selector=models.FilterSelector(filter=selector), wait=True)

    def scroll_doc_hashes(
        self, collection: str, newer_than: str | None = None, newer: set[str] | None = None
    ) -> dict[str, str]:
        """doc_id -> content_hash. Có `newer_than`: thêm vào `newer` các doc ghi bởi phiên bản sau đó."""
        hashes: dict[str, str] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection,
                limit=_SCROLL_BATCH,
                offset=offset,
                with_payload=["doc_id", "content_hash", "corpus_version"],
                with_vectors=False,
            )
            for point in points:
                doc_id = point.payload["doc_id"]
                hashes[doc_id] = point.payload["content_hash"]
                if newer is not None and newer_than and point.payload["corpus_version"] > newer_than:
                    newer.add(doc_id)
            if offset is None:
                return hashes

    def resolve_alias(self, alias: str) -> str | None:
        for item in self.client.get_aliases().aliases:
            if item.alias_name == alias:
                return item.collection_name
        return None

    def switch_alias(self, alias: str, collection: str) -> str | None:
        """Đổi alias trong một lệnh để người đang hỏi không gặp lúc alias trống. Trả collection cũ."""
        previous = self.resolve_alias(alias)
        operations: list = []
        if previous is not None:
            operations.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias)))
        operations.append(
            models.CreateAliasOperation(create_alias=models.CreateAlias(collection_name=collection, alias_name=alias))
        )
        self.client.update_collection_aliases(change_aliases_operations=operations)
        return previous

    def drop_collection(self, name: str) -> None:
        self.client.delete_collection(name)

    def list_collections(self, prefix: str) -> list[str]:
        return [item.name for item in self.client.get_collections().collections if item.name.startswith(prefix)]

    def wait_green(self, collection: str, timeout_s: int = GREEN_TIMEOUT_S) -> None:
        deadline = time.monotonic() + timeout_s
        while self.client.get_collection(collection).status != models.CollectionStatus.GREEN:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Collection {collection} chưa sẵn sàng sau {timeout_s} giây")
            time.sleep(2)

    def count(self, collection: str) -> int:
        return self.client.count(collection, exact=True).count
