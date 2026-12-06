"""Phần dùng chung khi một collection mới được đưa vào phục vụ, và dọn MinIO sau khi index xong."""
import logging
import time

from qdrant_client import QdrantClient

from rag.config import QDRANT_ALIAS
from rag.corpus.corpus_meta_store import build_meta, write_meta
from rag.corpus.corpus_object_store import CorpusObjectStore, export_key
from rag.corpus.corpus_retention import select_documents_to_delete
from rag.corpus.qdrant_corpus_store import QdrantCorpusStore

logger = logging.getLogger("pharmacy-rag.publication")


def new_collection_name(qdrant: QdrantCorpusStore, version: str) -> str:
    """Không bao giờ trùng collection đang phục vụ (build lại toàn bộ cùng phiên bản)."""
    name = f"{QDRANT_ALIAS}_{version}"
    return f"{name}_{int(time.time())}" if qdrant.resolve_alias(QDRANT_ALIAS) == name else name


def publish_collection(
    qdrant: QdrantCorpusStore,
    client: QdrantClient,
    collection: str,
    version: str,
    avg_len: float,
    documents_by_type: dict[str, int],
) -> None:
    """Đổi alias, ghi `corpus_meta` ngay (alias đã phục vụ dữ liệu mới), rồi xoá collection cũ và đồ dở dang."""
    qdrant.switch_alias(QDRANT_ALIAS, collection)
    write_meta(client, build_meta(version, collection, avg_len, documents_by_type, qdrant.count(collection)))
    try:
        for name in qdrant.list_collections(f"{QDRANT_ALIAS}_"):
            if name != collection:
                qdrant.drop_collection(name)
    except Exception:
        logger.warning("Không xoá được collection cũ", exc_info=True)


def prune_documents(store: CorpusObjectStore) -> None:
    """Lỗi dọn dẹp chỉ ghi log: phiên bản đã index xong."""
    try:
        manifests = {
            version: store.get_json(export_key(version, "manifest.json")) for version in store.list_versions()
        }
        for version in select_documents_to_delete(manifests):
            key = export_key(version, "documents.jsonl.gz")
            if store.exists(key):
                store.delete(key)
    except Exception:
        logger.warning("Không dọn được bản export cũ trên MinIO", exc_info=True)
