"""Hai cách đưa file export vào Qdrant: build toàn bộ vào collection mới, hoặc cập nhật từng phần."""
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from rag.corpus.chunk_encoder import ChunkEncoder, compute_avg_chunk_length
from rag.config import INDEX_BATCH_SIZE
from rag.corpus.corpus_chunker import chunk_document
from rag.corpus.corpus_diff_writer import CorpusDiffWriter
from rag.corpus.corpus_export_file import iter_documents
from rag.corpus.qdrant_corpus_store import QdrantCorpusStore
from rag.reindex.reindex_progress import ReindexProgress
from rag.retrieval.text_embedder import TextEmbedder


@dataclass
class IndexStats:
    chunks_by_type: Counter = field(default_factory=Counter)
    added: int = 0
    updated: int = 0
    deleted: int = 0


def _counted(docs: Iterator[dict], stats: IndexStats, progress: ReindexProgress) -> Iterator[dict]:
    for number, doc in enumerate(docs, start=1):
        stats.chunks_by_type[doc["docType"]] += len(chunk_document(doc["docId"], doc["text"]))
        if number % INDEX_BATCH_SIZE == 0:
            progress.update(processed=number)
        yield doc


def _batches(items: Iterator[dict]) -> Iterator[list[dict]]:
    batch: list[dict] = []
    for item in items:
        batch.append(item)
        if len(batch) >= INDEX_BATCH_SIZE:
            yield batch
            batch = []
    if batch:
        yield batch


def build_full(
    qdrant: QdrantCorpusStore,
    embedder: TextEmbedder,
    gz_path: Path,
    version: str,
    collection: str,
    stats: IndexStats,
    progress: ReindexProgress,
) -> float:
    """Trả độ dài chunk trung bình dùng cho BM25. Chưa đổi alias."""
    progress.update(phase="scan", processed=0)
    avg_len, _ = compute_avg_chunk_length(iter_documents(gz_path))
    qdrant.create_collection(collection)
    encoder = ChunkEncoder(embedder, avg_len)
    progress.update(phase="index", processed=0)
    for batch in _batches(_counted(iter_documents(gz_path), stats, progress)):
        qdrant.upsert(collection, encoder.encode(batch, version))
        stats.added += len(batch)
    progress.update(phase="finalize")
    qdrant.wait_green(collection)
    return avg_len


def _apply_batch(
    qdrant: QdrantCorpusStore,
    encoder: ChunkEncoder,
    collection: str,
    version: str,
    batch: list[tuple[str, dict]],
    diff: CorpusDiffWriter,
    stats: IndexStats,
) -> None:
    encoded = encoder.encode([doc for _, doc in batch], version)
    replaced = [doc["docId"] for op, doc in batch if op == "update"]
    qdrant.delete_docs(collection, replaced)
    try:
        qdrant.upsert(collection, encoded)
    except Exception:
        # Point cũ đã mất mà point mới chưa vào: diff phải ghi đúng trạng thái đó.
        for doc_id in replaced:
            diff.deleted(doc_id)
        raise
    for op, doc in batch:
        if op == "update":
            diff.updated(doc)
            stats.updated += 1
        else:
            diff.added(doc)
            stats.added += 1


def build_incremental(
    qdrant: QdrantCorpusStore,
    embedder: TextEmbedder,
    gz_path: Path,
    version: str,
    collection: str,
    avg_len: float,
    previous_version: str,
    diff: CorpusDiffWriter,
    stats: IndexStats,
    progress: ReindexProgress,
) -> None:
    progress.update(phase="scan", processed=0)
    unconfirmed: set[str] = set()
    existing = qdrant.scroll_doc_hashes(collection, newer_than=previous_version, newer=unconfirmed)
    encoder = ChunkEncoder(embedder, avg_len)

    def changes() -> Iterator[tuple[str, dict]]:
        for doc in _counted(iter_documents(gz_path), stats, progress):
            old_hash = existing.pop(doc["docId"], None)
            if old_hash is None:
                yield "add", doc
            elif old_hash != doc["contentHash"]:
                yield "update", doc
            elif doc["docId"] in unconfirmed:
                # Lần chạy bị giết giữa chừng đã ghi point này nhưng chưa kịp lưu diff.
                diff.updated(doc)

    progress.update(phase="index", processed=0)
    for batch in _batches(changes()):
        _apply_batch(qdrant, encoder, collection, version, batch, diff, stats)

    # Còn lại trong map = tài liệu không còn trong file export (file đã được kiểm đủ).
    progress.update(phase="delete", processed=0, total=len(existing))
    removed = list(existing)
    for start in range(0, len(removed), INDEX_BATCH_SIZE):
        doc_ids = removed[start : start + INDEX_BATCH_SIZE]
        qdrant.delete_docs(collection, doc_ids)
        for doc_id in doc_ids:
            diff.deleted(doc_id)
        stats.deleted += len(doc_ids)
        progress.update(processed=stats.deleted)
