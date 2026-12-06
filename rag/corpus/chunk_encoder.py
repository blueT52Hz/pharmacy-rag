"""Module lõi duy nhất biến tài liệu thành point: dùng chung cho reindex, build trên Colab và import."""
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from rag.retrieval.bm25_sparse_encoder import SparseVec, document_length, encode_document
from rag.corpus.corpus_chunker import CorpusChunk, chunk_document
from rag.retrieval.text_embedder import TextEmbedder


@dataclass
class EncodedChunk:
    chunk_id: str
    point_id: str
    dense: np.ndarray
    sparse: SparseVec
    payload: dict


def build_payload(doc: dict, chunk: CorpusChunk, corpus_version: str) -> dict:
    return {
        **doc["metadata"],
        "doc_id": doc["docId"],
        "doc_type": doc["docType"],
        "section": doc["section"],
        "title": doc["title"],
        "content_hash": doc["contentHash"],
        "chunk_id": chunk.chunk_id,
        "chunk_index": chunk.chunk_index,
        "text": chunk.text,
        "corpus_version": corpus_version,
    }


def compute_avg_chunk_length(docs: Iterable[dict]) -> tuple[float, int]:
    """(độ dài trung bình tính theo token trên mọi chunk, số chunk)."""
    total = chunks = 0
    for doc in docs:
        for chunk in chunk_document(doc["docId"], doc["text"]):
            total += document_length(chunk.text)
            chunks += 1
    return (total / chunks if chunks else 0.0), chunks


class ChunkEncoder:
    def __init__(self, embedder: TextEmbedder, avg_len: float):
        self.embedder = embedder
        self.avg_len = avg_len

    def encode(self, docs: list[dict], corpus_version: str) -> list[EncodedChunk]:
        pairs = [(doc, chunk) for doc in docs for chunk in chunk_document(doc["docId"], doc["text"])]
        if not pairs:
            return []
        dense = self.embedder.embed_passages([chunk.text for _, chunk in pairs])
        return [
            EncodedChunk(
                chunk_id=chunk.chunk_id,
                point_id=chunk.point_id,
                dense=vector,
                sparse=encode_document(chunk.text, self.avg_len),
                payload=build_payload(doc, chunk, corpus_version),
            )
            for (doc, chunk), vector in zip(pairs, dense)
        ]
