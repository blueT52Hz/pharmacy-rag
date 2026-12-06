"""Điều kiện chấp nhận một bundle build ở máy khác."""
import random
from typing import Iterable

import numpy as np

from rag.corpus.chunk_encoder import EncodedChunk
from rag.config import (
    BM25_B,
    BM25_K1,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    EMBEDDING_MODEL_REVISION,
    PARITY_MIN_COSINE,
    PARITY_SAMPLE,
)
from rag.corpus.corpus_meta_store import chunk_config
from rag.retrieval.text_embedder import TextEmbedder


def find_mismatches(build: dict, export_json: dict) -> list[str]:
    """Đối chiếu build.json với export.json trên MinIO và cấu hình RAG đang chạy."""
    checks = {
        "inputSha256": (build.get("inputSha256"), export_json["sha256"]),
        "documentsByType": (build.get("documentsByType"), export_json["expectedCounts"]),
        "model": (build.get("model"), EMBEDDING_MODEL),
        "modelRevision": (build.get("modelRevision"), EMBEDDING_MODEL_REVISION),
        "dim": (build.get("dim"), EMBEDDING_DIM),
        "chunk": (build.get("chunk"), chunk_config()),
        "bm25.k1": (build.get("bm25", {}).get("k1"), BM25_K1),
        "bm25.b": (build.get("bm25", {}).get("b"), BM25_B),
    }
    return [f"{name}: bundle {got}, cần {want}" for name, (got, want) in checks.items() if got != want]


def find_incompatible_vectors(batches: Iterable[list[EncodedChunk]], total: int, embedder: TextEmbedder) -> list[str]:
    """Embed lại vài chunk bằng CPU tại chỗ; cosine thấp nghĩa là hai máy không cho cùng vector."""
    wanted = set(random.Random(0).sample(range(total), min(PARITY_SAMPLE, total)))
    sampled: list[EncodedChunk] = []
    offset = 0
    for batch in batches:
        sampled.extend(chunk for number, chunk in enumerate(batch, start=offset) if number in wanted)
        offset += len(batch)
    if offset != total or not sampled:
        return [f"bundle có {offset} chunk, build.json ghi {total}"]
    local = embedder.embed_passages([chunk.payload["text"] for chunk in sampled])
    problems = []
    for chunk, vector in zip(sampled, local):
        cosine = float(np.dot(chunk.dense, vector) / (np.linalg.norm(chunk.dense) * np.linalg.norm(vector)))
        if not cosine >= PARITY_MIN_COSINE:  # viết dạng phủ định để NaN cũng bị loại
            problems.append(f"{chunk.chunk_id}: cosine {cosine:.5f}")
    return problems
