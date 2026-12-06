"""Build toàn bộ vector từ file export, không cần Qdrant hay MinIO (chạy trên Colab GPU).

python -m rag.reindex.offline_build --input documents.jsonl.gz --export-json export.json --device cuda --out vectors.tar.gz
"""
import argparse
import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from rag.corpus.chunk_encoder import ChunkEncoder, compute_avg_chunk_length
from rag.config import BM25_B, BM25_K1, EMBEDDING_DIM, EMBEDDING_MODEL, EMBEDDING_MODEL_REVISION, INDEX_BATCH_SIZE
from rag.corpus.corpus_export_file import iter_documents, verify_export_file
from rag.corpus.corpus_meta_store import chunk_config
from rag.retrieval.text_embedder import TextEmbedder
from rag.reindex.vector_bundle import BundleWriter

_REPORT_EVERY = 1000


def _encode_all(gz_path: Path, encoder: ChunkEncoder, writer: BundleWriter, version: str, total: int) -> Counter:
    chunks_by_type: Counter = Counter()
    batch: list[dict] = []
    done = reported = 0

    def flush() -> None:
        encoded = encoder.encode(batch, version)
        chunks_by_type.update(chunk.payload["doc_type"] for chunk in encoded)
        writer.add(encoded)

    for doc in iter_documents(gz_path):
        batch.append(doc)
        if len(batch) < INDEX_BATCH_SIZE:
            continue
        flush()
        done += len(batch)
        batch.clear()
        if done - reported >= _REPORT_EVERY:
            reported = done
            print(f"{done}/{total} tài liệu, {writer.rows} chunk", flush=True)
    if batch:
        flush()
    return chunks_by_type


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build vector offline từ file export corpus")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--export-json", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path, help="mặc định vectors-<version>.tar.gz")
    parser.add_argument("--commit", default="", help="commit của pharmacy-rag dùng để build")
    args = parser.parse_args(argv)

    started = time.monotonic()
    export_json = json.loads(args.export_json.read_text(encoding="utf-8"))
    version = export_json["version"]
    counts = verify_export_file(args.input, export_json)
    avg_len, total_chunks = compute_avg_chunk_length(iter_documents(args.input))
    print(f"Phiên bản {version}: {sum(counts.values())} tài liệu, {total_chunks} chunk", flush=True)

    out = args.out or Path(f"vectors-{version}.tar.gz")
    with tempfile.TemporaryDirectory() as work:
        writer = BundleWriter(Path(work))
        encoder = ChunkEncoder(TextEmbedder(device=args.device), avg_len)
        chunks_by_type = _encode_all(args.input, encoder, writer, version, sum(counts.values()))
        writer.finish(
            {
                "version": version,
                "inputSha256": export_json["sha256"],
                "model": EMBEDDING_MODEL,
                "modelRevision": EMBEDDING_MODEL_REVISION,
                "dim": EMBEDDING_DIM,
                "chunk": chunk_config(),
                "bm25": {"k1": BM25_K1, "b": BM25_B, "avgLen": avg_len},
                "documentsByType": counts,
                "chunksByType": dict(chunks_by_type),
                "ragCommit": args.commit,
                "device": args.device,
                "durationSec": round(time.monotonic() - started),
            },
            out,
        )
    print(f"Xong: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
