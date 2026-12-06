"""CLI chạy một lần index trong tiến trình riêng.

python -m rag.reindex.reindex_job --version 20261205-020000 [--full]
python -m rag.reindex.reindex_job --latest --full     # build lần đầu bằng tay
Mã thoát: 0 thành công, 1 lỗi, 2 đang có job khác.
"""
import argparse
import logging
import os
import sys

from rag.config import RAG_INDEX_THREADS
from rag.reindex.reindex_lock import acquire_reindex_lock

logger = logging.getLogger("pharmacy-rag.reindex")


def _limit_resources() -> None:
    """Gọi trước khi import torch: chừa CPU cho phần phục vụ chat."""
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(RAG_INDEX_THREADS)
    import torch

    torch.set_num_threads(RAG_INDEX_THREADS)
    if hasattr(os, "nice"):
        os.nice(10)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Index một phiên bản corpus vào Qdrant")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--version")
    target.add_argument("--latest", action="store_true", help="lấy phiên bản trong latest-export.json")
    parser.add_argument("--full", action="store_true", help="build lại toàn bộ")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    lock = acquire_reindex_lock()
    if lock is None:
        logger.error("Đang có job reindex khác")
        return 2
    with lock:
        _limit_resources()
        from rag.corpus.corpus_object_store import LATEST_EXPORT_KEY, CorpusObjectStore
        from rag.corpus.qdrant_corpus_store import QdrantCorpusStore, create_client
        from rag.reindex.reindex_progress import PROGRESS_PATH
        from rag.reindex.reindex_runner import ReindexRunner
        from rag.retrieval.text_embedder import TextEmbedder

        store = CorpusObjectStore()
        version = args.version
        if args.latest:
            latest = store.get_json(LATEST_EXPORT_KEY)
            if latest is None:
                logger.error("Chưa có bản export nào")
                return 1
            version = latest["version"]
        client = create_client()
        runner = ReindexRunner(store, QdrantCorpusStore(client), client, TextEmbedder, PROGRESS_PATH)
        manifest = runner.run(version, args.full)
        logger.info("Phiên bản %s: %s", version, manifest["status"])
        return 0 if manifest["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
