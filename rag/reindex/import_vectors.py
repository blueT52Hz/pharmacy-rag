"""Nạp bundle build trên Colab vào Qdrant, không embed lại (trừ vài chunk kiểm tra).

python -m rag.reindex.import_vectors --file vectors-<version>.tar.gz
"""
import argparse
import logging
import shutil
import sys
from pathlib import Path

from rag.config import WORK_DIR
from rag.corpus.corpus_meta_store import now_iso
from rag.corpus.corpus_object_store import CorpusObjectStore, export_key
from rag.corpus.corpus_publication import new_collection_name, prune_documents, publish_collection
from rag.corpus.qdrant_corpus_store import QdrantCorpusStore, create_client
from rag.reindex.reindex_lock import acquire_reindex_lock
from rag.reindex.reindex_manifest import build_manifest
from rag.retrieval.text_embedder import TextEmbedder
from rag.reindex.vector_bundle import iter_bundle
from rag.reindex.vector_bundle_checks import find_incompatible_vectors, find_mismatches

logger = logging.getLogger("pharmacy-rag.import")


def _import(path: Path, work: Path) -> int:
    store = CorpusObjectStore()
    build, batches = iter_bundle(path, work)
    version = build["version"]
    export_json = store.get_json(export_key(version, "export.json"))
    if export_json is None:
        logger.error("MinIO không có export.json của phiên bản %s", version)
        return 1
    total = sum(build.get("chunksByType", {}).values())
    problems = find_mismatches(build, export_json) or find_incompatible_vectors(batches, total, TextEmbedder())
    if problems:
        logger.error("Từ chối import: %s", "; ".join(problems))
        return 1

    client = create_client()
    qdrant = QdrantCorpusStore(client)
    manifest_key = export_key(version, "manifest.json")
    fields = {
        "version": version,
        "mode": "full",
        "builtOn": "colab",
        "startedAt": now_iso(),
        "bm25": build["bm25"],
        "documentsByType": build["documentsByType"],
        "chunksByType": build["chunksByType"],
    }
    collection = new_collection_name(qdrant, version)
    try:
        qdrant.create_collection(collection)
        _, batches = iter_bundle(path, work)
        for batch in batches:
            qdrant.upsert(collection, batch)
        qdrant.wait_green(collection)
        if qdrant.count(collection) != total:
            raise RuntimeError(f"Collection có {qdrant.count(collection)} point, bundle có {total}")
        publish_collection(qdrant, client, collection, version, build["bm25"]["avgLen"], build["documentsByType"])
    except Exception as error:
        logger.exception("Import phiên bản %s lỗi", version)
        _record_failure(store, qdrant, collection, manifest_key, fields, str(error)[:500])
        return 1
    added = sum(build["documentsByType"].values())
    store.put_json(
        manifest_key, build_manifest(**fields, status="succeeded", base=True, finishedAt=now_iso(), added=added)
    )
    prune_documents(store)
    logger.info("Đã import phiên bản %s: %s chunk", version, total)
    return 0


def _record_failure(
    store: CorpusObjectStore, qdrant: QdrantCorpusStore, collection: str, key: str, fields: dict, message: str
) -> None:
    try:
        qdrant.drop_collection(collection)
        previous = store.get_json(key)
        # Không ghi đè kết quả thành công cũ của cùng phiên bản.
        if not previous or previous.get("status") != "succeeded":
            store.put_json(key, build_manifest(**fields, status="failed", finishedAt=now_iso(), error=message))
    except Exception:
        logger.exception("Không dọn được sau lần import lỗi")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import vector build offline vào Qdrant")
    parser.add_argument("--file", required=True, type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    lock = acquire_reindex_lock()
    if lock is None:
        logger.error("Đang có job reindex khác")
        return 2
    work = WORK_DIR / "import"
    with lock:
        try:
            return _import(args.file, work)
        finally:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
