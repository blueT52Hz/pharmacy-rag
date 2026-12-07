"""Dựng và kiểm tra collection Qdrant eval từ corpus fixture-v1.

Không dùng `rag.reindex.import_vectors` vì nó cần MinIO (export.json) và embed lại mẫu để kiểm tra.
Thay vào đó: `offline_build` (không cần Qdrant/MinIO) -> bundle vector cache local -> upsert + `publish_collection`
(đổi alias `drug_corpus`, ghi `corpus_meta` mà RAG đọc).

Phải gọi `stack_env.apply_rag_env()` trước khi import module này.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from evaluation.stack.stack_env import CACHE_DIR, FIXTURE_DIR
from evaluation.stack.fixture_manifest import COLLECTION, CORPUS_VERSION

_CORPUS_DIR = FIXTURE_DIR / "corpus"
_BUNDLE = CACHE_DIR / f"vectors-{CORPUS_VERSION}.tar.gz"
_REPO_ROOT = FIXTURE_DIR.parents[2]


def wait_qdrant_ready(timeout_s: int = 60) -> None:
    """Chờ Qdrant eval trả lời /healthz (URL lấy từ biến đã đặt bởi apply_rag_env)."""
    url = os.environ["QDRANT_URL"].rstrip("/") + "/healthz"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            urllib.request.urlopen(url, timeout=3)
            return
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            time.sleep(1)
    raise SystemExit(f"Qdrant eval không sẵn sàng sau {timeout_s}s ({url}).")


def _bundle_build_json() -> dict | None:
    """build.json trong bundle cache; None nếu chưa có hoặc file hỏng (tar cụt, JSON lỗi)."""
    if not _BUNDLE.exists():
        return None
    try:
        with tarfile.open(_BUNDLE, "r:gz") as archive:
            member = archive.extractfile("build.json")
            return json.loads(member.read()) if member else None
    except (tarfile.TarError, EOFError, OSError, KeyError, ValueError):
        return None


def _bundle_is_current(build: dict, export: dict) -> bool:
    """Bundle cache dùng được: cùng corpus và cùng cấu hình embedding/chunk với RAG hiện hành.

    Cố ý không gọi `find_mismatches` của rag (kéo theo import model embedding chỉ để so vài trường).
    """
    from rag import config
    from rag.corpus.corpus_meta_store import chunk_config

    return (
        build.get("inputSha256") == export["sha256"]
        and build.get("documentsByType") == export["expectedCounts"]
        and build.get("model") == config.EMBEDDING_MODEL
        and build.get("modelRevision") == config.EMBEDDING_MODEL_REVISION
        and build.get("dim") == config.EMBEDDING_DIM
        and build.get("chunk") == chunk_config()
    )


def ensure_vector_bundle() -> "Path":
    """Dùng bundle cache nếu còn khớp corpus và cấu hình embedding, không thì embed lại bằng offline_build."""
    export = json.loads((_CORPUS_DIR / "export.json").read_text(encoding="utf-8"))
    build = _bundle_build_json()
    if build and _bundle_is_current(build, export):
        return _BUNDLE
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # Ghi vào file tạm rồi đổi tên: offline_build bị ngắt giữa chừng không để lại bundle cụt trông như hợp lệ.
    partial = _BUNDLE.with_name(_BUNDLE.name + ".part")
    partial.unlink(missing_ok=True)
    subprocess.run(
        [
            sys.executable, "-m", "rag.reindex.offline_build",
            "--input", str(_CORPUS_DIR / "documents.jsonl.gz"),
            "--export-json", str(_CORPUS_DIR / "export.json"),
            "--out", str(partial),
        ],
        cwd=_REPO_ROOT,
        check=True,
    )
    os.replace(partial, _BUNDLE)
    return _BUNDLE


def index_bundle(bundle: "Path") -> int:
    """Nạp bundle vào Qdrant, đưa alias về collection mới. Trả số point."""
    from rag.corpus.corpus_publication import new_collection_name, publish_collection
    from rag.corpus.qdrant_corpus_store import QdrantCorpusStore, create_client
    from rag.reindex.vector_bundle import iter_bundle

    work = CACHE_DIR / "bundle-work"
    build, batches = iter_bundle(bundle, work)
    total = sum(build.get("chunksByType", {}).values())
    client = create_client()
    qdrant = QdrantCorpusStore(client)
    collection = new_collection_name(qdrant, build["version"])
    qdrant.create_collection(collection)
    for batch in batches:
        qdrant.upsert(collection, batch)
    qdrant.wait_green(collection)
    count = qdrant.count(collection)
    if count != total:
        raise SystemExit(f"Collection {collection} có {count} point, bundle có {total}")
    publish_collection(qdrant, client, collection, build["version"], build["bm25"]["avgLen"], build["documentsByType"])
    return count


def qdrant_matches_fixture() -> bool:
    """Alias `drug_corpus` trỏ collection fixture_v1, số point khớp bundle cache và `corpus_meta` khớp."""
    from rag.config import QDRANT_ALIAS
    from rag.corpus.corpus_meta_store import read_meta
    from rag.corpus.qdrant_corpus_store import QdrantCorpusStore, create_client

    build = _bundle_build_json()
    if not build:
        return False
    try:
        client = create_client()
        qdrant = QdrantCorpusStore(client)
        target = qdrant.resolve_alias(QDRANT_ALIAS)
        # new_collection_name có thể thêm hậu tố thời gian (_<epoch>) khi dựng lại cùng phiên bản.
        if not target or not re.fullmatch(rf"{re.escape(COLLECTION)}(_\d+)?", target):
            return False
        meta = read_meta(client) or {}
        if meta.get("currentVersion") != CORPUS_VERSION or meta.get("collection") != target:
            return False
        return qdrant.count(target) == sum(build.get("chunksByType", {}).values())
    except Exception:
        return False
