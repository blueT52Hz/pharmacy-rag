"""Một lần index: tải và kiểm file export, cập nhật Qdrant, ghi manifest và diff lên MinIO."""
import logging
import shutil
from pathlib import Path
from typing import Callable

from qdrant_client import QdrantClient

from rag.config import BM25_B, BM25_K1, QDRANT_ALIAS, WORK_DIR
from rag.corpus.corpus_diff_writer import CorpusDiffWriter
from rag.corpus.corpus_export_file import verify_export_file
from rag.corpus.corpus_meta_store import build_meta, is_compatible, now_iso, read_meta, write_meta
from rag.corpus.corpus_object_store import CorpusObjectStore, export_key
from rag.corpus.corpus_publication import new_collection_name, prune_documents, publish_collection
from rag.corpus.qdrant_corpus_store import QdrantCorpusStore
from rag.reindex.reindex_index_steps import IndexStats, build_full, build_incremental
from rag.reindex.reindex_manifest import build_manifest, compute_warnings
from rag.reindex.reindex_progress import ReindexProgress
from rag.retrieval.text_embedder import TextEmbedder

logger = logging.getLogger("pharmacy-rag.reindex")
ERROR_MAX_CHARS = 500


class ReindexRunner:
    def __init__(
        self,
        store: CorpusObjectStore,
        qdrant: QdrantCorpusStore,
        client: QdrantClient,
        embedder_factory: Callable[[], TextEmbedder],
        progress_path: Path,
    ):
        self.store = store
        self.qdrant = qdrant
        self.client = client
        self.embedder_factory = embedder_factory
        self.progress_path = progress_path

    def run(self, version: str, full: bool) -> dict:
        """Trả manifest đã ghi; không ném ra ngoài."""
        work = WORK_DIR / version
        started = now_iso()
        stats = IndexStats()
        fields: dict = {"version": version, "startedAt": started, "mode": "full" if full else "incremental"}
        diff: CorpusDiffWriter | None = None
        building: str | None = None
        try:
            shutil.rmtree(work, ignore_errors=True)
            work.mkdir(parents=True)
            progress = ReindexProgress(self.progress_path, version, full)
            progress.update(phase="download")
            meta = read_meta(self.client)
            live = self.qdrant.resolve_alias(QDRANT_ALIAS)
            full = full or meta is None or live is None or not is_compatible(meta)
            previous = self.store.get_json(export_key(version, "manifest.json"))
            fields.update(mode="full" if full else "incremental", base=bool(previous and previous.get("base")))

            export_json = self.store.get_json(export_key(version, "export.json"))
            if export_json is None:
                raise RuntimeError(f"Không có export.json của phiên bản {version}")
            gz_path = work / "documents.jsonl.gz"
            self.store.download(export_key(version, "documents.jsonl.gz"), gz_path)
            progress.update(phase="verify")
            counts = verify_export_file(gz_path, export_json)
            fields["documentsByType"] = counts
            progress.update(total=sum(counts.values()))
            # Ghi sẵn "failed": tiến trình bị giết (OOM) thì vẫn còn dấu vết.
            self._put_manifest(fields, stats, error="Job dừng giữa chừng")

            embedder = self.embedder_factory()
            if full:
                building = new_collection_name(self.qdrant, version)
                avg_len = build_full(self.qdrant, embedder, gz_path, version, building, stats, progress)
                publish_collection(self.qdrant, self.client, building, version, avg_len, counts)
                building = None
                fields["base"] = True
            else:
                avg_len = meta["bm25"]["avgLen"]
                diff = self._open_diff(version, work)
                build_incremental(
                    self.qdrant, embedder, gz_path, version, live, avg_len,
                    meta["currentVersion"], diff, stats, progress,
                )
                fields["warnings"] = compute_warnings(meta["stats"]["documentsByType"], counts)
            progress.update(phase="finalize")
            self._upload_diff(version, diff)
            fields["bm25"] = {"k1": BM25_K1, "b": BM25_B, "avgLen": avg_len}
            manifest = self._put_manifest(fields, stats, status="succeeded")
            if not full:
                total = self.qdrant.count(live)
                write_meta(self.client, build_meta(version, live, avg_len, counts, total))
            prune_documents(self.store)
            return manifest
        except Exception as error:
            logger.exception("Index phiên bản %s lỗi", version)
            return self._fail(version, fields, stats, diff, building, str(error)[:ERROR_MAX_CHARS])
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def _open_diff(self, version: str, work: Path) -> CorpusDiffWriter:
        path = work / "diff.jsonl.gz"
        key = export_key(version, "diff.jsonl.gz")
        if self.store.exists(key):
            self.store.download(key, path)
        return CorpusDiffWriter(path)

    def _upload_diff(self, version: str, diff: CorpusDiffWriter | None) -> None:
        if diff is not None and diff.close() > 0:
            self.store.upload_file(export_key(version, "diff.jsonl.gz"), diff.path, "application/gzip")

    def _put_manifest(self, fields: dict, stats: IndexStats, **extra) -> dict:
        manifest = build_manifest(
            **fields,
            **extra,
            finishedAt=now_iso(),
            chunksByType=dict(stats.chunks_by_type),
            added=stats.added,
            updated=stats.updated,
            deleted=stats.deleted,
        )
        self.store.put_json(export_key(manifest["version"], "manifest.json"), manifest)
        return manifest

    def _fail(
        self,
        version: str,
        fields: dict,
        stats: IndexStats,
        diff: CorpusDiffWriter | None,
        building: str | None,
        message: str,
    ) -> dict:
        """Không đổi `corpus_meta`. Phần đã sửa trong Qdrant vẫn được ghi diff để chuỗi diff không đứt."""
        try:
            # Collection đang dở chỉ xoá khi alias chưa trỏ vào nó.
            if building and self.qdrant.resolve_alias(QDRANT_ALIAS) != building:
                self.qdrant.drop_collection(building)
        except Exception:
            logger.warning("Không xoá được collection dở %s", building, exc_info=True)
        try:
            self._upload_diff(version, diff)
        except Exception:
            logger.exception("Không tải được diff của phiên bản %s", version)
        try:
            return self._put_manifest(fields, stats, status="failed", error=message)
        except Exception:
            logger.exception("Không ghi được manifest lỗi của phiên bản %s", version)
            return build_manifest(**fields, status="failed", error=message)
