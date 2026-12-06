"""Nhận tín hiệu reindex trong tiến trình API: mỗi lúc một tiến trình con, giữ lại yêu cầu mới nhất."""
import logging
import subprocess
import sys
import threading

from qdrant_client import QdrantClient

from rag.config import PROJECT_ROOT
from rag.corpus.corpus_meta_store import read_meta
from rag.corpus.corpus_object_store import CorpusObjectStore, export_key
from rag.reindex.reindex_progress import PROGRESS_PATH, read_progress

logger = logging.getLogger("pharmacy-rag.supervisor")
RECENT_RUNS = 10
_RUN_KEYS = (
    "version", "status", "mode", "base", "startedAt", "finishedAt", "added", "updated", "deleted", "warnings", "error",
)


class ReindexSupervisor:
    def __init__(self, store: CorpusObjectStore, client: QdrantClient):
        self.store = store
        self.client = client
        self._lock = threading.Lock()
        self._running: tuple[str, bool] | None = None
        self._pending: tuple[str, bool] | None = None

    def submit(self, version: str, full: bool) -> str:
        """"started" | "queued" | "skipped"."""
        with self._lock:
            if self._running:
                self._pending = (version, full or bool(self._pending and self._pending[1]))
                return "queued"
            if self._already_indexed(version, full):
                return "skipped"
            self._running = (version, full)
        threading.Thread(target=self._work, daemon=True).start()
        return "started"

    def _already_indexed(self, version: str, full: bool) -> bool:
        if full:
            return False
        try:
            meta = read_meta(self.client)
        except Exception:  # không đọc được thì cứ chạy job, job sẽ báo lỗi rõ ràng
            logger.warning("Không đọc được corpus_meta", exc_info=True)
            return False
        return bool(meta) and meta.get("currentVersion") == version

    def _work(self) -> None:
        job = self._running
        # Chỉ dựa vào biến cục bộ: sau khi nhả khoá, `_running` có thể đã thuộc thread mới.
        while job:
            version, full = job
            try:
                command = [sys.executable, "-m", "rag.reindex.reindex_job", "--version", version]
                result = subprocess.run(command + (["--full"] if full else []), cwd=PROJECT_ROOT)
                if result.returncode:
                    logger.error("Job reindex %s thoát mã %s", version, result.returncode)
            except Exception:
                logger.exception("Không chạy được job reindex %s", version)
            with self._lock:
                following, self._pending = self._pending, None
                job = following if following and not self._already_indexed(*following) else None
                self._running = job

    def status(self) -> dict:
        """Cùng shape `RagReindexStatus` bên backend."""
        with self._lock:
            running, pending = self._running, self._pending
        meta = self._safe(lambda: read_meta(self.client), None)
        return {
            "state": "running" if running else "idle",
            "running": self._progress(*running) if running else None,
            "pending": {"version": pending[0], "full": pending[1]} if pending else None,
            "currentVersion": meta["currentVersion"] if meta else None,
            "stats": {key: meta["stats"][key] for key in ("drugs", "chunks")} if meta else None,
            "recentRuns": self._safe(lambda: self._recent_runs(running), []),
        }

    @staticmethod
    def _progress(version: str, full: bool) -> dict:
        progress = read_progress(PROGRESS_PATH)
        if progress and progress.get("version") == version:
            return progress
        return {"version": version, "full": full, "phase": "download", "processed": 0, "total": 0}

    def _recent_runs(self, running: tuple[str, bool] | None) -> list[dict]:
        runs: list[dict] = []
        for version in reversed(self.store.list_versions()):
            # Manifest của lần đang chạy là bản ghi sẵn "failed", chưa phải kết quả.
            if running and version == running[0]:
                continue
            manifest = self.store.get_json(export_key(version, "manifest.json"))
            if manifest:
                runs.append({key: manifest.get(key) for key in _RUN_KEYS})
            if len(runs) >= RECENT_RUNS:
                break
        return runs

    @staticmethod
    def _safe(read, fallback):
        try:
            return read()
        except Exception:
            logger.warning("Không đọc được trạng thái corpus", exc_info=True)
            return fallback
