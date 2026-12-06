"""`manifest.json` của một lần index, và cảnh báo khi số tài liệu giảm mạnh."""
from rag.config import BM25_B, BM25_K1, EMBEDDING_MODEL, EMBEDDING_MODEL_REVISION, SHRINK_WARN_RATIO
from rag.corpus.corpus_meta_store import chunk_config, now_iso


def compute_warnings(prev: dict[str, int] | None, new: dict[str, int], ratio: float = SHRINK_WARN_RATIO) -> list[str]:
    warnings = []
    for doc_type, before in (prev or {}).items():
        after = new.get(doc_type, 0)
        if before > 0 and (before - after) / before > ratio:
            warnings.append(f"{doc_type} giảm {round((before - after) * 100 / before)}% ({before} -> {after})")
    return warnings


def build_manifest(**fields) -> dict:
    """Khoá camelCase; `status`, `mode`, số liệu thêm / sửa / xoá do job truyền vào."""
    manifest = {
        "version": None,
        "status": "failed",
        "mode": "incremental",
        "base": False,
        "builtOn": "vps",
        "startedAt": now_iso(),
        "finishedAt": now_iso(),
        "model": EMBEDDING_MODEL,
        "modelRevision": EMBEDDING_MODEL_REVISION,
        "chunk": chunk_config(),
        "bm25": {"k1": BM25_K1, "b": BM25_B, "avgLen": None},
        "documentsByType": {},
        "chunksByType": {},
        "added": 0,
        "updated": 0,
        "deleted": 0,
        "warnings": [],
        "error": None,
    }
    unknown = set(fields) - set(manifest)
    if unknown:
        raise ValueError(f"Khoá manifest không biết: {sorted(unknown)}")
    manifest.update(fields)
    return manifest
