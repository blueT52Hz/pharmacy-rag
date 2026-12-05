"""Chọn bản `documents.jsonl.gz` được xoá. manifest, export.json và diff giữ vĩnh viễn."""
from rag.config import RETAIN_RECENT_FULL


def select_documents_to_delete(manifests: dict[str, dict | None], keep_recent: int = RETAIN_RECENT_FULL) -> list[str]:
    """Giữ: bản base, bản index thành công đầu tiên mỗi tháng, `keep_recent` bản mới nhất."""
    versions = sorted(manifests)
    keep = set(versions[-keep_recent:]) if keep_recent > 0 else set()
    months_seen: set[str] = set()
    for version in versions:
        manifest = manifests[version]
        if not manifest:
            continue
        if manifest.get("base"):
            keep.add(version)
        if manifest.get("status") == "succeeded" and version[:6] not in months_seen:
            months_seen.add(version[:6])
            keep.add(version)
    return [version for version in versions if version not in keep]
