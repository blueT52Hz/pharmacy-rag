"""Khoá file để mỗi lúc chỉ một job ghi vào Qdrant. Tiến trình chết thì hệ điều hành tự nhả khoá."""
import logging
from typing import IO

from rag.config import WORK_DIR

logger = logging.getLogger("pharmacy-rag.lock")


def acquire_reindex_lock() -> IO | None:
    """Trả file đang giữ khoá (giữ tham chiếu tới khi xong việc), None khi job khác đang chạy."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    handle = open(WORK_DIR / "reindex.lock", "w")
    try:
        import fcntl
    except ImportError:  # Windows khi chạy máy dev
        logger.warning("Hệ điều hành không có fcntl, bỏ qua khoá reindex")
        return handle
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle
