"""Cache kết quả chấm điểm trên đĩa, khóa = sha256 của (câu hỏi, cấu hình hiệu lực, metric)."""
import hashlib
import json
from pathlib import Path
from typing import Callable


def _path(cache_dir: str, key_parts: list[str]) -> Path:
    return Path(cache_dir) / f"{hashlib.sha256(chr(0x1f).join(key_parts).encode('utf-8')).hexdigest()}.json"


def read_cache(cache_dir: str, key_parts: list[str]) -> dict | None:
    """Đọc cache; file không có hoặc hỏng (ghi dở) coi như miss."""
    try:
        return json.loads(_path(cache_dir, key_parts).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_cache(cache_dir: str, key_parts: list[str], result: dict) -> None:
    """Ghi qua file tạm rồi đổi tên: bị ngắt giữa chừng không để lại file hỏng."""
    path = _path(cache_dir, key_parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def cached(cache_dir: str, key_parts: list[str], compute: Callable[[], dict],
           keep: Callable[[dict], bool] = lambda result: True) -> dict:
    """`keep` quyết định có ghi kết quả vào cache không (vd không lưu điểm judge lỗi để lần sau thử lại)."""
    hit = read_cache(cache_dir, key_parts)
    if hit is not None:
        return hit
    result = compute()
    if keep(result):
        write_cache(cache_dir, key_parts, result)
    return result
