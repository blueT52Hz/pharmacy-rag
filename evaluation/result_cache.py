"""Cache kết quả chấm điểm trên đĩa, khóa = sha256 của (câu hỏi, cấu hình hiệu lực, metric)."""
import hashlib
import json
from pathlib import Path
from typing import Callable


def cached(cache_dir: str, key_parts: list[str], compute: Callable[[], dict],
           keep: Callable[[dict], bool] = lambda result: True) -> dict:
    """`keep` quyết định có ghi kết quả vào cache không (vd không lưu điểm judge lỗi để lần sau thử lại)."""
    key = hashlib.sha256("\x1f".join(key_parts).encode("utf-8")).hexdigest()
    path = Path(cache_dir) / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    result = compute()
    if keep(result):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result
