"""Hàm chấm key_facts có cache đĩa theo từng câu (tách khỏi run_eval.py)."""
import hashlib
import json

from evaluation.key_facts_scorer import score_key_facts
from evaluation.result_cache import read_cache, write_cache
from rag.settings.settings_models import Settings


def _key_facts_scorer(settings: Settings, effective: str):
    """Hàm chấm key_facts có cache đĩa THEO TỪNG CÂU (khóa gồm câu hỏi, câu trả lời, ý bắt buộc, cấu hình).

    Cache từng câu để các lô khác nhau (golden_metrics, score_items, consistency) dùng chung điểm, không chấm lại;
    điểm None (judge lỗi) không được lưu để lần sau thử lại.
    """
    cache_dir = settings.evaluation.cache_dir

    def key_of(case: dict) -> list[str]:
        digest = hashlib.sha256(json.dumps(case, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        return [digest, effective, "key_facts"]

    def score(cases: list[dict]) -> list[float | None]:
        out: list[float | None] = [None] * len(cases)
        missing = []
        for idx, case in enumerate(cases):
            hit = read_cache(cache_dir, key_of(case))
            if hit is not None:
                out[idx] = hit["score"]
            else:
                missing.append(idx)
        if missing:
            for idx, value in zip(missing, score_key_facts([cases[i] for i in missing], settings)):
                out[idx] = value
                if value is not None:
                    write_cache(cache_dir, key_of(cases[idx]), {"score": value})
        return out
    return score
