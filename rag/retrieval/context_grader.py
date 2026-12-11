"""Đánh giá ngữ cảnh: Jev (OpenRouter Decisions API) chấm từng đoạn, loại đoạn kém, tùy chọn xếp theo điểm."""
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from rag.chat.usage_record import UsageRecord
from rag.config import OPENROUTER_API_KEY
from rag.corpus.section_labels import section_label
from rag.retrieval.context_grade_record import GradedPassage, GradeRecord
from rag.retrieval.hybrid_retriever import RetrievedChunk
from rag.settings.prompt_files import load_yaml
from rag.settings.settings_models import ContextGradeSettings, RerankerSettings, Settings

logger = logging.getLogger("pharmacy-rag.context-grader")

# (điểm 0-4, confidence); None = không chấm được, đoạn được giữ.
Grade = tuple[float, float] | None


def _error_label(error: Exception) -> str:
    """Mã HTTP hoặc tên lỗi, không kèm nội dung câu hỏi hay đoạn."""
    if isinstance(error, httpx.HTTPStatusError):
        return f"HTTP {error.response.status_code}"
    return type(error).__name__


def _grade_one(
    client: httpx.Client,
    query: str,
    chunk: RetrievedChunk,
    question: dict,
    config: ContextGradeSettings,
    errors: list[str],
) -> tuple[Grade, dict]:
    """Một request cho một đoạn; lỗi hay bị từ chối chấm thì trả None thay vì ném ra."""
    usage: dict = {}
    try:
        response = client.post(
            config.url,
            json={
                "model": config.model,
                "state": {
                    "user_question": query,
                    "candidate_passage": chunk.text,
                    "candidate_source": f"{chunk.title} · {section_label(chunk.section)}",
                },
                "questions": {"relevance": {"type": "score", **question}},
            },
        )
        response.raise_for_status()
        body = response.json()
        usage = body.get("usage") or {}
        answer = body["answers"]["relevance"]
        if answer.get("type") != "score":
            errors.append(f"answer={answer.get('type')}")
            return None, usage
        # `confidence` chỉ dùng để phá hòa khi xếp hạng; thiếu thì không được làm tắt bước lọc.
        return (float(answer["score"]), float(answer.get("confidence") or 0.0)), usage
    except Exception as e:
        errors.append(_error_label(e))
        return None, usage


def _grade_all(
    query: str, chunks: list[RetrievedChunk], settings: Settings
) -> tuple[list[Grade], list[dict]]:
    config = settings.context_grade
    try:
        question = load_yaml(settings, config.question_file)["relevance"]
        headers = {"Authorization": f"Bearer {OPENROUTER_API_KEY}"}
        errors: list[str] = []
        with httpx.Client(headers=headers, timeout=config.timeout_s) as client:
            with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
                results = list(
                    pool.map(lambda chunk: _grade_one(client, query, chunk, question, config, errors), chunks)
                )
        if errors:  # 403 hết hạn mức, 401 thiếu key... phải thấy được ở production
            logger.warning("Chấm lỗi %d/%d đoạn, lỗi đầu: %s", len(errors), len(chunks), errors[0])
    except Exception:
        logger.warning("Không chấm được ngữ cảnh, giữ kết quả truy xuất", exc_info=True)
        return [None] * len(chunks), []
    return [grade for grade, _ in results], [usage for _, usage in results if usage]


def _record_usage(usage: list[UsageRecord], model: str, records: list[dict]) -> None:
    """Gộp usage của mọi request trong một lần tìm thành một dòng."""
    if not records:
        return
    try:
        costs = [record["cost"] for record in records if record.get("cost") is not None]
        usage.append(
            UsageRecord(
                "llm",
                model,
                sum(record["input_tokens"] for record in records),
                sum(record["output_tokens"] for record in records),
                sum(costs) if costs else None,
            )
        )
    except Exception:  # số liệu hỏng không được làm hỏng kết quả
        logger.warning("Không đọc được usage của bước đánh giá ngữ cảnh", exc_info=True)


def _select(
    chunks: list[RetrievedChunk], grades: list[Grade], min_score: float | None, reranker: RerankerSettings
) -> list[RetrievedChunk]:
    """Loại đoạn dưới ngưỡng (`min_score` None = không loại). Bật rerank: xếp theo điểm, confidence, thứ tự truy xuất; đoạn chưa chấm đứng sau."""
    kept = [
        (position, chunk, grade)
        for position, (chunk, grade) in enumerate(zip(chunks, grades))
        if grade is None or min_score is None or grade[0] >= min_score
    ]
    if reranker.enabled:
        kept.sort(key=lambda item: (1, 0, 0, item[0]) if item[2] is None else (0, -item[2][0], -item[2][1], item[0]))
        kept = kept[: reranker.top_n]
    return [chunk for _, chunk, _ in kept]


def _passages(
    chunks: list[RetrievedChunk], grades: list[Grade], selected: list[RetrievedChunk]
) -> list[GradedPassage]:
    kept = {id(chunk) for chunk in selected}
    return [
        GradedPassage(
            source=chunk.title,
            section=section_label(chunk.section),
            score=None if grade is None else grade[0],
            confidence=None if grade is None else grade[1],
            kept=id(chunk) in kept,
        )
        for chunk, grade in zip(chunks, grades)
    ]


def grade_chunks(
    query: str,
    chunks: list[RetrievedChunk],
    settings: Settings,
    usage: list[UsageRecord],
    grade_log: list[GradeRecord] | None = None,
) -> list[RetrievedChunk]:
    """Lọc theo ngưỡng và/hoặc xếp lại theo điểm Jev (giữ nguyên đối tượng, `score` vẫn là điểm RRF).

    Tắt cả đánh giá ngữ cảnh lẫn rerank thì trả nguyên danh sách, không gọi Jev.
    """
    config = settings.context_grade
    reranker = settings.retrieval.reranker
    if not (config.enabled or reranker.enabled):
        return list(chunks)
    started = time.perf_counter()
    start_ns = time.time_ns()
    # Không có đoạn nào thì không gọi Jev, nhưng vẫn ghi bản ghi rỗng để trace cho thấy lý do.
    grades, records = _grade_all(query, chunks, settings) if chunks else ([], [])
    usage_before = len(usage)
    _record_usage(usage, config.model, records)
    min_score = config.min_score if config.enabled else None
    selected = _select(chunks, grades, min_score, reranker)
    if grade_log is not None:
        try:
            grade_log.append(
                GradeRecord(
                    model=config.model,
                    min_score=min_score,
                    rerank=reranker.enabled,
                    errors=grades.count(None),
                    passages=_passages(chunks, grades, selected),
                    usage=usage[usage_before] if len(usage) > usage_before else None,
                    start_ns=start_ns,
                    end_ns=time.time_ns(),
                )
            )
        except Exception:  # bản ghi cho trace hỏng không được làm hỏng kết quả
            logger.warning("Không ghi được kết quả chấm ngữ cảnh", exc_info=True)
    logger.info(
        "graded=%d kept=%d errors=%d scores=%s ms=%.0f",
        len(chunks),
        len(selected),
        grades.count(None),
        [None if grade is None else round(grade[0], 2) for grade in grades],
        (time.perf_counter() - started) * 1000,
    )
    return selected
