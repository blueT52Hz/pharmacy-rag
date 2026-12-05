"""Định dạng sự kiện SSE gửi về backend."""
import json

from rag.hybrid_retriever import RetrievedChunk
from rag.section_labels import LEVEL_LABELS, section_label

NOT_READY_MESSAGE = "Kiến thức chatbot đang được xây dựng, vui lòng thử lại sau"


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _display_metadata(chunk: RetrievedChunk) -> dict:
    """FE chỉ nhận giá trị scalar."""
    payload = chunk.payload
    if chunk.doc_type.startswith("ddinter_"):
        level = payload.get("level")
        return {"Nguồn": "DDInter", "Mức độ": LEVEL_LABELS.get(level, level)}
    return {
        "Số đăng ký": payload.get("registration_number"),
        "Nhà sản xuất": payload.get("manufacturer_name"),
        "Kê đơn": "Có" if payload.get("is_prescription") else "Không",
    }


def to_source(chunk: RetrievedChunk, corpus_version: str) -> dict:
    return {
        "id": chunk.chunk_id,
        "title": chunk.title,
        "section": section_label(chunk.section),
        # Nguyên văn đoạn LLM đã đọc, để backend lưu làm trace.
        "snippet": chunk.text,
        "score": round(chunk.score, 4),
        "metadata": _display_metadata(chunk),
        "contentHash": chunk.payload.get("content_hash"),
        "corpusVersion": chunk.payload.get("corpus_version") or corpus_version,
        "docType": chunk.doc_type,
    }
