"""Định dạng sự kiện SSE gửi về backend."""
import json

from rag.chat.openrouter_llm_client import ToolCall
from rag.retrieval.hybrid_retriever import RetrievedChunk
from rag.corpus.section_labels import LEVEL_LABELS, section_label

# Trần mỗi chuỗi trong sự kiện `tool-debug`, để một lượt hỏi không phình dòng lịch sử.
DEBUG_MAX_CHARS = 50_000


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def to_tool_debug(call: ToolCall, result: str, refused: bool) -> dict:
    """Tham số model truyền và đúng chữ model nhận lại."""
    return {
        "callId": call.id,
        "name": call.name,
        "arguments": call.arguments[:DEBUG_MAX_CHARS],
        "result": result[:DEBUG_MAX_CHARS],
        "refused": refused,
        "truncated": len(call.arguments) > DEBUG_MAX_CHARS or len(result) > DEBUG_MAX_CHARS,
    }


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
