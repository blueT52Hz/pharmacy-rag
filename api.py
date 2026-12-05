"""HTTP API cho BE NestJS gọi: GET /info, POST /chat (SSE), POST /admin/reindex, GET /admin/reindex/status.

Chạy: python api.py   (host/port lấy từ RAG_API_HOST / RAG_API_PORT trong .env, mặc định 127.0.0.1:8790)
"""
import logging
import secrets
from contextlib import asynccontextmanager
from typing import Iterator, Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from rag.config import RAG_API_HOST, RAG_API_PORT, RAG_INTERNAL_KEY, TOP_K
from rag.corpus_object_store import VERSION_PATTERN, CorpusObjectStore
from rag.example_questions import EXAMPLE_QUESTIONS
from rag.qdrant_corpus_store import create_client
from rag.rag_pipeline import CorpusNotReady, RagPipeline
from rag.reindex_supervisor import ReindexSupervisor
from rag.sse_payloads import NOT_READY_MESSAGE, sse, to_source
from rag.text_embedder import TextEmbedder
from rag.usage_record import UsageRecord

logger = logging.getLogger("pharmacy-rag.api")

pipeline: RagPipeline | None = None
supervisor: ReindexSupervisor | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Tải model embedding một lần lúc khởi động, không để câu hỏi đầu tiên phải chờ.
    global pipeline, supervisor
    client = create_client()
    pipeline = RagPipeline(client, TextEmbedder())
    supervisor = ReindexSupervisor(CorpusObjectStore(), client)
    yield


app = FastAPI(title="Pharmacy RAG - hỏi đáp thuốc", lifespan=lifespan)


def require_internal_key(x_internal_key: str | None = Header(default=None)) -> None:
    if not RAG_INTERNAL_KEY:
        return
    if not x_internal_key or not secrets.compare_digest(x_internal_key, RAG_INTERNAL_KEY):
        raise HTTPException(status_code=401, detail="Sai X-Internal-Key")


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    # Chưa dùng history (mỗi câu độc lập); vẫn nhận để giữ chung hợp đồng.
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)
    topK: int | None = Field(default=None, ge=1, le=15)


class ReindexRequest(BaseModel):
    version: str = Field(pattern=VERSION_PATTERN)
    full: bool = False


@app.get("/info", dependencies=[Depends(require_internal_key)])
def info() -> dict:
    try:
        meta, stats = pipeline.meta(), pipeline.stats()
    except Exception:  # Qdrant đang tắt: vẫn trả thông tin dịch vụ
        logger.warning("Không đọc được corpus_meta", exc_info=True)
        meta, stats = None, {"drugs": 0, "chunks": 0}
    return {
        "pipeline": "baseline",
        "version": "1",
        "features": {"history": False, "feedback": False},
        "stats": stats,
        "corpusVersion": meta["currentVersion"] if meta else None,
        "suggestions": EXAMPLE_QUESTIONS,
    }


@app.post("/chat", dependencies=[Depends(require_internal_key)])
def chat(req: ChatRequest) -> StreamingResponse:
    question = req.question.strip()
    top_k = req.topK or TOP_K

    # Generator đồng bộ: Starlette chạy nó trong threadpool nên embed/LLM không chặn event loop.
    def events() -> Iterator[str]:
        usage: list[UsageRecord] = []  # token / chi phí từng lời gọi mô hình của lượt này

        def used() -> list[dict]:
            return [record.to_dict() for record in usage]

        try:
            yield sse("status", {"stage": "retrieve", "label": "Đang tìm dữ liệu thuốc liên quan..."})
            result = pipeline.retrieve(question, top_k, usage)
            yield sse("sources", {"sources": [to_source(c, result.corpus_version) for c in result.chunks]})
            yield sse("status", {"stage": "generate", "label": "Đang soạn câu trả lời..."})
            for text in pipeline.stream_answer(question, result, usage):
                yield sse("delta", {"text": text})
            yield sse("done", {"answerId": None, "usage": used(), "corpusVersion": result.corpus_version})
        except CorpusNotReady:
            yield sse("error", {"message": NOT_READY_MESSAGE, "usage": []})
        except Exception:  # lỗi mạng / API key / model slug sai - không lộ chi tiết ra FE
            logger.exception("Lỗi khi trả lời câu hỏi")
            yield sse("error", {"message": "Trợ lý gặp lỗi khi trả lời. Kiểm tra log server RAG.", "usage": used()})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@app.post("/admin/reindex", status_code=202, dependencies=[Depends(require_internal_key)])
def reindex(req: ReindexRequest) -> dict:
    return {"accepted": True, "state": supervisor.submit(req.version, req.full)}


@app.get("/admin/reindex/status", dependencies=[Depends(require_internal_key)])
def reindex_status() -> dict:
    return supervisor.status()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=RAG_API_HOST, port=RAG_API_PORT)
