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

from rag.chat.chat_tracer import start_turn_trace
from rag.chat.chat_turn_context import ChatTurnContext
from rag.config import RAG_API_HOST, RAG_API_PORT, RAG_INTERNAL_KEY
from rag.corpus.corpus_object_store import VERSION_PATTERN, CorpusObjectStore
from rag.chat.example_questions import EXAMPLE_QUESTIONS
from rag.corpus.qdrant_corpus_store import create_client
from rag.retrieval.rag_pipeline import RagPipeline
from rag.reindex.reindex_supervisor import ReindexSupervisor
from rag.settings.settings_loader import get_settings
from rag.chat.sse_payloads import sse
from rag.settings.settings_models import Settings
from rag.retrieval.text_embedder import TextEmbedder
from rag.chat.tool_executor import ToolExecutor
from rag.chat.tool_loop import run_tool_loop

logger = logging.getLogger("pharmacy-rag.api")

pipeline: RagPipeline | None = None
supervisor: ReindexSupervisor | None = None
settings: Settings | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Tải model embedding một lần lúc khởi động, không để câu hỏi đầu tiên phải chờ.
    global pipeline, supervisor, settings
    settings = get_settings()
    client = create_client()
    pipeline = RagPipeline(client, TextEmbedder(), settings)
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


class ContextProduct(BaseModel):
    productId: str = Field(max_length=64)
    name: str = Field(max_length=500)
    drugId: str | None = Field(default=None, max_length=64)


class ContextCartLine(ContextProduct):
    """Dòng giỏ POS kèm nhãn "Mua cho" (Bản thân, Mẹ...); None = chưa gán."""
    forWhom: str | None = Field(default=None, max_length=50)


class CustomerRef(BaseModel):
    """Khách được @ ở lượt này: chỉ có mã khách. Tên, SĐT, id khách không sang RAG."""
    code: str = Field(max_length=20)


class ChatContext(BaseModel):
    mentions: list[ContextProduct] = Field(default_factory=list, max_length=50)
    earlierMentions: list[ContextProduct] = Field(default_factory=list, max_length=50)
    cart: list[ContextCartLine] = Field(default_factory=list, max_length=50)
    customer: CustomerRef | None = None
    # Backend có nhận khách nhưng người hỏi không được xem hồ sơ sức khỏe khách đó.
    customerDenied: bool = False


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)
    topK: int | None = Field(default=None, ge=1, le=15)
    context: ChatContext = Field(default_factory=ChatContext)
    command: Literal["tim-thuoc", "tim-san-pham", "tuong-tac", "ton-kho"] | None = None
    # Backend cấp cho đúng lượt này; gửi lại khi gọi công cụ.
    toolTicket: str | None = Field(default=None, max_length=4000)
    # Backend chỉ bật cho super admin: phát thêm sự kiện `tool-debug`.
    debug: bool = False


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
        "features": {"history": True, "feedback": False},
        "stats": stats,
        "corpusVersion": meta["currentVersion"] if meta else None,
        "suggestions": EXAMPLE_QUESTIONS,
    }


@app.post("/chat", dependencies=[Depends(require_internal_key)])
def chat(req: ChatRequest) -> StreamingResponse:
    turn = ChatTurnContext(
        question=req.question.strip(),
        history=[item.model_dump() for item in req.history],
        context=req.context.model_dump(),
        command=req.command,
        ticket=req.toolTicket,
        top_k=req.topK or settings.retrieval.top_k,
        debug=req.debug,
    )
    # Có khách đang xem hồ sơ thì câu trả lời có thể nhắc bệnh sử: ẩn trên trace.
    turn.trace = start_turn_trace(turn.question, hide_answer=bool(turn.context.get("customer")))

    # Generator đồng bộ: Starlette chạy nó trong threadpool nên embed/LLM không chặn event loop.
    def events() -> Iterator[str]:
        def used() -> list[dict]:  # token / chi phí từng lời gọi mô hình của lượt này
            return [record.to_dict() for record in turn.usage]

        answer: list[str] = []
        failed = False
        try:
            yield sse("status", {"stage": "generate", "label": "Đang suy nghĩ..."})
            for event, data in run_tool_loop(turn, ToolExecutor(pipeline), settings):
                if event == "delta":
                    answer.append(data["text"])
                yield sse(event, data)
            yield sse("done", {"answerId": None, "usage": used(), "corpusVersion": turn.corpus_version})
        except Exception:  # lỗi mạng / API key / model slug sai - không lộ chi tiết ra FE
            failed = True
            logger.exception("Lỗi khi trả lời câu hỏi")
            yield sse("error", {"message": "Trợ lý gặp lỗi khi trả lời. Kiểm tra log server RAG.", "usage": used()})
        finally:  # gồm cả khi người hỏi ngắt giữa chừng
            if turn.trace:
                turn.trace.end("".join(answer), used(), turn.corpus_version, failed)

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
