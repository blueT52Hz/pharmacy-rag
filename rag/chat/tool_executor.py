"""Chạy một lời gọi công cụ của model: kiểm tham số, gọi nơi có dữ liệu, trả chữ cho model và sự kiện cho FE."""
import json
import logging
from dataclasses import dataclass

from rag.chat.backend_tool_client import BackendToolClient
from rag.chat.chat_turn_context import ChatTurnContext
from rag.chat.openrouter_llm_client import ToolCall
from rag.retrieval.rag_pipeline import CorpusNotReady, RagPipeline
from rag.corpus.section_labels import section_label
from rag.chat.tool_definitions import (
    CUSTOMER_TOOL,
    INTERACTION_TOOL,
    KNOWLEDGE_TOOL,
    PRODUCT_TOOL,
    STOCK_TOOL,
    SUGGEST_TOOL,
)

logger = logging.getLogger("pharmacy-rag.tools")

_BAD_ARGUMENTS = "Tham số công cụ không hợp lệ"
_NO_RESULT = "Không tìm thấy đoạn dữ liệu nào liên quan trong kho kiến thức."


@dataclass
class ToolOutcome:
    content: str  # nội dung message `tool` gửi lại model
    event: dict | None = None  # dữ liệu sự kiện `tool-result` (thiếu callId, name)
    sources_changed: bool = False
    no_context: bool = False  # tra kiến thức chạy được nhưng không có đoạn nào đạt


def _text(value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(_BAD_ARGUMENTS)
    return value.strip()


def _id_list(value) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(_BAD_ARGUMENTS)
    return list(dict.fromkeys(_text(item) for item in value))


def _failed(error: str) -> ToolOutcome:
    result = {"ok": False, "error": error}
    return ToolOutcome(json.dumps(result, ensure_ascii=False), result)


class ToolExecutor:
    def __init__(self, pipeline: RagPipeline):
        self.pipeline = pipeline

    def run(self, call: ToolCall, turn: ChatTurnContext) -> ToolOutcome:
        try:
            arguments = json.loads(call.arguments or "{}")
            if not isinstance(arguments, dict):
                raise ValueError(_BAD_ARGUMENTS)
            if call.name == KNOWLEDGE_TOOL:
                return self._knowledge(arguments, turn)
            if call.name == PRODUCT_TOOL:
                return self._products(arguments, turn)
            if call.name == STOCK_TOOL:
                return self._backend("xem-ton-kho", {"productId": _text(arguments.get("product_id"))}, turn)
            if call.name == INTERACTION_TOOL:
                product_ids = _id_list(arguments.get("product_ids"))
                if len(product_ids) < 2:
                    return _failed("Cần ít nhất 2 sản phẩm để kiểm tra tương tác")
                return self._backend("kiem-tra-tuong-tac", {"productIds": product_ids[:20]}, turn)
            if call.name == CUSTOMER_TOOL:
                return self._customer_profile(turn)
            if call.name == SUGGEST_TOOL:
                names = [name[:100] for name in _id_list(arguments.get("hoat_chat"))[:5]]
                if not names:
                    return _failed(_BAD_ARGUMENTS)
                avoid = [name[:100] for name in _id_list(arguments.get("tranh_hoat_chat") or [])[:10]]
                return self._backend("de-xuat-thuoc", {"hoatChat": names, "tranhHoatChat": avoid}, turn)
            return _failed("Công cụ không tồn tại")
        except ValueError:  # gồm cả JSON hỏng
            return _failed(_BAD_ARGUMENTS)
        except Exception:  # một công cụ hỏng không được làm hỏng cả câu trả lời
            logger.exception("Công cụ %s gặp lỗi", call.name)
            return _failed("Công cụ gặp lỗi, chưa lấy được dữ liệu")

    def _backend(self, path: str, body: dict, turn: ChatTurnContext) -> ToolOutcome:
        result = BackendToolClient(turn.ticket).call(path, body)
        return ToolOutcome(json.dumps(result, ensure_ascii=False), result)

    def _customer_profile(self, turn: ChatTurnContext) -> ToolOutcome:
        """Hồ sơ khách: không có tham số. Khách nằm trong vé (backend), RAG chỉ chuyển giỏ kèm nhãn "Mua cho"."""
        if not turn.context.get("customer"):
            return _failed("Chưa có khách hàng nào được @ trong câu hỏi")
        cart = []
        for line in turn.context.get("cart", [])[:50]:
            item = {"productId": line["productId"]}
            if line.get("forWhom"):
                item["forWhom"] = line["forWhom"]
            cart.append(item)
        return self._backend("xem-ho-so-khach", {"cart": cart}, turn)

    def _products(self, arguments: dict, turn: ChatTurnContext) -> ToolOutcome:
        outcome = self._backend("tim-san-pham", {"tuKhoa": _text(arguments.get("tu_khoa"))[:200]}, turn)
        if outcome.event and outcome.event["ok"]:
            turn.learn_products((outcome.event.get("data") or {}).get("items", []))
        return outcome

    def _knowledge(self, arguments: dict, turn: ChatTurnContext) -> ToolOutcome:
        query = _text(arguments.get("cau_truy_van"))[:2000]
        drug_ids = turn.drug_ids_of(_id_list(arguments.get("product_ids") or []))
        # Không phát `tool-result`: kết quả của công cụ này đến FE qua sự kiện `sources`.
        try:
            result = self.pipeline.knowledge_search(query, drug_ids, turn.top_k, turn.usage, turn.grade_log)
        except CorpusNotReady:
            return ToolOutcome(json.dumps({"ok": False, "error": "Kho kiến thức chưa sẵn sàng"}, ensure_ascii=False))
        except Exception:  # Qdrant hay model embedding lỗi: câu trả lời vẫn tiếp tục
            logger.exception("Tìm kiến thức thất bại")
            return ToolOutcome(json.dumps({"ok": False, "error": "Không tìm được kho kiến thức"}, ensure_ascii=False))
        turn.corpus_version = result.corpus_version
        if not result.chunks:
            # Tắt đánh giá ngữ cảnh thì không từ chối cố định, để LLM trả lời như trước.
            return ToolOutcome(_NO_RESULT, no_context=self.pipeline.settings.context_grade.enabled)
        passages = [
            f"[{number}] {chunk.title} · {section_label(chunk.section)}\n{chunk.text}"
            for number, chunk in turn.add_sources(result.chunks)
        ]
        return ToolOutcome("\n\n".join([*result.notes, *passages]), sources_changed=True)
