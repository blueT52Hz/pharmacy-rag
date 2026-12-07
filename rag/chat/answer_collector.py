"""Chạy một câu hỏi qua vòng tool (chỉ tool tìm kiến thức) và gom câu trả lời + ngữ cảnh, không qua HTTP."""
import dataclasses
from dataclasses import dataclass, field

from rag.chat.chat_turn_context import ChatTurnContext
from rag.retrieval.rag_pipeline import RagPipeline
from rag.settings.settings_models import Settings
from rag.chat.tool_definitions import KNOWLEDGE_TOOL
from rag.chat.tool_executor import ToolExecutor
from rag.chat.tool_loop import run_tool_loop


@dataclass
class CollectedAnswer:
    answer: str
    contexts: list[str]
    tool_calls: list[str]
    usage: list[dict]
    corpus_version: str | None
    doc_ids: list[str] = field(default_factory=list)  # doc_id của các đoạn đã truy xuất (chấm retrieval theo nhãn)


def knowledge_only(settings: Settings) -> Settings:
    """Bản sao settings chỉ bật tool tìm kiến thức (eval không có backend để gọi các tool khác)."""
    generation = dataclasses.replace(settings.generation, enabled_tools=(KNOWLEDGE_TOOL,))
    return dataclasses.replace(settings, generation=generation)


def collect_answer(
    pipeline: RagPipeline,
    settings: Settings,
    question: str,
    history: list[dict] | None = None,
    mentions: list[dict] | None = None,
) -> CollectedAnswer:
    effective = knowledge_only(settings)
    turn = ChatTurnContext(
        question=question.strip(),
        history=history or [],
        context={"mentions": mentions or [], "earlierMentions": [], "cart": []},
        command=None,
        ticket=None,
        top_k=effective.retrieval.top_k,
    )
    answer = ""
    tool_calls: list[str] = []
    for event, data in run_tool_loop(turn, ToolExecutor(pipeline), effective):
        if event == "delta":
            answer += data["text"]
        elif event == "tool-start":
            tool_calls.append(data["name"])
    return CollectedAnswer(
        answer=answer,
        contexts=[chunk.text for chunk in turn.sources],  # gồm cả đoạn tổng quan
        tool_calls=tool_calls,
        usage=[record.to_dict() for record in turn.usage],
        corpus_version=turn.corpus_version,
        doc_ids=list(dict.fromkeys(chunk.doc_id for chunk in turn.sources)),
    )
