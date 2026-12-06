"""Dựng messages cho LLM: prompt hệ thống, lịch sử hội thoại, ngữ cảnh của lượt này rồi câu hỏi."""
from rag.chat.chat_turn_context import ChatTurnContext
from rag.settings.prompt_files import load_system_prompt
from rag.settings.settings_models import Settings

_GROUP_TITLES = (
    ("mentions", "Thuốc được nhắc đến bằng @ trong câu hỏi này"),
    ("earlierMentions", "Thuốc đã nhắc đến ở các lượt trước"),
    ("cart", "Hàng trong giỏ đang mở"),
)


def trim_history(history: list[dict], max_chars: int) -> list[dict]:
    """Lấy các lượt mới nhất vừa trong trần ký tự, giữ thứ tự cũ -> mới."""
    kept: list[dict] = []
    total = 0
    for turn in reversed(history):
        total += len(turn["content"])
        if total > max_chars:
            break
        if turn["content"]:
            kept.append({"role": turn["role"], "content": turn["content"]})
    return kept[::-1]


def context_message(turn: ChatTurnContext) -> str:
    blocks = []
    if turn.command:
        blocks.append(f"Người dùng đã gọi lệnh /{turn.command}.")
    for group, title in _GROUP_TITLES:
        products = turn.context.get(group) or []
        if products:
            lines = "\n".join(f"- {p['name']} (productId: {p['productId']})" for p in products)
            blocks.append(f"{title}:\n{lines}")
    return "\n\n".join(blocks)


def build_messages(turn: ChatTurnContext, settings: Settings) -> list[dict]:
    system = {"role": "system", "content": load_system_prompt(settings)}
    messages = [system, *trim_history(turn.history, settings.generation.history_max_chars)]
    extra = context_message(turn)
    if extra:
        messages.append({"role": "system", "content": f"NGỮ CẢNH CỦA LƯỢT NÀY:\n{extra}"})
    messages.append({"role": "user", "content": turn.question})
    return messages
