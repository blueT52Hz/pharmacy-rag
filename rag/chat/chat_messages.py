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
            lines = "\n".join(f"- {_product_line(p)}" for p in products)
            blocks.append(f"{title}:\n{lines}")
    customer = turn.context.get("customer")
    if customer:
        blocks.append(
            f"Khách hàng được @ trong câu hỏi: {customer['code']}. "
            "Dùng công cụ xem_ho_so_khach để xem bệnh sử và thuốc đã mua của khách này."
        )
    elif turn.context.get("customerDenied"):
        blocks.append(
            "Nhân viên đã @ một khách hàng nhưng không có quyền xem hồ sơ sức khỏe của khách này. "
            "Nói rõ điều đó, không đoán bệnh sử."
        )
    return "\n\n".join(blocks)


def _product_line(product: dict) -> str:
    """Một dòng hàng trong ngữ cảnh; dòng giỏ kèm nhãn "Mua cho" nếu có."""
    detail = f"productId: {product['productId']}"
    if product.get("forWhom"):
        detail += f", mua cho: {product['forWhom']}"
    return f"{product['name']} ({detail})"


def build_messages(turn: ChatTurnContext, settings: Settings) -> list[dict]:
    system = {"role": "system", "content": load_system_prompt(settings)}
    messages = [system, *trim_history(turn.history, settings.generation.history_max_chars)]
    extra = context_message(turn)
    if extra:
        messages.append({"role": "system", "content": f"NGỮ CẢNH CỦA LƯỢT NÀY:\n{extra}"})
    messages.append({"role": "user", "content": turn.question})
    return messages
