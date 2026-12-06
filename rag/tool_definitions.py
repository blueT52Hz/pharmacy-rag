"""Danh sách công cụ AI được gọi: schema gửi cho model, nhãn trạng thái và công cụ ứng với lệnh `/`."""

KNOWLEDGE_TOOL = "tim_kien_thuoc"
PRODUCT_TOOL = "tim_san_pham"
STOCK_TOOL = "xem_ton_kho"
INTERACTION_TOOL = "kiem_tra_tuong_tac"

COMMAND_TOOL = {
    "tim-thuoc": KNOWLEDGE_TOOL,
    "tim-san-pham": PRODUCT_TOOL,
    "tuong-tac": INTERACTION_TOOL,
    "ton-kho": STOCK_TOOL,
}

TOOL_LABELS = {
    KNOWLEDGE_TOOL: "Đang tìm dữ liệu thuốc...",
    PRODUCT_TOOL: "Đang tìm sản phẩm...",
    STOCK_TOOL: "Đang xem tồn kho...",
    INTERACTION_TOOL: "Đang kiểm tra tương tác...",
}

_PRODUCT_ID = "productId lấy từ ngữ cảnh hoặc từ kết quả tim_san_pham; không được tự bịa."


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


TOOLS = [
    _tool(
        KNOWLEDGE_TOOL,
        "Tìm kiến thức về thuốc (thông tin thuốc Dược Quốc gia, tương tác DDInter) trong kho kiến thức. "
        "Bắt buộc gọi trước khi trả lời câu hỏi kiến thức về thuốc.",
        {
            "cau_truy_van": {"type": "string", "description": "Câu cần tìm, viết đầy đủ tên thuốc / hoạt chất."},
            "product_ids": {"type": "array", "items": {"type": "string"}, "description": _PRODUCT_ID},
        },
        ["cau_truy_van"],
    ),
    _tool(
        PRODUCT_TOOL,
        "Tìm hàng hoá của nhà thuốc theo tên, mã, mã vạch hoặc số đăng ký để lấy productId.",
        {"tu_khoa": {"type": "string"}},
        ["tu_khoa"],
    ),
    _tool(
        STOCK_TOOL,
        "Xem tồn kho theo lô (số lượng, hạn dùng, trạng thái) của một hàng hoá.",
        {"product_id": {"type": "string", "description": _PRODUCT_ID}},
        ["product_id"],
    ),
    _tool(
        INTERACTION_TOOL,
        "Kiểm tra tương tác và trùng hoạt chất giữa từ 2 hàng hoá trở lên.",
        {"product_ids": {"type": "array", "items": {"type": "string"}, "description": _PRODUCT_ID}},
        ["product_ids"],
    ),
]


def _ids(products: list[dict]) -> list[str]:
    return [product["productId"] for product in products]


def build_tool_choice(command: str | None, context: dict) -> str | dict:
    """Lệnh `/` chỉ ép công cụ khi ngữ cảnh đã đủ productId, để model không phải bịa id."""
    mentions = _ids(context.get("mentions", []))
    forced = None
    # Hai lệnh tìm không cần productId (tham số là chữ người dùng gõ) nên ép được ngay.
    if command == "tim-thuoc":
        forced = KNOWLEDGE_TOOL
    elif command == "tim-san-pham":
        forced = PRODUCT_TOOL
    elif command == "ton-kho" and mentions:
        forced = STOCK_TOOL
    elif command == "tuong-tac":
        cart = _ids(context.get("cart", []))
        targets = mentions if len(mentions) >= 2 else [*mentions, *cart]
        if len(set(targets)) >= 2:
            forced = INTERACTION_TOOL
    return {"type": "function", "function": {"name": forced}} if forced else "auto"
