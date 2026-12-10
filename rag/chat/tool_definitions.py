"""Danh sách công cụ AI được gọi: schema gửi cho model, nhãn trạng thái và công cụ ứng với lệnh `/`."""
from rag.settings.prompt_files import load_tool_descriptions
from rag.settings.settings_models import Settings

KNOWLEDGE_TOOL = "tim_kien_thuoc"
PRODUCT_TOOL = "tim_san_pham"
STOCK_TOOL = "xem_ton_kho"
INTERACTION_TOOL = "kiem_tra_tuong_tac"
CUSTOMER_TOOL = "xem_ho_so_khach"
SUGGEST_TOOL = "de_xuat_thuoc"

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
    CUSTOMER_TOOL: "Đang xem hồ sơ khách...",
    SUGGEST_TOOL: "Đang tìm thuốc đề xuất...",
}


def _tool(name: str, descriptions: dict, properties: dict, required: list[str]) -> dict:
    """Schema do code dựng; chuỗi mô tả (tool và từng tham số) lấy từ tool_descriptions.yaml."""
    entry = descriptions[name]
    params = entry.get("parameters") or {}
    props = {key: {**schema, **({"description": params[key]} if key in params else {})}
             for key, schema in properties.items()}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": entry["description"],
            "parameters": {"type": "object", "properties": props, "required": required},
        },
    }


_ID_LIST = {"type": "array", "items": {"type": "string"}}


def build_tools(settings: Settings, context: dict) -> list[dict]:
    """Danh sách tool gửi cho model, chỉ gồm các tool trong generation.enabled_tools (giữ thứ tự khai báo).

    Tool hồ sơ khách chỉ đưa cho model khi lượt này có khách được @ (backend đã kiểm quyền xem)."""
    d = load_tool_descriptions(settings)
    all_tools = [
        _tool(KNOWLEDGE_TOOL, d, {"cau_truy_van": {"type": "string"}, "product_ids": _ID_LIST}, ["cau_truy_van"]),
        _tool(PRODUCT_TOOL, d, {"tu_khoa": {"type": "string"}}, ["tu_khoa"]),
        _tool(STOCK_TOOL, d, {"product_id": {"type": "string"}}, ["product_id"]),
        _tool(INTERACTION_TOOL, d, {"product_ids": _ID_LIST}, ["product_ids"]),
        _tool(CUSTOMER_TOOL, d, {}, []),
        _tool(SUGGEST_TOOL, d, {"hoat_chat": _ID_LIST, "tranh_hoat_chat": _ID_LIST}, ["hoat_chat"]),
    ]
    enabled = set(settings.generation.enabled_tools)
    has_customer = bool(context.get("customer"))
    return [
        t for t in all_tools
        if t["function"]["name"] in enabled and (has_customer or t["function"]["name"] != CUSTOMER_TOOL)
    ]


def _ids(products: list[dict]) -> list[str]:
    return [product["productId"] for product in products]


def build_tool_choice(command: str | None, context: dict, enabled_tools: tuple[str, ...]) -> str | dict:
    """Lệnh `/` chỉ ép công cụ khi ngữ cảnh đã đủ productId, để model không phải bịa id.

    Tool bị ép mà không nằm trong enabled_tools thì rơi về "auto"."""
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
    if forced and forced in enabled_tools:
        return {"type": "function", "function": {"name": forced}}
    return "auto"
