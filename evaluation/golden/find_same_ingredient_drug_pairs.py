"""Nhóm thuốc cùng hoạt chất trong DB fixture (cột `drugs.ingredients`), dùng cho câu so sánh 2 thuốc.

Đọc Postgres eval qua `docker compose exec psql` (stack eval phải đang chạy, sau `eval_stack_cli reset`).
"""
from __future__ import annotations

import re

from evaluation.stack.stack_env import APP_DB, psql

# Nhóm glipizid (EVP-013..015) có sẵn sản phẩm trong fixture: dành cho golden, không cho holdout.
GOLDEN_ONLY_INGREDIENT = "glipizid"


def normalize_ingredients(text: str) -> str:
    """Chữ thường, gộp khoảng trắng, bỏ dấu câu cuối: "Glipizid  5mg." -> "glipizid 5mg"."""
    return re.sub(r"\s+", " ", text.lower()).strip().rstrip(".;,")


def find_same_ingredient_pairs() -> dict[str, list[str]]:
    """{hoạt chất đã chuẩn hóa: [drug_id, ...]} chỉ gồm nhóm có từ 2 thuốc, drug_id đã sort."""
    out = psql(
        "SELECT id, replace(replace(ingredients, E'\\n', ' '), '|', ' ') FROM drugs "
        "WHERE \"isDeleted\" = false AND coalesce(btrim(ingredients), '') <> '' ORDER BY id",
        db=APP_DB,
    )
    groups: dict[str, list[str]] = {}
    for line in out.splitlines():
        drug_id, _, ingredients = line.partition("|")
        if drug_id and ingredients:
            groups.setdefault(normalize_ingredients(ingredients), []).append(drug_id)
    return {key: sorted(ids) for key, ids in groups.items() if len(ids) >= 2}
