"""Lệnh `freeze`: kiểm hai file nháp đã duyệt rồi ghi bản đóng băng + manifest ghim fixture-v1.

Ra: evaluation/datasets/golden-v1.json, holdout-v1.json (schema `Golden` của DeepEval) và golden-v1.manifest.json.
Có lỗi thì in hết rồi dừng, không ghi file nào. Câu `spare: true` không vào bản đóng băng.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import yaml

from evaluation.golden.assemble_golden_draft import ID_PREFIX, draft_path, quota_index
from evaluation.golden.golden_group_plan import DATASETS_DIR, GOLDEN_VERSION, SPLITS, GroupPlan
from evaluation.golden_dataset import GROUP_KEYS, manifest_path_for
from evaluation.metrics import REFUSAL_PHRASE

# Tuple, không phải set: giá trị người duyệt gõ sai kiểu (danh sách, dict) không hashable sẽ làm `in set` văng TypeError.
_SEVERITIES = ("critical", "major", "minor")
_COMMANDS = (None, "tim-thuoc", "tim-san-pham", "tuong-tac", "ton-kho")
_META_KEYS = ("id", "type", "answerable", "key_facts", "severity_if_wrong", "relevant", "strict_args",
              "mentions", "cart", "command", "history", "source", "ctx_id")


def _is_filled_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_str_list(value) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def _item_problems(item: dict) -> list[str]:
    """Lỗi kiểu trường và ràng buộc của một câu (nêu id + trường)."""
    qid, problems = item.get("id", "?"), []

    def bad(field: str, why: str) -> None:
        problems.append(f"{qid}.{field}: {why}")

    if not isinstance(item.get("id"), str) or not item["id"]:
        bad("id", "thiếu id")
    # drug_id có thể rỗng (tài liệu DDInter bệnh/thức ăn), doc_id và section thì luôn có. Kiểm kiểu trước khi duyệt phần tử.
    relevant = item.get("relevant", [])
    if not isinstance(relevant, list):
        bad("relevant", "phải là danh sách")
    elif not all(isinstance(r, dict) and _is_filled_str(r.get("doc_id")) and _is_filled_str(r.get("section"))
                 and (r.get("drug_id") is None or _is_filled_str(r.get("drug_id"))) for r in relevant):
        bad("relevant", "mỗi phần tử phải là {drug_id (chuỗi hoặc rỗng), doc_id (chuỗi), section (chuỗi)}")
    if item.get("type") not in GROUP_KEYS:
        bad("type", f"phải thuộc {GROUP_KEYS}")
    if not isinstance(item.get("input"), str) or not item["input"].strip():
        bad("input", "phải là chuỗi khác rỗng")
    if not isinstance(item.get("expected_output"), str) or not item["expected_output"].strip():
        bad("expected_output", "phải là chuỗi khác rỗng")
    if not isinstance(item.get("answerable"), bool):
        bad("answerable", "phải là true/false")
    for field in ("context", "key_facts", "strict_args"):
        if not _is_str_list(item.get(field, [])):
            bad(field, "phải là danh sách chuỗi")
    for field in ("mentions", "cart", "history"):
        if not isinstance(item.get(field, []), list):
            bad(field, "phải là danh sách")
    if item.get("severity_if_wrong") not in _SEVERITIES:
        bad("severity_if_wrong", f"phải thuộc {sorted(_SEVERITIES)}")
    if item.get("command") not in _COMMANDS:
        bad("command", f"phải thuộc {sorted(c for c in _COMMANDS if c)} hoặc null")
    tools = item.get("expected_tools") or []
    if not isinstance(tools, list) or not all(
            isinstance(t, dict) and t.get("name") and isinstance(t.get("input_parameters") or {}, dict) for t in tools):
        bad("expected_tools", "phải là danh sách {name, input_parameters}")
    if item.get("type") == "tool_backend" and not tools:
        bad("expected_tools", "câu tool_backend phải có tool mong đợi")
    if item.get("answerable") is False and item.get("context"):
        bad("context", "câu answerable: false không được có context")
    # refusal_rate chỉ nhận ra câu từ chối khi có đúng cụm chuẩn (metrics.REFUSAL_PHRASE).
    if item.get("answerable") is False and REFUSAL_PHRASE not in str(item.get("expected_output") or ""):
        bad("expected_output", f"câu answerable: false phải chứa cụm '{REFUSAL_PHRASE}'")
    if item.get("answerable") is True and item.get("type") != "tool_backend" and not item.get("context"):
        bad("context", "câu kiến thức answerable: true cần context")
    return problems


def _to_golden(item: dict, final_id: str) -> dict:
    """Mục JSON đóng băng. `id` chính thức đánh lại liên tục sau khi loại câu dự phòng; id nháp giữ ở `draft_id`."""
    meta = {key: item.get(key, None if key in ("command", "ctx_id") else []) for key in _META_KEYS}
    meta.update(id=final_id, draft_id=item["id"])
    return {
        "input": item["input"].strip(),
        "expected_output": item["expected_output"].strip(),
        "context": item.get("context") or [],
        "expected_tools": [{"name": t["name"], "input_parameters": t.get("input_parameters") or {}}
                           for t in item.get("expected_tools") or []],
        "additional_metadata": meta,
    }


def _drug_ids(items: list[dict]) -> set[str]:
    """Thuốc (hoặc tài liệu DDInter không gắn thuốc) mà các câu dựa vào, để kiểm golden/holdout không trùng."""
    keys = set()
    for item in items:
        relevant = item.get("relevant")  # có thể sai kiểu: lỗi đã được _item_problems báo, ở đây chỉ cần không văng
        for r in relevant if isinstance(relevant, list) else []:
            if not isinstance(r, dict):
                continue
            # drug_id hợp lệ luôn vào phép so, độc lập với doc_id; không có drug_id (DDInter) thì dùng doc_id.
            if _is_filled_str(r.get("drug_id")):
                keys.add(r["drug_id"])
            elif _is_filled_str(r.get("doc_id")):
                keys.add(r["doc_id"])
    return keys


def run_freeze(plan: GroupPlan) -> None:
    from evaluation.stack.fixture_manifest import FIXTURE_DIR, FIXTURE_NAME, fixture_fingerprint

    kept: dict[str, list[dict]] = {}
    problems: list[str] = []
    for split in SPLITS:
        path = draft_path(split)
        if not path.exists():
            raise SystemExit(f"Chưa có {path}. Chạy `assemble` trước.")
        items = yaml.safe_load(path.read_text(encoding="utf-8")) or []
        if not isinstance(items, list):
            raise SystemExit(f"{path.name}: gốc file phải là danh sách câu")
        problems += [f"{split} mục #{n}: không phải một mục (dict)" for n, i in enumerate(items, 1)
                     if not isinstance(i, dict)]
        # `spare: "false"` (chuỗi) là truthy nên sẽ lặng lẽ bị loại: bắt lỗi kiểu ở đây.
        problems += [f"{i.get('id', '?')}.spare: phải là true/false" for i in items
                     if isinstance(i, dict) and "spare" in i and not isinstance(i["spare"], bool)]
        kept[split] = [i for i in items if isinstance(i, dict) and i.get("spare") is not True]
        for spec in plan.groups:
            mine = [i for i in kept[split] if i.get("type") == spec.key]
            if len(mine) != spec.count(split):
                problems.append(f"{split} nhóm {spec.key}: {len(mine)} câu, cần {spec.count(split)}")
            if spec.quotas:  # giữ đúng tỉ lệ nguồn: thay câu dự phòng phải cùng quota (cùng loại tài liệu và mục)
                for qi, quota in enumerate(spec.quotas):
                    have = sum(1 for i in mine if quota_index(i) == qi)
                    need = quota.golden if split == "golden" else quota.holdout
                    if have != need:
                        problems.append(f"{split} nhóm {spec.key} quota {qi} [{'+'.join(quota.doc_types)}]: "
                                        f"{have} câu, cần {need}")
                problems += [f"{i.get('id', '?')}: câu nhóm {spec.key} thiếu ctx_id hợp lệ nên không xác định được quota"
                             for i in mine if quota_index(i) is None]
    all_items = kept["golden"] + kept["holdout"]
    for item in all_items:
        problems += _item_problems(item)
    ids = [i["id"] for i in all_items if isinstance(i.get("id"), str)]  # id sai kiểu đã được _item_problems báo
    problems += [f"id trùng: {x}" for x in sorted({x for x in ids if ids.count(x) > 1})]
    shared = _drug_ids(kept["golden"]) & _drug_ids(kept["holdout"])
    if shared:
        problems.append(f"golden và holdout dùng chung thuốc: {sorted(shared)}")
    if problems:
        raise SystemExit("Chưa đóng băng được:\n  " + "\n  ".join(problems))

    # Tính hết trước khi ghi: lỗi đọc fixture không để lại file golden mới đi kèm manifest cũ.
    export = json.loads((FIXTURE_DIR / "corpus" / "export.json").read_text(encoding="utf-8"))
    fingerprint = fixture_fingerprint()
    version = GOLDEN_VERSION.split("-")[1]
    payloads = {}
    for split in SPLITS:
        goldens = [_to_golden(i, f"{ID_PREFIX[split]}{n:03d}") for n, i in enumerate(kept[split], start=1)]
        payloads[f"{split}-{version}.json"] = (json.dumps(goldens, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    files = {name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()}
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    for name, data in payloads.items():
        (DATASETS_DIR / name).write_bytes(data)
    manifest = {
        "goldenVersion": GOLDEN_VERSION,
        "fixtureVersion": FIXTURE_NAME,
        "fixtureFingerprint": fingerprint,
        "corpusSha256": export.get("sha256"),
        "countsByType": {s: {k: sum(1 for i in kept[s] if i["type"] == k) for k in GROUP_KEYS} for s in SPLITS},
        "files": files,
        "frozenAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    manifest_path = manifest_path_for(DATASETS_DIR / f"golden-{version}.json")
    manifest_path.write_bytes((json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"Đã đóng băng {len(kept['golden'])} + {len(kept['holdout'])} câu, manifest: {manifest_path}")
