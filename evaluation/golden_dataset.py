"""Đọc golden dataset đã đóng băng (JSON theo schema `Golden` của DeepEval) và kiểm manifest.

Mỗi mục: `input`, `expected_output`, `context`, `expected_tools` [{name, input_parameters}],
`additional_metadata` (id, type, answerable, key_facts, severity_if_wrong, relevant, strict_args,
mentions, cart, command, history, source). Thiết kế: docs/superpowers/specs/2026-12-07-pha-81-golden-dataset-design.md.

Manifest (`golden-v1.manifest.json`, chung cho golden và holdout) ghim sha256 từng file và dấu vân tay
`fixture-v1`: fixture đổi mà không nâng golden thì từ chối, vì đáp án (tồn kho, tương tác) không còn đúng.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

# 8 nhóm câu hỏi, đúng thứ tự trong group_plan.yaml.
GROUP_KEYS = (
    "tra_cuu_muc", "lieu_dung", "chong_chi_dinh", "hoat_chat_trieu_chung",
    "so_sanh", "khong_dau", "ngoai_du_lieu", "tool_backend",
)
_ITEM_KEYS = {"input", "expected_output", "context", "expected_tools", "additional_metadata"}


def manifest_path_for(path: Path) -> Path:
    """`golden-v1.json` hoặc `holdout-v1.json` -> `golden-v1.manifest.json` cùng thư mục."""
    match = re.fullmatch(r"(?:golden|holdout)-(v\d+)\.json", Path(path).name)
    if not match:
        raise SystemExit(f"{path}: tên file golden phải dạng golden-vN.json hoặc holdout-vN.json")
    return Path(path).with_name(f"golden-{match.group(1)}.manifest.json")


def _check_manifest(path: Path) -> None:
    from evaluation.stack.fixture_manifest import fixture_fingerprint

    manifest_path = manifest_path_for(path)
    if not manifest_path.exists():
        raise SystemExit(f"Chưa có {manifest_path.name}: golden chưa đóng băng (chạy golden_cli freeze).")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("files", {}).get(Path(path).name)
    actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if expected != actual:
        raise SystemExit(f"{path}: sha256 khác manifest (file bị sửa sau khi đóng băng).")
    current = fixture_fingerprint()
    if manifest.get("fixtureFingerprint") != current:
        raise SystemExit(
            f"Fixture đã đổi so với lúc đóng băng golden ({manifest.get('fixtureFingerprint')} -> {current}). "
            "Tạo fixture-v2 và golden-v2 thay vì dùng golden cũ."
        )


def load_dataset(path: Path, check_manifest: bool = True) -> list:
    """Danh sách `deepeval.dataset.Golden`. Import DeepEval trễ để module nhẹ khi chỉ cần GROUP_KEYS."""
    from deepeval.dataset import Golden
    from deepeval.test_case import ToolCall

    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: gốc file phải là danh sách")
    if check_manifest:
        _check_manifest(path)
    goldens = []
    for index, raw in enumerate(data):
        extra = set(raw) - _ITEM_KEYS
        if extra:
            raise ValueError(f"{path}[{index}]: khóa không tồn tại {sorted(extra)}")
        meta = raw.get("additional_metadata") or {}
        if meta.get("type") not in GROUP_KEYS:
            raise ValueError(f"{path}[{index}]: type '{meta.get('type')}' không thuộc {GROUP_KEYS}")
        tools = [ToolCall(name=t["name"], input_parameters=t.get("input_parameters") or {})
                 for t in raw.get("expected_tools") or []]
        goldens.append(Golden(
            input=raw["input"],
            expected_output=raw.get("expected_output"),
            context=raw.get("context") or None,
            expected_tools=tools or None,
            additional_metadata=meta,
        ))
    return goldens
