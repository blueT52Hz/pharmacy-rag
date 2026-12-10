"""Đọc prompt và mô tả tool từ thư mục prompts (đường dẫn tương đối tính từ gốc dự án), có cache theo đường dẫn."""
from functools import lru_cache
from pathlib import Path

import yaml

from rag.settings.settings_loader import PROJECT_ROOT
from rag.settings.settings_models import Settings


def _resolve(settings: Settings, filename: str) -> Path:
    base = Path(settings.prompts.dir)
    if not base.is_absolute():
        base = PROJECT_ROOT / base
    return base / filename


@lru_cache(maxsize=None)
def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def _read_yaml(path: Path) -> dict:
    return yaml.safe_load(_read_text(path)) or {}


def load_text(settings: Settings, filename: str) -> str:
    return _read_text(_resolve(settings, filename))


def load_system_prompt(settings: Settings) -> str:
    return load_text(settings, settings.prompts.system_prompt_file)


def load_yaml(settings: Settings, filename: str) -> dict:
    return _read_yaml(_resolve(settings, filename))


def load_tool_descriptions(settings: Settings) -> dict:
    return load_yaml(settings, settings.prompts.tool_descriptions_file)
