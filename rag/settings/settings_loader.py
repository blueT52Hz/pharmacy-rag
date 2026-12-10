"""Nạp Settings từ configs/base.yaml + {APP_ENV}.yaml + experiment, rồi áp biến môi trường cũ."""
import copy
import dataclasses
import logging
import os
import types
import typing
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

from rag.settings.settings_models import (
    ContextGradeSettings, EvaluationSettings, GenerationSettings, IndexSettings, PromptSettings,
    QueryRewriteSettings, RetrievalSettings, RouterSettings, Settings,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

log = logging.getLogger(__name__)
CONFIG_DIR = PROJECT_ROOT / "configs"
TOOL_NAMES = ("tim_kien_thuoc", "tim_san_pham", "xem_ton_kho", "kiem_tra_tuong_tac", "xem_ho_so_khach", "de_xuat_thuoc")
EXPERIMENT_GROUPS = ("retrieval", "query_rewrite", "router", "context_grade", "generation", "prompts", "evaluation")

# Env cũ -> (nhóm, khóa, kiểu). ENV_RUNTIME chỉ áp khi production và không có experiment.
ENV_RUNTIME = {
    "TOP_K": ("retrieval", "top_k", int),
    "PREFETCH_LIMIT": ("retrieval", "prefetch_limit", int),
    "DETECT_TOP_K": ("retrieval", "detect_top_k", int),
    "MAX_DETECTED_DRUGS": ("retrieval", "max_detected_drugs", int),
    "LLM_MODEL": ("generation", "model", str),
    "LLM_TEMPERATURE": ("generation", "temperature", float),
}
# Env của khóa index luôn áp dụng.
ENV_INDEX = {
    "EMBEDDING_MODEL": ("index", "embedding_model", str),
    "EMBEDDING_MODEL_REVISION": ("index", "embedding_model_revision", str),
    "EMBEDDING_DIM": ("index", "embedding_dim", int),
    "CHUNK_SIZE": ("index", "chunk_size", int),
    "CHUNK_OVERLAP_SENTENCES": ("index", "chunk_overlap_sentences", int),
    "BM25_K1": ("index", "bm25_k1", float),
    "BM25_B": ("index", "bm25_b", float),
}


class SettingsError(ValueError):
    """Cấu hình sai: khóa thừa/thiếu, sai kiểu, tên tool lạ, experiment đụng khóa index."""


def deep_merge(base: dict, override: dict) -> dict:
    """Gộp đệ quy override vào bản sao của base (dict gộp theo khóa, giá trị khác thì thay hẳn)."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_yaml(path: Path) -> dict:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as e:
        raise SettingsError(f"không đọc được {path}: {e}") from e
    if not isinstance(data, dict):
        raise SettingsError(f"{path}: gốc file phải là mapping")
    return data


def _type_ok(value, tp) -> bool:
    """Kiểm kiểu nông cho các kiểu dùng trong settings_models (bool không được coi là số)."""
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        return any(_type_ok(value, a) for a in typing.get_args(tp))
    if tp is type(None):
        return value is None
    if tp is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if tp is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if origin is tuple:
        return isinstance(value, (list, tuple))
    if origin is dict:
        return isinstance(value, dict)
    return isinstance(value, tp)


def _build(cls, data, path: str):
    """Dựng dataclass từ dict; ném SettingsError nêu đường dẫn khóa khi thừa/thiếu/sai kiểu."""
    if not isinstance(data, dict):
        raise SettingsError(f"{path}: phải là mapping")
    hints = typing.get_type_hints(cls)
    names = [f.name for f in dataclasses.fields(cls)]
    for key in data:
        if key not in names:
            raise SettingsError(f"khóa không tồn tại: {path}.{key}")
    kwargs = {}
    for name in names:
        if name not in data:
            raise SettingsError(f"thiếu khóa: {path}.{name}")
        tp, value = hints[name], data[name]
        sub = f"{path}.{name}"
        if dataclasses.is_dataclass(tp):
            kwargs[name] = _build(tp, value, sub)
            continue
        if not _type_ok(value, tp):
            raise SettingsError(f"{sub}: sai kiểu, nhận {value!r}")
        kwargs[name] = tuple(value) if typing.get_origin(tp) is tuple else value
    return cls(**kwargs)


def _validate_tools(tools: tuple[str, ...]) -> None:
    if not tools:
        raise SettingsError("generation.enabled_tools: không được rỗng")
    unknown = [t for t in tools if t not in TOOL_NAMES]
    if unknown:
        raise SettingsError(f"generation.enabled_tools: tool lạ {unknown}, hợp lệ: {list(TOOL_NAMES)}")


def _apply_env(raw: dict, table: dict) -> list[str]:
    """Ghi đè giá trị env (không rỗng) vào dict thô; trả về danh sách khóa bị ghi đè."""
    applied = []
    for env_name, (group, key, conv) in table.items():
        value = os.getenv(env_name)
        if not value:
            continue
        try:
            raw[group][key] = conv(value)
        except ValueError as e:
            raise SettingsError(f"biến môi trường {env_name}={value!r} không hợp lệ") from e
        applied.append(f"{group}.{key}")
    return applied


ROOT_KEYS = frozenset(
    {"index", "retrieval", "query_rewrite", "router", "context_grade", "generation", "prompts", "evaluation"}
)


def _read_index_profile(name: str) -> dict:
    """Bộ tham số chỉ mục thay thế (configs/index-profiles/<name>.yaml), chọn bằng env INDEX_PROFILE."""
    profile_dir = CONFIG_DIR / "index-profiles"
    valid = sorted(p.stem for p in profile_dir.glob("*.yaml"))
    if name not in valid:
        raise SettingsError(f"INDEX_PROFILE={name!r} không có, hợp lệ: {valid}")
    data = _read_yaml(profile_dir / f"{name}.yaml")
    if set(data) != {"index"} or not isinstance(data["index"], dict):
        raise SettingsError(f"configs/index-profiles/{name}.yaml: chỉ được có khóa gốc 'index'")
    return data["index"]


def load_settings(experiment: Path | dict | None = None, app_env: str | None = None) -> Settings:
    """Nạp cấu hình: base -> {app_env}.yaml -> experiment (đường dẫn hoặc dict), rồi áp env."""
    app_env = app_env or os.getenv("APP_ENV") or "production"
    if app_env not in ("development", "production"):
        raise SettingsError(f"APP_ENV={app_env!r} không hợp lệ, hợp lệ: development, production")
    raw = _read_yaml(CONFIG_DIR / "base.yaml")
    env_file = CONFIG_DIR / f"{app_env}.yaml"
    if env_file.exists():
        raw = deep_merge(raw, _read_yaml(env_file))
    unknown_roots = [k for k in raw if k not in ROOT_KEYS]
    if unknown_roots:
        raise SettingsError(f"configs/base.yaml + {app_env}.yaml: khóa gốc không tồn tại {unknown_roots}")
    profile = os.getenv("INDEX_PROFILE") or None
    if profile:
        # Profile phải ghi đủ khóa: thay hẳn nhóm index, không gộp để khỏi lẫn tham số của model khác.
        raw["index"] = _read_index_profile(profile)
    if experiment is not None:
        exp = experiment if isinstance(experiment, dict) else _read_yaml(Path(experiment))
        if "index" in exp:
            raise SettingsError("experiment không được chứa khóa 'index' (tham số chỉ mục cố định)")
        extra = [k for k in exp if k != "name" and k not in EXPERIMENT_GROUPS]
        if extra:
            raise SettingsError(f"experiment: khóa gốc không tồn tại {extra}")
        raw = deep_merge(raw, {k: v for k, v in exp.items() if k != "name"})

    overrides = _apply_env(raw, ENV_INDEX)
    if experiment is None and app_env == "production":
        overrides += _apply_env(raw, ENV_RUNTIME)

    settings = Settings(
        index=_build(IndexSettings, raw.get("index"), "index"),
        retrieval=_build(RetrievalSettings, raw.get("retrieval"), "retrieval"),
        query_rewrite=_build(QueryRewriteSettings, raw.get("query_rewrite"), "query_rewrite"),
        router=_build(RouterSettings, raw.get("router"), "router"),
        context_grade=_build(ContextGradeSettings, raw.get("context_grade"), "context_grade"),
        generation=_build(GenerationSettings, raw.get("generation"), "generation"),
        prompts=_build(PromptSettings, raw.get("prompts"), "prompts"),
        evaluation=_build(EvaluationSettings, raw.get("evaluation"), "evaluation"),
        app_env=app_env,
        index_profile=profile,
        env_overrides=tuple(overrides),
    )
    _validate_tools(settings.generation.enabled_tools)
    log.info("Cấu hình hiệu lực (app_env=%s, env_overrides=%s): %s",
             app_env, list(overrides) or "không", dataclasses.asdict(settings))
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Settings mặc định của tiến trình (không experiment), nạp một lần."""
    return load_settings()
