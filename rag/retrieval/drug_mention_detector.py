"""Nhận diện thuốc được nhắc trong câu hỏi: ứng viên từ hybrid search, giữ khi tên hoặc số đăng ký xuất hiện."""
import re
from dataclasses import dataclass, field

from qdrant_client import models

from rag.retrieval.bm25_sparse_encoder import strip_accents
from rag.retrieval.hybrid_retriever import HybridRetriever
from rag.settings.settings_models import RetrievalSettings

_NOT_ALNUM = re.compile(r"[\W_]+")
_DDINTER_DOC_TYPES = ("ddinter_pair", "ddinter_unknown", "ddinter_disease", "ddinter_food")
_SPACED_UNIT = re.compile(r"\b(\d+) (mg|mcg|g|ml|iu|ui)\b")
_STRENGTH = re.compile(r"\d+(?:mg|mcg|g|ml|iu|ui)?")  # "500", "500mg"; không gồm "b1", "3b"
_STRENGTH_IN_QUESTION = re.compile(r"(?:\d{2,}|\d+(?:mg|mcg|g|ml|iu|ui))\b")
_GENERIC_STEMS = {"vitamin", "thuoc"}


@dataclass
class DetectedDrugs:
    drugs: list[dict] = field(default_factory=list)  # payload của thuốc đại diện
    ddinter_ids: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def normalize_name(text: str) -> str:
    """Bỏ dấu, chữ thường, chỉ giữ chữ và số; dính số với đơn vị ("500 mg" -> "500mg")."""
    plain = _NOT_ALNUM.sub(" ", strip_accents(text).lower()).strip()
    return _SPACED_UNIT.sub(r"\1\2", plain)


def _name_stem(name: str) -> str:
    """Phần tên đứng trước hàm lượng: "apiragan 500" -> "apiragan". Rỗng khi tên không có hàm lượng."""
    tokens = name.split()
    for index, token in enumerate(tokens):
        if _STRENGTH.fullmatch(token):
            return " ".join(tokens[:index])
    return ""


def _mentions_stem(normalized_question: str, stem: str, min_length: int) -> bool:
    """Hỏi tên không kèm hàm lượng. Câu hỏi nêu hàm lượng khác thì không tính là nhắc tới thuốc này."""
    if len(stem) < min_length or stem in _GENERIC_STEMS:
        return False
    parts = normalized_question.split(f" {stem} ")[1:]
    return any(not _STRENGTH_IN_QUESTION.match(rest) for rest in parts)


def _mentions(question: str, normalized_question: str, payload: dict, min_length: int) -> bool:
    # min_length: tên quá ngắn ("C") khớp tràn lan
    name = normalize_name(payload.get("drug_name") or "")
    if len(name) >= min_length and f" {name} " in normalized_question:
        return True
    if _mentions_stem(normalized_question, _name_stem(name), min_length):
        return True
    registration = "".join((payload.get("registration_number") or "").split()).upper()
    return bool(registration) and registration in question.upper()


def detect_drugs(question: str, retriever: HybridRetriever, settings: RetrievalSettings) -> DetectedDrugs:
    overview_only = models.Filter(
        must=[models.FieldCondition(key="doc_type", match=models.MatchValue(value="drug_overview"))]
    )
    normalized_question = f" {normalize_name(question)} "
    groups: dict[tuple, dict[str, dict]] = {}  # khoá nhóm -> drug_id -> payload, theo thứ tự điểm
    for candidate in retriever.search(question, settings.detect_top_k, overview_only):
        payload = candidate.payload
        if not _mentions(question, normalized_question, payload, settings.min_drug_name_length):
            continue
        key = (tuple(sorted(payload.get("ddinter_ids") or [])), normalize_name(payload.get("drug_name") or ""))
        groups.setdefault(key, {}).setdefault(payload["drug_id"], payload)

    detected = DetectedDrugs()
    for members in list(groups.values())[: settings.max_detected_drugs]:
        representative = next(iter(members.values()))
        detected.drugs.append(representative)
        if len(members) > 1:
            detected.notes.append(
                f'Có {len(members)} thuốc cùng tên "{representative["drug_name"]}"; '
                "ngữ cảnh chỉ gồm thuốc đại diện."
            )
    detected.ddinter_ids = sorted({item for drug in detected.drugs for item in drug.get("ddinter_ids") or []})
    return detected


def build_drug_filter(detected: DetectedDrugs) -> models.Filter | None:
    """Tài liệu của chính thuốc đó, hoặc tài liệu DDInter của hoạt chất trong nó."""
    if not detected.drugs:
        return None
    drug_ids = [drug["drug_id"] for drug in detected.drugs]
    conditions = [models.FieldCondition(key="drug_id", match=models.MatchAny(any=drug_ids))]
    if detected.ddinter_ids:
        # Chỉ tài liệu DDInter: lọc riêng theo hoạt chất sẽ kéo cả tờ HDSD của thuốc KHÁC cùng hoạt chất.
        interactions = models.Filter(
            must=[
                models.FieldCondition(key="ddinter_ids", match=models.MatchAny(any=detected.ddinter_ids)),
                models.FieldCondition(key="doc_type", match=models.MatchAny(any=list(_DDINTER_DOC_TYPES))),
            ]
        )
        conditions.append(interactions)
    return models.Filter(should=conditions)
