"""Sparse vector BM25 cho Qdrant: ở đây chỉ tính phần TF, IDF do Qdrant tính (modifier IDF)."""
import hashlib
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from rag.config import BM25_B, BM25_K1

_TOKEN = re.compile(r"[^\W_]+")


@dataclass(frozen=True)
class SparseVec:
    indices: list[int]
    values: list[float]


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    plain = "".join(char for char in decomposed if not unicodedata.combining(char))
    return plain.replace("đ", "d").replace("Đ", "D")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(unicodedata.normalize("NFC", text).lower())


def expand_tokens(tokens: list[str]) -> list[str]:
    """Thêm biến thể bỏ dấu để "ruou" khớp "rượu"."""
    expanded = list(tokens)
    for token in tokens:
        plain = strip_accents(token)
        if plain != token:
            expanded.append(plain)
    return expanded


def token_index(token: str) -> int:
    # Không dùng hash(): giá trị đổi giữa các tiến trình.
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "little")


def document_length(text: str) -> int:
    return len(tokenize(text))


def encode_document(text: str, avg_len: float, k1: float = BM25_K1, b: float = BM25_B) -> SparseVec:
    tokens = tokenize(text)
    frequencies = Counter(token_index(token) for token in expand_tokens(tokens))
    norm = k1 * (1 - b + b * len(tokens) / max(avg_len, 1.0))
    return SparseVec(
        indices=list(frequencies),
        values=[tf * (k1 + 1) / (tf + norm) for tf in frequencies.values()],
    )


def encode_query(text: str) -> SparseVec:
    indices = list(dict.fromkeys(token_index(token) for token in expand_tokens(tokenize(text))))
    return SparseVec(indices=indices, values=[1.0] * len(indices))
