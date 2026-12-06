"""Chia tài liệu thành chunk theo câu. Dòng đầu của text là header, được gắn vào đầu mọi chunk."""
import re
import uuid
from dataclasses import dataclass

from rag.config import CHUNK_OVERLAP_SENTENCES, CHUNK_SIZE

_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")
_BULLETS = ("- ", "• ")


@dataclass(frozen=True)
class CorpusChunk:
    chunk_id: str  # "{doc_id}:{index}"
    point_id: str
    doc_id: str
    chunk_index: int
    text: str  # đã kèm header


@dataclass(frozen=True)
class _Sentence:
    text: str
    line: int  # câu cùng dòng gốc nối bằng khoảng trắng, khác dòng nối bằng xuống dòng


def to_point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def _hard_split(text: str, size: int) -> list[str]:
    """Câu dài hơn `size`: cắt tại khoảng trắng gần `size` nhất."""
    pieces: list[str] = []
    while len(text) > size:
        cut = text.rfind(" ", 0, size + 1)
        if cut <= 0:
            cut = size
        pieces.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        pieces.append(text)
    return pieces


def _split_sentences(body: str, size: int) -> list[_Sentence]:
    sentences: list[_Sentence] = []
    lines = (line.strip() for line in body.split("\n"))
    for number, line in enumerate(line for line in lines if line):
        # Dòng gạch đầu dòng giữ nguyên là một câu.
        parts = [line] if line.startswith(_BULLETS) else _SENTENCE_END.split(line)
        for part in parts:
            sentences.extend(_Sentence(piece, number) for piece in _hard_split(part, size))
    return sentences


def _join(sentences: list[_Sentence]) -> str:
    text = sentences[0].text
    for previous, current in zip(sentences, sentences[1:]):
        text += (" " if current.line == previous.line else "\n") + current.text
    return text


def _group(sentences: list[_Sentence], size: int) -> list[str]:
    bodies: list[str] = []
    current: list[_Sentence] = []
    fresh = 0  # số câu mới trong nhóm, không tính câu chồng lấn
    for sentence in sentences:
        if fresh and len(_join(current + [sentence])) > size:
            bodies.append(_join(current))
            # Chỉ chồng lấn khi nhóm trước có nhiều câu hơn phần chồng lấn, để luôn tiến lên.
            overlap = current[-CHUNK_OVERLAP_SENTENCES:] if len(current) > CHUNK_OVERLAP_SENTENCES > 0 else []
            # Câu chồng lấn cộng câu mới đã vượt cỡ thì bỏ phần chồng lấn.
            if overlap and len(_join(overlap + [sentence])) > size:
                overlap = []
            current, fresh = list(overlap), 0
        current.append(sentence)
        fresh += 1
    if fresh:
        bodies.append(_join(current))
    return bodies


def chunk_document(doc_id: str, text: str, size: int = CHUNK_SIZE) -> list[CorpusChunk]:
    header, _, body = text.partition("\n")
    bodies = _group(_split_sentences(body, size), size)
    texts = [f"{header}\n{part}" for part in bodies] or [header]
    chunks = []
    for index, chunk_text in enumerate(texts):
        chunk_id = f"{doc_id}:{index}"
        chunks.append(CorpusChunk(chunk_id, to_point_id(chunk_id), doc_id, index, chunk_text))
    return chunks
