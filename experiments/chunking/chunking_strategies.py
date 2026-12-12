"""Bước 3: ba cách cắt một tờ HDSD thành các đoạn.

Cách nào cũng làm 2 việc:
    1. Chia tờ thành các "khối" (mỗi cách chia khối một kiểu).
    2. Đưa từng khối cho code cắt đoạn của chatbot, khối dài quá giới hạn sẽ được cắt tiếp.
Nhờ vậy khác biệt giữa các cách chỉ nằm ở việc chia khối.

Xem thử trên một tờ, từ thư mục pharmacy-rag:
    .venv\\Scripts\\python.exe -m experiments.chunking.chunking_strategies
"""
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from experiments.chunking.leaflet_section_splitter import split_sections
from experiments.chunking.prepare_sample_docs import get_body, get_drug_id, load_sample
from rag.corpus import corpus_chunker
from rag.corpus.corpus_chunker import _split_sentences, chunk_document
from rag.retrieval.text_embedder import TextEmbedder

# Cắt theo ý nghĩa: cắt tại 10% chỗ nối giữa hai câu có độ giống thấp nhất.
SEMANTIC_PERCENTILE = 10


@dataclass(frozen=True)
class Variant:
    """Một cách cắt đem ra so sánh."""

    name: str
    strategy: str  # "current", "section" hoặc "semantic"
    size: int = 800  # số ký tự tối đa của phần nội dung, không tính dòng tiêu đề
    header: str = "production"  # "production", "none" hoặc "with_section"
    overlap: int = 1  # số câu lặp giữa hai đoạn liền nhau (chatbot đang dùng 1)


@dataclass(frozen=True)
class Chunk:
    """Một đoạn sau khi cắt."""

    doc_id: str
    drug_id: str
    chunk_index: int
    text: str


def get_header(document):
    """Dòng đầu: "Thuốc: X | Hoạt chất: Y | Mục: HDSD gốc"."""
    return document["text"].split("\n")[0]


def cut_block(document, header, block, size):
    """Cắt một khối bằng đúng hàm chatbot đang dùng. Mỗi đoạn kết quả có dòng header ở đầu."""
    text_to_cut = header + "\n" + block
    pieces = chunk_document(document["docId"], text_to_cut, size)
    texts = []
    for piece in pieces:
        texts.append(piece.text)
    return texts


# --- Cách 1: đang dùng ---------------------------------------------------------

def cut_current(document, variant):
    """Cả tờ là một khối."""
    return cut_block(document, get_header(document), get_body(document), variant.size)


# --- Cách 2: theo mục ----------------------------------------------------------

def make_section_header(header, section_title):
    """Thay "Mục: HDSD gốc" bằng tên mục thật. Phần mở đầu không có tên thì giữ nguyên."""
    if section_title == "":
        return header
    return header.replace("Mục: HDSD gốc", "Mục: " + section_title)


def cut_by_section(document, variant):
    """Mỗi mục là một khối."""
    texts = []
    for section_title, section_text in split_sections(get_body(document)):
        header = get_header(document)
        if variant.header == "with_section":
            header = make_section_header(header, section_title)
        texts.extend(cut_block(document, header, section_text, variant.size))
    return texts


# --- Cách 3: theo ý nghĩa ------------------------------------------------------

def get_sentences(body, size):
    """Tách câu giống hệt cách chatbot đang tách."""
    sentences = []
    for sentence in _split_sentences(body, size):
        sentences.append(sentence.text)
    return sentences


def compare_neighbours(vectors):
    """Độ giống giữa câu 0 và 1, câu 1 và 2, ... Càng nhỏ càng khác nghĩa."""
    similarities = []
    for index in range(len(vectors) - 1):
        # Vector đã chuẩn hoá nên tích vô hướng chính là độ giống cosine.
        similarity = float(np.dot(vectors[index], vectors[index + 1]))
        similarities.append(similarity)
    return similarities


def group_by_meaning(sentences, similarities):
    """Gom câu liên tiếp vào một khối, sang khối mới ở chỗ độ giống tụt thấp."""
    threshold = np.percentile(similarities, SEMANTIC_PERCENTILE)

    blocks = []
    current_sentences = [sentences[0]]
    for index in range(1, len(sentences)):
        similarity_with_previous = similarities[index - 1]
        if similarity_with_previous <= threshold:
            blocks.append("\n".join(current_sentences))
            current_sentences = []
        current_sentences.append(sentences[index])

    blocks.append("\n".join(current_sentences))
    return blocks


def cut_by_meaning(document, variant, embedder):
    sentences = get_sentences(get_body(document), variant.size)
    if len(sentences) < 2:
        return cut_current(document, variant)

    vectors = embedder.embed_passages(sentences)
    similarities = compare_neighbours(vectors)

    texts = []
    for block in group_by_meaning(sentences, similarities):
        texts.extend(cut_block(document, get_header(document), block, variant.size))
    return texts


# --- Hàm chính -----------------------------------------------------------------

@contextmanager
def use_overlap(sentence_count):
    """Đổi tạm số câu lặp của bộ cắt đoạn chatbot, xong thì trả lại như cũ.

    Bộ cắt đọc hằng số này trong module của nó. Ta chỉ đổi trong lúc chạy thí nghiệm,
    không sửa code của chatbot.
    """
    original = corpus_chunker.CHUNK_OVERLAP_SENTENCES
    corpus_chunker.CHUNK_OVERLAP_SENTENCES = sentence_count
    try:
        yield
    finally:
        corpus_chunker.CHUNK_OVERLAP_SENTENCES = original


def remove_header(text):
    lines = text.split("\n")
    return "\n".join(lines[1:])


def make_chunks(document, variant, embedder=None):
    """Cắt một tờ theo variant. Chỉ cách "semantic" cần embedder."""
    if variant.header == "with_section" and variant.strategy != "section":
        raise ValueError("Chỉ cách cắt theo mục mới biết tên mục")

    with use_overlap(variant.overlap):
        if variant.strategy == "current":
            texts = cut_current(document, variant)
        elif variant.strategy == "section":
            texts = cut_by_section(document, variant)
        elif variant.strategy == "semantic":
            texts = cut_by_meaning(document, variant, embedder)
        else:
            raise ValueError("Không biết cách cắt: " + variant.strategy)

    chunks = []
    for text in texts:
        if variant.header == "none":
            text = remove_header(text)
        chunk = Chunk(
            doc_id=document["docId"],
            drug_id=get_drug_id(document),
            chunk_index=len(chunks),
            text=text,
        )
        chunks.append(chunk)
    return chunks


def main():
    document = load_sample(1)[0]
    embedder = TextEmbedder()
    variants = [
        Variant(name="current", strategy="current"),
        Variant(name="section-800", strategy="section"),
        Variant(name="semantic", strategy="semantic"),
    ]

    print(get_header(document))
    print(f"Độ dài tờ: {len(get_body(document))} ký tự")
    for variant in variants:
        chunks = make_chunks(document, variant, embedder)
        lengths = [len(chunk.text) for chunk in chunks]
        print(f"\n===== {variant.name}: {len(chunks)} đoạn, độ dài {lengths}")
        # Chỉ in 3 đoạn đầu để so bằng mắt.
        for chunk in chunks[:3]:
            print(f"\n--- đoạn {chunk.chunk_index}")
            print(chunk.text)


if __name__ == "__main__":
    main()
