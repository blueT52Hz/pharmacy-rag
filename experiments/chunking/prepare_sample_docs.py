"""Bước 1: chọn ra các tờ HDSD dùng cho thí nghiệm.

Đầu vào : file corpus tải từ MinIO (thư mục .cache).
Đầu ra  : data/sample-docs.jsonl, mỗi dòng là một tờ HDSD.

Chạy từ thư mục pharmacy-rag:
    .venv\\Scripts\\python.exe -m experiments.chunking.prepare_sample_docs
"""
import json
import random
from pathlib import Path

from rag.corpus.corpus_export_file import iter_documents, verify_export_file

# Thư mục chứa file code này, dùng làm gốc cho các đường dẫn bên dưới.
CHUNKING_DIR = Path(__file__).resolve().parent
CORPUS_PATH = CHUNKING_DIR / ".cache" / "documents.jsonl.gz"
EXPORT_INFO_PATH = CHUNKING_DIR / ".cache" / "export.json"
SAMPLE_PATH = CHUNKING_DIR / "data" / "sample-docs.jsonl"

SAMPLE_SIZE = 100
RANDOM_SEED = 42  # giữ nguyên số này thì lần chạy nào cũng chọn đúng các tờ đó
MIN_CHARS = 1500  # tờ ngắn hơn thì cách cắt nào cũng chỉ ra 1-2 đoạn
MIN_LETTER_RATIO = 0.6  # dưới 60% là chữ cái thường là do đọc ảnh bị lỗi


def check_corpus_file():
    """Dừng chương trình nếu file tải về bị hỏng hoặc thiếu dòng."""
    export_text = EXPORT_INFO_PATH.read_text(encoding="utf-8")
    export_info = json.loads(export_text)
    verify_export_file(CORPUS_PATH, export_info)


def read_leaflets():
    """Đọc corpus, chỉ giữ các tài liệu là tờ HDSD gốc."""
    leaflets = []
    for document in iter_documents(CORPUS_PATH):
        if document["section"] == "hdsd_goc":
            leaflets.append(document)
    return leaflets


def get_body(document):
    """Lấy nội dung tờ HDSD, bỏ dòng đầu tiên (dòng tiêu đề do backend gắn thêm)."""
    lines = document["text"].split("\n")
    body_lines = lines[1:]
    return "\n".join(body_lines)


def count_letter_ratio(text):
    """Trong các ký tự không phải khoảng trắng, bao nhiêu phần là chữ cái (từ 0 đến 1)."""
    letter_count = 0
    visible_count = 0
    for character in text:
        if character.isspace():
            continue
        visible_count += 1
        if character.isalpha():
            letter_count += 1

    if visible_count == 0:
        return 0
    return letter_count / visible_count


def is_readable(document):
    """True nếu tờ HDSD đủ dài và không bị lỗi chữ nặng."""
    body = get_body(document)
    if len(body) < MIN_CHARS:
        return False
    if count_letter_ratio(body) < MIN_LETTER_RATIO:
        return False
    return True


def get_doc_id(document):
    return document["docId"]


def pick_sample(documents):
    """Chọn ngẫu nhiên nhưng lặp lại được."""
    # Sắp xếp trước: cùng seed chỉ cho cùng kết quả khi danh sách đầu vào cùng thứ tự.
    ordered = sorted(documents, key=get_doc_id)
    how_many = min(SAMPLE_SIZE, len(ordered))
    randomizer = random.Random(RANDOM_SEED)
    return randomizer.sample(ordered, how_many)


def save_sample(documents):
    """Ghi mỗi tài liệu thành một dòng JSON."""
    SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SAMPLE_PATH.open("w", encoding="utf-8") as file:
        for document in documents:
            line = json.dumps(document, ensure_ascii=False)
            file.write(line + "\n")


def load_sample(limit=None):
    """Các bước sau dùng hàm này để đọc lại mẫu. limit=20 khi muốn chạy thử."""
    documents = []
    with SAMPLE_PATH.open(encoding="utf-8") as file:
        for line in file:
            documents.append(json.loads(line))

    if limit is not None:
        documents = documents[:limit]
    return documents


def get_drug_id(document):
    """docId có dạng "drug:<mã thuốc>:hdsd_goc", mã thuốc là phần ở giữa."""
    parts = document["docId"].split(":")
    return parts[1]


def main():
    check_corpus_file()

    leaflets = read_leaflets()

    readable_leaflets = []
    for document in leaflets:
        if is_readable(document):
            readable_leaflets.append(document)

    sample = pick_sample(readable_leaflets)
    save_sample(sample)

    removed_count = len(leaflets) - len(readable_leaflets)
    print(f"Tổng số tờ HDSD trong corpus: {len(leaflets)}")
    print(f"Bị loại vì ngắn hoặc lỗi chữ: {removed_count}")
    print(f"Được chọn: {len(sample)}")
    print(f"Đã lưu vào: {SAMPLE_PATH}")


if __name__ == "__main__":
    main()
