"""Bước 4a: đọc bộ câu hỏi và kiểm tra nó trước khi dùng để chấm.

Mỗi dòng trong data/questions.jsonl là một câu, ví dụ:
    {"id": "q001", "split": "select", "type": "chi_dinh",
     "question": "Thuốc X dùng để làm gì?",
     "doc_id": "drug:<mã>:hdsd_goc", "drug_id": "<mã>",
     "quote": "câu chép nguyên văn từ tờ HDSD"}

Kiểm bộ câu hỏi, từ thư mục pharmacy-rag:
    .venv\\Scripts\\python.exe -m experiments.chunking.question_set
"""
import json
import unicodedata
from collections import Counter

from experiments.chunking.prepare_sample_docs import CHUNKING_DIR, get_body, get_drug_id, load_sample

QUESTIONS_PATH = CHUNKING_DIR / "data" / "questions.jsonl"
REQUIRED_FIELDS = ("id", "split", "type", "question", "doc_id", "drug_id", "quote")
SPLITS = ("select", "holdout")  # select: để chọn cách cắt; holdout: cất riêng để kiểm tra cuối


def normalize(text):
    """Bỏ qua khác biệt về xuống dòng, khoảng trắng và cách ghép dấu tiếng Việt.

    Cần vì "Liều" có thể lưu theo 2 kiểu dấu khác nhau, mắt nhìn giống nhưng máy coi là khác.
    """
    text = unicodedata.normalize("NFC", text)
    words = text.split()
    return " ".join(words)


def read_questions():
    questions = []
    with QUESTIONS_PATH.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                questions.append(json.loads(line))
    return questions


def find_problem(question, documents_by_id):
    """Trả về mô tả lỗi của một câu hỏi, hoặc None nếu câu đó ổn."""
    for field in REQUIRED_FIELDS:
        if not question.get(field):
            return f"thiếu trường {field}"

    if question["split"] not in SPLITS:
        return "split phải là select hoặc holdout"

    document = documents_by_id.get(question["doc_id"])
    if document is None:
        return "doc_id không có trong mẫu"

    if question["drug_id"] != get_drug_id(document):
        return "drug_id không khớp doc_id"

    if normalize(question["quote"]) not in normalize(get_body(document)):
        return "câu trích không có trong tờ HDSD"

    return None


def check_questions(questions, documents):
    """Dừng chương trình nếu có câu sai. Nếu không, câu sai sẽ bị tính là "không tìm thấy" oan."""
    documents_by_id = {}
    for document in documents:
        documents_by_id[document["docId"]] = document

    problems = []
    seen_ids = set()
    for question in questions:
        question_id = question.get("id", "(không có id)")
        if question_id in seen_ids:
            problems.append(f"{question_id}: trùng id")
        seen_ids.add(question_id)

        problem = find_problem(question, documents_by_id)
        if problem is not None:
            problems.append(f"{question_id}: {problem}")

    if problems:
        raise ValueError("Bộ câu hỏi có lỗi:\n" + "\n".join(problems))


def load_questions(documents, split):
    """Đọc, kiểm toàn bộ, rồi chỉ trả về các câu thuộc split cần dùng."""
    questions = read_questions()
    check_questions(questions, documents)

    selected = []
    for question in questions:
        if question["split"] == split:
            selected.append(question)
    return selected


def main():
    if not QUESTIONS_PATH.exists():
        print(f"Chưa có file câu hỏi: {QUESTIONS_PATH}")
        return

    questions = read_questions()
    check_questions(questions, load_sample())

    print(f"{len(questions)} câu hỏi, không có lỗi")
    print("Theo split:", dict(Counter(question["split"] for question in questions)))
    print("Theo loại:", dict(Counter(question["type"] for question in questions)))


if __name__ == "__main__":
    main()
