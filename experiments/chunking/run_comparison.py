"""Bước 4c: chạy một vòng so sánh và lưu kết quả.

Ví dụ, từ thư mục pharmacy-rag:
    # Chạy thử 20 tờ, chỉ đo số đoạn và thời gian (chưa cần câu hỏi)
    .venv\\Scripts\\python.exe -m experiments.chunking.run_comparison --round 1 --limit 20 --no-score

    # Vòng 1 thật
    .venv\\Scripts\\python.exe -m experiments.chunking.run_comparison --round 1

    # Vòng 2, cải thiện cách thắng
    .venv\\Scripts\\python.exe -m experiments.chunking.run_comparison --round 2 --base section-800

    # Kiểm tra cuối, chỉ vài cách, trên các câu cất riêng
    .venv\\Scripts\\python.exe -m experiments.chunking.run_comparison --round 1 --split holdout --only current,section-800

    # Vòng 3: các độ dài khác của cách gom câu (400, 600, 1200)
    .venv\\Scripts\\python.exe -m experiments.chunking.run_comparison --round 3

    # Tìm khi đã lọc theo thuốc (kết quả vào file round1-select-drug-filter.json)
    .venv\\Scripts\\python.exe -m experiments.chunking.run_comparison --round 1 --drug-filter --only current,section-800
"""
import argparse
import dataclasses
import json
import time

from experiments.chunking.chunking_strategies import Variant
from experiments.chunking.prepare_sample_docs import CHUNKING_DIR, load_sample
from experiments.chunking.question_set import load_questions
from experiments.chunking.retrieval_scorer import evaluate
from rag.retrieval.text_embedder import TextEmbedder

RESULTS_DIR = CHUNKING_DIR / "results"

ROUND_1_VARIANTS = [
    Variant(name="current", strategy="current"),
    Variant(name="section-400", strategy="section", size=400),
    Variant(name="section-800", strategy="section", size=800),
    Variant(name="section-1200", strategy="section", size=1200),
    Variant(name="semantic", strategy="semantic"),
]


# Vòng 3: chỉ đổi độ dài đoạn của cách gom câu, số câu lặp giữ nguyên (1 câu).
# Độ dài 800 chính là cách "current" của vòng 1 nên không chạy lại.
ROUND_3_VARIANTS = [
    Variant(name="current-400", strategy="current", size=400),
    Variant(name="current-600", strategy="current", size=600),
    Variant(name="current-1200", strategy="current", size=1200),
]


# Vòng 4: chỉ đổi số câu lặp của cách gom câu 800 ký tự (đang dùng là 1 câu).
ROUND_4_VARIANTS = [
    Variant(name="current-overlap-0", strategy="current", overlap=0),
    Variant(name="current-overlap-2", strategy="current", overlap=2),
]


def find_variant(name):
    for variant in ROUND_1_VARIANTS:
        if variant.name == name:
            return variant
    raise ValueError("Không có cách cắt tên: " + name)


def make_round_2_variants(base):
    """Từ cách thắng vòng 1, mỗi biến thể đổi đúng một thứ."""
    variants = [base]
    variants.append(dataclasses.replace(base, name=base.name + "+no-header", header="none"))
    if base.strategy == "section":
        variants.append(dataclasses.replace(base, name=base.name + "+section-header", header="with_section"))
    return variants


def choose_variants(arguments):
    if arguments.round == 1:
        variants = ROUND_1_VARIANTS
    elif arguments.round == 3:
        variants = ROUND_3_VARIANTS
    elif arguments.round == 4:
        variants = ROUND_4_VARIANTS
    else:
        if arguments.base is None:
            raise ValueError("Vòng 2 cần --base, ví dụ --base section-800")
        variants = make_round_2_variants(find_variant(arguments.base))

    if arguments.only is None:
        return variants

    wanted_names = arguments.only.split(",")
    chosen = []
    for variant in variants:
        if variant.name in wanted_names:
            chosen.append(variant)
    if len(chosen) != len(wanted_names):
        raise ValueError("Có tên trong --only không thuộc vòng này")
    return chosen


def choose_questions(arguments, documents):
    if arguments.no_score:
        return []

    # Kiểm câu hỏi với toàn bộ mẫu, rồi mới bỏ những câu thuộc tờ không nạp (khi dùng --limit).
    questions = load_questions(load_sample(), arguments.split)
    loaded_ids = {document["docId"] for document in documents}
    return [question for question in questions if question["doc_id"] in loaded_ids]


def save_result(path, result):
    """Ghi sau mỗi cách cắt, lỡ dừng giữa chừng thì phần đã chạy không mất."""
    results = []
    if path.exists():
        results = json.loads(path.read_text(encoding="utf-8"))

    # Chạy lại một cách cắt thì thay kết quả cũ của nó.
    results = [old for old in results if old["variant"] != result["variant"]]
    results.append(result)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


def print_result(result):
    line = (
        f"{result['variant']:<28} đoạn={result['chunks']:<6} "
        f"cắt đuôi={result['truncated_ratio']:.1%}  chuẩn bị={result['prep_seconds']}s"
    )
    if "hit_5000" in result:
        total = result["questions"]
        line += (
            f"  hit5000={result['hit_5000']}/{total}  hit3000={result['hit_3000']}/{total}"
            f"  hit@1={result['hit_at_1']}  hit@3={result['hit_at_3']}"
            f"  hit@6={result['hit_at_6']}  hit@20={result['hit_at_20']}"
            f"  mrr={result['mrr']}"
        )
    print(line, flush=True)


def read_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, choices=[1, 2, 3, 4], required=True)
    parser.add_argument("--split", choices=["select", "holdout"], default="select")
    parser.add_argument("--limit", type=int, help="chỉ nạp N tờ đầu, dùng khi chạy thử")
    parser.add_argument("--no-score", action="store_true", help="không chấm, chỉ cắt và đo thời gian")
    parser.add_argument("--base", help="cách cắt làm nền cho vòng 2")
    parser.add_argument("--only", help="danh sách tên cách cắt, ngăn bằng dấu phẩy")
    parser.add_argument(
        "--drug-filter",
        action="store_true",
        help="chỉ tìm trong các đoạn của đúng thuốc trong câu hỏi, kết quả lưu file riêng",
    )
    return parser.parse_args()


def main():
    arguments = read_arguments()
    variants = choose_variants(arguments)
    documents = load_sample(arguments.limit)
    questions = choose_questions(arguments, documents)
    embedder = TextEmbedder()

    # Chạy thử thì không lưu, để không lẫn với kết quả thật.
    is_trial = arguments.limit is not None or arguments.no_score
    file_suffix = "-drug-filter" if arguments.drug_filter else ""
    result_path = RESULTS_DIR / f"round{arguments.round}-{arguments.split}{file_suffix}.json"

    print(f"{len(documents)} tờ, {len(questions)} câu hỏi, {len(variants)} cách cắt")
    start = time.perf_counter()
    for variant in variants:
        result = evaluate(variant, documents, questions, embedder, arguments.drug_filter)
        print_result(result)
        if not is_trial:
            save_result(result_path, result)

    print(f"Tổng thời gian: {(time.perf_counter() - start) / 60:.1f} phút")
    if not is_trial:
        print(f"Đã lưu: {result_path}")


if __name__ == "__main__":
    main()
