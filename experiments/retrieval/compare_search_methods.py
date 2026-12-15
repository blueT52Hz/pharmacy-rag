"""So sánh 3 cách tìm kiếm, giữ nguyên cách cắt đoạn đang dùng.

    dense   chỉ tìm theo nghĩa (vector của model embedding)
    sparse  chỉ tìm theo từ khóa (BM25)
    hybrid  trộn hai danh sách trên bằng RRF, giống chatbot đang chạy

Cắt đoạn và dựng chỉ mục một lần, rồi chạy cả 3 cách trên đúng chỉ mục đó,
mỗi cách đo 2 lần: không lọc và có lọc theo thuốc.

Dữ liệu, bộ câu hỏi và cách chấm dùng lại của thí nghiệm chunking.

Chạy từ thư mục pharmacy-rag:
    .venv\\Scripts\\python.exe -m experiments.retrieval.compare_search_methods
"""
import argparse
import json
import time
from pathlib import Path

from qdrant_client import models

from experiments.chunking.chunking_strategies import Variant
from experiments.chunking.prepare_sample_docs import load_sample
from experiments.chunking.question_set import load_questions
from experiments.chunking.retrieval_scorer import build_retriever, cut_all_documents, score_questions
from rag.config import QDRANT_ALIAS
from rag.retrieval.bm25_sparse_encoder import encode_query
from rag.retrieval.hybrid_retriever import to_chunk
from rag.retrieval.text_embedder import TextEmbedder

RESULTS_DIR = Path(__file__).parent / "results"
CURRENT_CHUNKING = Variant(name="current", strategy="current")


class SingleVectorRetriever:
    """Tìm chỉ bằng một loại vector. Có hàm search giống HybridRetriever để chấm chung một cách."""

    def __init__(self, client, embedder, vector_name):
        self.client = client
        self.embedder = embedder
        self.vector_name = vector_name  # "dense" hoặc "sparse"

    def make_query_vector(self, question):
        if self.vector_name == "dense":
            return self.embedder.embed_query(question)
        sparse = encode_query(question)
        return models.SparseVector(indices=sparse.indices, values=sparse.values)

    def search(self, question, limit, query_filter=None):
        response = self.client.query_points(
            QDRANT_ALIAS,
            query=self.make_query_vector(question),
            using=self.vector_name,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        return [to_chunk(point.payload, point.score) for point in response.points]


def make_retrievers(documents, embedder):
    """Ba cách tìm dùng chung một chỉ mục."""
    chunks = cut_all_documents(documents, CURRENT_CHUNKING, embedder)
    hybrid = build_retriever(chunks, embedder)
    print(f"{len(documents)} tờ, {len(chunks)} đoạn", flush=True)
    return {
        "dense": SingleVectorRetriever(hybrid.client, embedder, "dense"),
        "sparse": SingleVectorRetriever(hybrid.client, embedder, "sparse"),
        "hybrid": hybrid,
    }


def print_result(result):
    total = result["questions"]
    drug_filter = "có lọc" if result["drug_filter"] else "không lọc"
    print(
        f"{result['method']:<7} {drug_filter:<10}"
        f"  hit5000={result['hit_5000']}/{total}  hit3000={result['hit_3000']}/{total}"
        f"  hit@1={result['hit_at_1']}  hit@3={result['hit_at_3']}"
        f"  hit@6={result['hit_at_6']}  hit@20={result['hit_at_20']}"
        f"  mrr={result['mrr']}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["select", "holdout"], default="select")
    split = parser.parse_args().split

    start = time.perf_counter()
    documents = load_sample()
    questions = load_questions(documents, split)
    retrievers = make_retrievers(documents, TextEmbedder())

    results = []
    for use_drug_filter in [False, True]:
        for method, retriever in retrievers.items():
            result = {"method": method, "drug_filter": use_drug_filter}
            result.update(score_questions(retriever, questions, use_drug_filter))
            print_result(result)
            results.append(result)

    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"search-methods-{split}.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Tổng thời gian: {(time.perf_counter() - start) / 60:.1f} phút")
    print(f"Đã lưu: {path}")


if __name__ == "__main__":
    main()
