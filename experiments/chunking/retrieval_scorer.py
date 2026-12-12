"""Bước 4b: dựng chỉ mục cho một cách cắt, tìm kiếm từng câu hỏi và tính điểm.

Chỉ mục nằm trong bộ nhớ, không đụng tới Qdrant của chatbot.
Tìm thử trên 5 tờ, từ thư mục pharmacy-rag:
    .venv\\Scripts\\python.exe -m experiments.chunking.retrieval_scorer
"""
import time
import warnings

from qdrant_client import QdrantClient, models

from experiments.chunking.chunking_strategies import Variant, make_chunks
from experiments.chunking.prepare_sample_docs import load_sample
from experiments.chunking.question_set import normalize
from rag.config import QDRANT_ALIAS
from rag.corpus.chunk_encoder import EncodedChunk
from rag.corpus.corpus_chunker import to_point_id
from rag.corpus.qdrant_corpus_store import QdrantCorpusStore
from rag.retrieval.bm25_sparse_encoder import document_length, encode_document
from rag.retrieval.hybrid_retriever import HybridRetriever
from rag.retrieval.text_embedder import TextEmbedder
from rag.settings.settings_loader import get_settings

SEARCH_LIMIT = 30  # lấy dư để đủ đoạn mà đong đến ngân sách ký tự
MAIN_BUDGET = 5000  # số đo chính
SECOND_BUDGET = 3000  # dùng để kiểm kết luận có vững không
TOP_K = 6
RANK_CUTOFFS = [1, 3, TOP_K, 20]  # các mốc k của Hit@k


# --- Dựng chỉ mục --------------------------------------------------------------

def cut_all_documents(documents, variant, embedder):
    chunks = []
    for document in documents:
        chunks.extend(make_chunks(document, variant, embedder))
    return chunks


def average_length(chunks):
    """BM25 cần độ dài trung bình (tính theo số từ) của các đoạn."""
    total = 0
    for chunk in chunks:
        total += document_length(chunk.text)
    return total / len(chunks)


def to_point(chunk, dense_vector, average):
    """Đổi một đoạn thành một "điểm" trong Qdrant: 2 vector và thông tin đi kèm."""
    chunk_id = f"{chunk.doc_id}:{chunk.chunk_index}"
    payload = {
        "chunk_id": chunk_id,
        "doc_id": chunk.doc_id,
        "drug_id": chunk.drug_id,
        "doc_type": "drug_section",
        "section": "hdsd_goc",
        "title": "",
        "text": chunk.text,
    }
    return EncodedChunk(
        chunk_id=chunk_id,
        point_id=to_point_id(chunk_id),
        dense=dense_vector,  # vector theo nghĩa
        sparse=encode_document(chunk.text, average),  # vector theo từ khoá (BM25)
        payload=payload,
    )


def build_retriever(chunks, embedder):
    texts = [chunk.text for chunk in chunks]
    dense_vectors = embedder.embed_passages(texts)
    average = average_length(chunks)

    points = []
    for chunk, dense_vector in zip(chunks, dense_vectors):
        points.append(to_point(chunk, dense_vector, average))

    client = QdrantClient(":memory:")
    store = QdrantCorpusStore(client)
    with warnings.catch_warnings():
        # Bản trong bộ nhớ cảnh báo là không dùng chỉ mục phụ, không ảnh hưởng kết quả.
        warnings.simplefilter("ignore")
        store.create_collection(QDRANT_ALIAS)
    store.upsert(QDRANT_ALIAS, points)

    return HybridRetriever(client, embedder, get_settings().retrieval)


# --- Chấm một câu hỏi ----------------------------------------------------------

def is_correct(result, question):
    """Đúng thuốc và chứa trọn câu trích."""
    if result.payload["drug_id"] != question["drug_id"]:
        return False
    return normalize(question["quote"]) in normalize(result.text)


def find_rank(results, question):
    """Đoạn đúng đầu tiên đứng thứ mấy (từ 1). Không có thì trả về None."""
    for position, result in enumerate(results, start=1):
        if is_correct(result, question):
            return position
    return None


def take_within_budget(results, budget):
    """Lấy đoạn từ trên xuống cho đến khi thêm đoạn nữa thì vượt ngân sách."""
    taken = []
    used = 0
    for result in results:
        if used + len(result.text) > budget:
            break
        taken.append(result)
        used += len(result.text)
    return taken


def make_drug_filter(drug_id):
    """Chỉ cho tìm trong các đoạn của đúng thuốc đó, giống chatbot thật khi đã nhận ra thuốc."""
    return models.Filter(
        must=[models.FieldCondition(key="drug_id", match=models.MatchValue(value=drug_id))]
    )


def score_questions(retriever, questions, use_drug_filter=False):
    hit_main_ids = []
    hit_second = 0
    # Hit@k: đoạn đúng nằm trong k đoạn đầu. Đếm số câu trúng cho từng k.
    hits_at = {cutoff: 0 for cutoff in RANK_CUTOFFS}
    # Hạng của đoạn đúng đầu tiên cho từng câu (None nếu không có trong kết quả).
    # Lưu lại để sau này thêm metric theo hạng mà không phải chạy lại.
    ranks = {}
    reciprocal_ranks = 0.0
    top_k_chars = 0

    for question in questions:
        # Có lọc: thuốc của câu hỏi lấy từ bộ câu hỏi (coi như đã nhận diện đúng).
        query_filter = None
        if use_drug_filter:
            query_filter = make_drug_filter(question["drug_id"])
        results = retriever.search(question["question"], SEARCH_LIMIT, query_filter)
        rank = find_rank(results, question)
        ranks[question["id"]] = rank

        if find_rank(take_within_budget(results, MAIN_BUDGET), question) is not None:
            hit_main_ids.append(question["id"])
        if find_rank(take_within_budget(results, SECOND_BUDGET), question) is not None:
            hit_second += 1
        if rank is not None:
            reciprocal_ranks += 1 / rank
            for cutoff in RANK_CUTOFFS:
                if rank <= cutoff:
                    hits_at[cutoff] += 1
        for result in results[:TOP_K]:
            top_k_chars += len(result.text)

    count = len(questions)
    return {
        "questions": count,
        "hit_5000": len(hit_main_ids),
        "hit_3000": hit_second,
        "hit_at_1": hits_at[1],
        "hit_at_3": hits_at[3],
        "hit_at_6": hits_at[TOP_K],
        "hit_at_20": hits_at[20],
        "mrr": round(reciprocal_ranks / count, 3),
        "top6_chars": round(top_k_chars / count),
        "hit_ids": hit_main_ids,
        "ranks": ranks,
    }


# --- Chấm một cách cắt ---------------------------------------------------------

def count_truncated(chunks, embedder):
    """Số đoạn dài hơn mức model đọc được, phần đuôi bị bỏ khi tạo vector."""
    limit = embedder.model.max_seq_length
    count = 0
    for chunk in chunks:
        token_ids = embedder.model.tokenizer(chunk.text)["input_ids"]
        if len(token_ids) > limit:
            count += 1
    return count


def evaluate(variant, documents, questions, embedder, use_drug_filter=False):
    """Cắt, dựng chỉ mục, chấm. questions rỗng thì chỉ đo số đoạn và thời gian."""
    start = time.perf_counter()
    chunks = cut_all_documents(documents, variant, embedder)
    retriever = build_retriever(chunks, embedder)
    prep_seconds = time.perf_counter() - start

    result = {
        "variant": variant.name,
        "chunks": len(chunks),
        "truncated_ratio": round(count_truncated(chunks, embedder) / len(chunks), 3),
        "prep_seconds": round(prep_seconds, 1),
    }
    if questions:
        result.update(score_questions(retriever, questions, use_drug_filter))
        result["drug_filter"] = use_drug_filter
    return result


def main():
    """Tìm thử một câu để xem kết quả tìm kiếm có hợp lý không."""
    documents = load_sample(5)
    embedder = TextEmbedder()
    variant = Variant(name="section-800", strategy="section")

    chunks = cut_all_documents(documents, variant, embedder)
    retriever = build_retriever(chunks, embedder)

    drug_name = documents[0]["metadata"].get("drug_name") or documents[0]["title"]
    question = f"Thuốc {drug_name} chống chỉ định cho ai?"
    print(f"{len(chunks)} đoạn từ {len(documents)} tờ. Câu hỏi: {question}")

    for position, result in enumerate(retriever.search(question, 3), start=1):
        print(f"\n--- hạng {position}, điểm {result.score:.4f}")
        print(result.text[:600])

    print()
    print(evaluate(variant, documents, [], embedder))


if __name__ == "__main__":
    main()
