"""Chấm bằng RAGAS (0.4.x, API legacy `ragas.metrics` + `evaluate`), judge qua OpenRouter. Import trễ."""
from rag.config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL
from rag.settings.settings_models import Settings



def ragas_scores(samples: list[dict], settings: Settings) -> dict[str, float]:
    # Import trễ để repo chạy được khi chưa cài requirements-eval.txt.
    from langchain_openai import ChatOpenAI
    from ragas import EvaluationDataset, evaluate
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy

    evaluation = settings.evaluation
    judge = LangchainLLMWrapper(
        ChatOpenAI(
            model=evaluation.judge_model,
            temperature=evaluation.judge_temperature,
            base_url=OPENROUTER_BASE_URL,
            api_key=OPENROUTER_API_KEY,
        )
    )
    # answer_relevancy cần embedding: dùng đúng model embedding của chỉ mục, chạy local.
    # Metric legacy cần giao diện embed_query/embed_documents: bọc embeddings của langchain.
    embeddings = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=settings.index.embedding_model))
    dataset = EvaluationDataset.from_list(
        [
            {
                "user_input": s["question"],
                "response": s["answer"],
                "retrieved_contexts": s["contexts"],
                "reference": s["ground_truth"],
            }
            for s in samples
        ]
    )
    metrics = [Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference(), LLMContextRecall()]
    # Cột kết quả của ragas lấy theo metric.name (không tự đoán chuỗi); tên dự án theo đúng thứ tự trên.
    columns = dict(zip((m.name for m in metrics), ("faithfulness", "answer_relevancy", "context_precision", "context_recall")))
    result = evaluate(dataset=dataset, metrics=metrics, llm=judge, embeddings=embeddings, show_progress=False)
    frame = result.to_pandas()
    # mean() bỏ qua NaN (mục judge lỗi); cột không có giá trị nào thì bỏ khỏi kết quả.
    return {
        name: float(frame[column].mean()) for column, name in columns.items()
        if column in frame and frame[column].notna().any()
    }
