"""Các dataclass bất biến mô tả cấu hình RAG (nạp từ configs/*.yaml bởi settings_loader)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class IndexSettings:
    """Tham số chỉ mục: cố định, đổi là phải dựng lại vector."""
    embedding_model: str
    embedding_model_revision: str
    embedding_dim: int
    trust_remote_code: bool  # model có code riêng trong repo (khóa theo revision)
    query_prefix: str  # tiền tố câu hỏi mà model yêu cầu, "" nếu không cần
    passage_prefix: str  # tiền tố đoạn tài liệu, "" nếu không cần
    chunk_size: int
    chunk_overlap_sentences: int
    bm25_k1: float
    bm25_b: float


@dataclass(frozen=True)
class RerankerSettings:
    """Xếp các đoạn theo điểm Jev của bước đánh giá ngữ cảnh."""
    enabled: bool
    candidates: int
    top_n: int


@dataclass(frozen=True)
class RetrievalSettings:
    top_k: int
    prefetch_limit: int
    detect_top_k: int
    max_detected_drugs: int
    min_drug_name_length: int
    prepend_overview: bool
    reranker: RerankerSettings


@dataclass(frozen=True)
class QueryRewriteSettings:
    enabled: bool
    model: str | None
    prompt_file: str


@dataclass(frozen=True)
class RouterSettings:
    """Semantic router (Jev qua OpenRouter) đứng trước truy xuất."""
    enabled: bool
    url: str
    model: str
    unsafe_threshold: float  # xác suất `unsafe` từ mức này trở lên thì chặn
    in_scope_threshold: float  # xác suất `in_scope` từ mức này trở xuống thì từ chối
    history_turns: int  # số lượt hỏi đáp gần nhất gửi kèm
    answer_max_chars: int  # câu trả lời cũ cắt còn chừng này ký tự
    timeout_s: float
    questions_file: str


@dataclass(frozen=True)
class ContextGradeSettings:
    """Đánh giá ngữ cảnh bằng Jev (qua OpenRouter) sau truy xuất."""
    enabled: bool  # bật thì loại đoạn dưới min_score và từ chối khi không còn đoạn nào
    url: str
    model: str
    min_score: float  # điểm 0-4; đoạn dưới mức này bị loại
    timeout_s: float
    question_file: str


@dataclass(frozen=True)
class GenerationSettings:
    model: str
    temperature: float
    max_tokens: int | None
    max_tool_calls: int
    history_max_chars: int
    enabled_tools: tuple[str, ...]


@dataclass(frozen=True)
class PromptSettings:
    dir: str
    system_prompt_file: str
    tool_descriptions_file: str


@dataclass(frozen=True)
class EvaluationSettings:
    judge_model: str
    judge_temperature: float
    dataset: str
    holdout_dataset: str
    metrics: dict[str, float]  # tên metric -> trọng số xếp hạng
    cache_dir: str
    consistency_runs: int  # số lần chạy mỗi câu để đo Consistency; <= 1 là tắt
    consistency_subset_size: int  # số câu trong tập con đo Consistency


@dataclass(frozen=True)
class Settings:
    index: IndexSettings
    retrieval: RetrievalSettings
    query_rewrite: QueryRewriteSettings
    router: RouterSettings
    context_grade: ContextGradeSettings
    generation: GenerationSettings
    prompts: PromptSettings
    evaluation: EvaluationSettings
    app_env: str
    index_profile: str | None  # tên profile chỉ mục đang dùng (env INDEX_PROFILE), None = base.yaml
    env_overrides: tuple[str, ...]  # các khóa YAML bị biến môi trường ghi đè
