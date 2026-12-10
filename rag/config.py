"""Cấu hình tập trung: secret, kho vector, kho corpus, vận hành (env/.env) và hằng số chỉ mục (từ YAML)."""
import os
from pathlib import Path

from dotenv import load_dotenv

from rag.settings.settings_loader import get_settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _env(name: str, default: str) -> str:
    """Như os.getenv nhưng coi giá trị rỗng (vd 'TOP_K=') là chưa đặt."""
    return os.getenv(name) or default


# LLM qua OpenRouter (API tương thích OpenAI)
OPENROUTER_API_KEY = _env("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Qdrant: alias trỏ tới collection tài liệu đang phục vụ; collection meta chỉ có một point.
QDRANT_URL = _env("QDRANT_URL", "http://127.0.0.1:6333")
QDRANT_API_KEY = _env("QDRANT_API_KEY", "")
QDRANT_ALIAS = _env("QDRANT_ALIAS", "drug_corpus")
QDRANT_META_COLLECTION = _env("QDRANT_META_COLLECTION", "corpus_meta")

# Kho corpus (MinIO), do backend export
S3_ENDPOINT = _env("S3_ENDPOINT", "")
S3_ACCESS_KEY = _env("S3_ACCESS_KEY", "")
S3_SECRET_KEY = _env("S3_SECRET_KEY", "")
S3_BUCKET = _env("S3_BUCKET", "pharmacy-rag")
S3_REGION = _env("S3_REGION", "us-east-1")

# Tham số chỉ mục lấy từ configs/base.yaml (nhóm index, env cũ vẫn ghi đè trong settings_loader).
# Khoá embedding theo revision để vector build trên Colab và trên VPS cùng một model.
_INDEX = get_settings().index
EMBEDDING_MODEL = _INDEX.embedding_model
EMBEDDING_MODEL_REVISION = _INDEX.embedding_model_revision
EMBEDDING_DIM = _INDEX.embedding_dim
EMBEDDING_TRUST_REMOTE_CODE = _INDEX.trust_remote_code
EMBEDDING_QUERY_PREFIX = _INDEX.query_prefix
EMBEDDING_PASSAGE_PREFIX = _INDEX.passage_prefix
CHUNK_SIZE = _INDEX.chunk_size
CHUNK_OVERLAP_SENTENCES = _INDEX.chunk_overlap_sentences
BM25_K1 = _INDEX.bm25_k1
BM25_B = _INDEX.bm25_b

# Job reindex
INDEX_BATCH_SIZE = int(_env("INDEX_BATCH_SIZE", "64"))
RAG_INDEX_THREADS = int(_env("RAG_INDEX_THREADS", "2"))
RETAIN_RECENT_FULL = int(_env("RETAIN_RECENT_FULL", "10"))
SHRINK_WARN_RATIO = float(_env("SHRINK_WARN_RATIO", "0.2"))
PARITY_SAMPLE = int(_env("PARITY_SAMPLE", "20"))
PARITY_MIN_COSINE = float(_env("PARITY_MIN_COSINE", "0.999"))
WORK_DIR = Path(_env("WORK_DIR", "/tmp/rag-work"))

# API cho BE NestJS gọi (api.py). Rỗng = không kiểm khoá; chỉ nên để rỗng khi server bind 127.0.0.1.
RAG_INTERNAL_KEY = _env("RAG_INTERNAL_KEY", "")
RAG_API_HOST = _env("RAG_API_HOST", "127.0.0.1")
RAG_API_PORT = int(_env("RAG_API_PORT", "8790"))

# Gọi công cụ: địa chỉ nội bộ của BE (không đi qua nginx công khai). Rỗng = công cụ dữ liệu không dùng được.
BACKEND_INTERNAL_URL = _env("BACKEND_INTERNAL_URL", "").rstrip("/")
TOOL_HTTP_TIMEOUT_S = 10

# Ghi trace câu hỏi thật lên MLflow. Cần cờ riêng: `.env` máy dev đã có MLFLOW_TRACKING_URI cho eval.
# Tài khoản (MLFLOW_TRACKING_USERNAME / _PASSWORD) do thư viện mlflow tự đọc từ env.
RAG_CHAT_TRACE = _env("RAG_CHAT_TRACE", "false").lower() == "true"
MLFLOW_TRACKING_URI = _env("MLFLOW_TRACKING_URI", "")
