"""Cấu hình tập trung: model, kho vector, kho corpus, tham số RAG (đọc từ file .env nếu có)."""
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _env(name: str, default: str) -> str:
    """Như os.getenv nhưng coi giá trị rỗng (vd 'TOP_K=') là chưa đặt."""
    return os.getenv(name) or default


# LLM qua OpenRouter (API tương thích OpenAI)
OPENROUTER_API_KEY = _env("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
LLM_MODEL = _env("LLM_MODEL", "deepseek/deepseek-v4-flash")
LLM_TEMPERATURE = float(_env("LLM_TEMPERATURE", "0.2"))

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

# Embedding: khoá theo revision để vector build trên Colab và trên VPS cùng một model.
EMBEDDING_MODEL = _env("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
EMBEDDING_MODEL_REVISION = _env("EMBEDDING_MODEL_REVISION", "614241f622f53c4eeff9890bdc4f31cfecc418b3")
EMBEDDING_DIM = int(_env("EMBEDDING_DIM", "384"))

# Chunking, BM25, truy xuất
CHUNK_SIZE = int(_env("CHUNK_SIZE", "800"))
CHUNK_OVERLAP_SENTENCES = int(_env("CHUNK_OVERLAP_SENTENCES", "1"))
BM25_K1 = float(_env("BM25_K1", "1.2"))
BM25_B = float(_env("BM25_B", "0.75"))
PREFETCH_LIMIT = int(_env("PREFETCH_LIMIT", "30"))
TOP_K = int(_env("TOP_K", "6"))
DETECT_TOP_K = int(_env("DETECT_TOP_K", "10"))
MAX_DETECTED_DRUGS = int(_env("MAX_DETECTED_DRUGS", "3"))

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
MAX_TOOL_CALLS = 4  # mỗi lượt hỏi
HISTORY_MAX_CHARS = 12000  # lịch sử đưa vào LLM, bỏ từ lượt cũ nhất
