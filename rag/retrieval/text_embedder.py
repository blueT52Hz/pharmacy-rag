"""Wrapper sentence-transformers. Tiền tố câu hỏi/đoạn và trust_remote_code lấy từ cấu hình index."""
import numpy as np
from sentence_transformers import SentenceTransformer

from rag.config import (
    EMBEDDING_MODEL,
    EMBEDDING_MODEL_REVISION,
    EMBEDDING_PASSAGE_PREFIX,
    EMBEDDING_QUERY_PREFIX,
    EMBEDDING_TRUST_REMOTE_CODE,
    INDEX_BATCH_SIZE,
)


class TextEmbedder:
    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
        revision: str = EMBEDDING_MODEL_REVISION,
        device: str = "cpu",
        trust_remote_code: bool = EMBEDDING_TRUST_REMOTE_CODE,
        query_prefix: str = EMBEDDING_QUERY_PREFIX,
        passage_prefix: str = EMBEDDING_PASSAGE_PREFIX,
    ):
        self.model = SentenceTransformer(
            model_name, revision=revision, device=device, trust_remote_code=trust_remote_code
        )
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix

    def _encode(self, texts: list[str], prefix: str, batch_size: int) -> np.ndarray:
        if prefix:
            texts = [f"{prefix}{text}" for text in texts]
        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,  # chuẩn hoá để dùng khoảng cách cosine
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)

    def embed_passages(self, texts: list[str], batch_size: int = INDEX_BATCH_SIZE) -> np.ndarray:
        return self._encode(texts, self.passage_prefix, batch_size)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text], self.query_prefix, 1)[0].tolist()

    def count_query_tokens(self, text: str) -> int:
        """Số token model thực sự đọc khi embed câu hỏi: gồm tiền tố, cắt theo độ dài tối đa."""
        encoded = self.model.tokenizer(
            f"{self.query_prefix}{text}", truncation=True, max_length=self.model.max_seq_length
        )
        return len(encoded["input_ids"])
