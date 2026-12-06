"""Wrapper sentence-transformers. Họ model e5 cần tiền tố 'query: ' / 'passage: '."""
import numpy as np
from sentence_transformers import SentenceTransformer

from rag.config import EMBEDDING_MODEL, EMBEDDING_MODEL_REVISION, INDEX_BATCH_SIZE


class TextEmbedder:
    def __init__(
        self, model_name: str = EMBEDDING_MODEL, revision: str = EMBEDDING_MODEL_REVISION, device: str = "cpu"
    ):
        self.model = SentenceTransformer(model_name, revision=revision, device=device)
        self.uses_e5_prefix = "e5" in model_name.lower()

    def _encode(self, texts: list[str], prefix: str, batch_size: int) -> np.ndarray:
        if self.uses_e5_prefix:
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
        return self._encode(texts, "passage: ", batch_size)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text], "query: ", 1)[0].tolist()

    def count_query_tokens(self, text: str) -> int:
        """Số token model thực sự đọc khi embed câu hỏi: gồm tiền tố e5, cắt theo độ dài tối đa."""
        if self.uses_e5_prefix:
            text = f"query: {text}"
        encoded = self.model.tokenizer(text, truncation=True, max_length=self.model.max_seq_length)
        return len(encoded["input_ids"])
