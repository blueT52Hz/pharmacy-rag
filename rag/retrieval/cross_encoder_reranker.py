"""Xếp hạng lại các chunk ứng viên bằng cross-encoder (tùy chọn, bật bằng retrieval.reranker.enabled)."""
import logging
import threading

from rag.retrieval.hybrid_retriever import RetrievedChunk

logger = logging.getLogger("pharmacy-rag.reranker")


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None  # tải lười ở lần rerank đầu, không làm chậm khởi động khi chưa dùng
        self._lock = threading.Lock()

    def _get_model(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder

                logger.info("Tải reranker %s", self.model_name)
                self._model = CrossEncoder(self.model_name)
            return self._model

    def rerank(self, question: str, chunks: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
        """Trả tối đa top_n chunk, điểm cross-encoder giảm dần.

        Giữ nguyên các đối tượng RetrievedChunk (chỉ đổi thứ tự): `score` vẫn là điểm RRF gốc,
        không bị thay bằng điểm cross-encoder, và payload không bị sửa.
        """
        if not chunks:
            return []
        scores = self._get_model().predict([(question, chunk.text) for chunk in chunks])
        ranked = sorted(zip(scores, chunks), key=lambda pair: float(pair[0]), reverse=True)
        return [chunk for _, chunk in ranked[:top_n]]
