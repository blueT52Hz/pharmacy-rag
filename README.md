# Pharmacy RAG - chatbot hỏi đáp thuốc

Trả lời tiếng Việt dựa trên corpus dựng từ CSDL của backend: thuốc DQG (bổ sung từ tờ HDSD) và tương tác DDInter (thuốc - thuốc, thuốc - bệnh, thuốc - thức ăn).

```
backend export -> MinIO pharmacy-rag/corpus/<version>/ -> job reindex -> Qdrant (alias drug_corpus)
câu hỏi -> nhận diện thuốc -> hybrid search (dense + BM25, RRF) -> LLM (OpenRouter) -> SSE
```

- **Embedding:** `intfloat/multilingual-e5-small`, khoá theo revision, chạy local.
- **Kho vector:** Qdrant; point `corpus_meta` ghi model, tham số và phiên bản đang phục vụ.
- **Phiên bản corpus:** `YYYYMMDD-HHmmss` (giờ Việt Nam), do backend cấp khi export.

## 1. Cài đặt

Cần Python 3.11, một Qdrant và một MinIO (hoặc chạy cả hệ thống bằng `projects/docker`).

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env
```

Mở `.env`, điền `OPENROUTER_API_KEY`, `QDRANT_URL` và `S3_*`.

## 2. Chạy API

```
.venv\Scripts\python api.py
```

- Mặc định lắng nghe `127.0.0.1:8790`. BE đặt `RAG_SERVICE_URL=http://127.0.0.1:8790`; `RAG_INTERNAL_KEY` hai bên phải trùng nhau (để trống = không kiểm).
- `GET /info`: số thuốc, số đoạn, `corpusVersion`.
- `POST /chat` (SSE): `status`, `sources`, `delta`, `done`, `error`.
  - `sources[].snippet` là nguyên văn đoạn LLM đã đọc, kèm `contentHash`, `corpusVersion`, `docType`.
  - `done` có `corpusVersion` và `usage`.
  - Corpus chưa build lần đầu: `error` "Kiến thức chatbot đang được xây dựng, vui lòng thử lại sau".
- `POST /admin/reindex {version, full}` trả 202; `GET /admin/reindex/status`. Cùng khoá `X-Internal-Key`.

## 3. Index corpus

Bình thường backend tự gửi tín hiệu sau mỗi lần export. Chạy tay:

| Lệnh | Việc |
|---|---|
| `python -m rag.reindex_job --latest` | Cập nhật từng phần theo bản export mới nhất |
| `python -m rag.reindex_job --version <V> --full` | Build lại toàn bộ trên máy này (CPU, mất nhiều giờ) |
| `python -m rag.offline_build --input documents.jsonl.gz --export-json export.json --device cuda` | Build vector ở máy khác (Colab GPU), ra `vectors-<V>.tar.gz` |
| `python -m rag.import_vectors --file vectors-<V>.tar.gz` | Nạp file trên vào Qdrant; từ chối khi lệch export, cấu hình hoặc vector |
| `python -m rag.tools.rebuild_snapshot --version <V> --out snapshot.jsonl.gz` | Tái tạo nội dung Qdrant ở phiên bản V |

- Mã thoát của job: 0 thành công, 1 lỗi, 2 đang có job khác.
- Đổi model, revision hoặc `CHUNK_SIZE` thì lần reindex kế tiếp tự build lại toàn bộ. Trong lúc đó câu hỏi được embed bằng model mới trên chỉ mục cũ, nên đổi model hãy dùng đường Colab rồi mới đổi image.
- Notebook: `colab-offline-build.ipynb`.

## Lưu ý

- Mỗi câu hỏi xử lý độc lập (không nhớ hội thoại).
- Thông tin chỉ để tham khảo, không thay thế tư vấn của bác sĩ / dược sĩ.
