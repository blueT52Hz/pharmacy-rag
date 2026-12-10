# Pharmacy RAG - chatbot hỏi đáp thuốc

Trả lời tiếng Việt dựa trên corpus dựng từ CSDL của backend: thuốc DQG (bổ sung từ tờ HDSD) và tương tác DDInter (thuốc - thuốc, thuốc - bệnh, thuốc - thức ăn).

```
backend export -> MinIO pharmacy-rag/corpus/<version>/ -> job reindex -> Qdrant (alias drug_corpus)
câu hỏi -> nhận diện thuốc -> hybrid search (dense + BM25, RRF) -> LLM (OpenRouter) -> SSE
```

- **Embedding:** `Dqdung205/medical_vietnamese_embedding` (768 chiều, nền gte-multilingual-base), khoá theo revision, chạy local. Model chạy code riêng trong repo của nó (`trust_remote_code`) nên `transformers` và `sentence-transformers` được khoá phiên bản. Model card chưa khai báo giấy phép. Cấu hình e5-small cũ: `configs/index-profiles/e5-small-baseline.yaml`.
- **Kho vector:** Qdrant; point `corpus_meta` ghi model, tham số và phiên bản đang phục vụ.
- **Phiên bản corpus:** `YYYYMMDD-HHmmss` (giờ Việt Nam), do backend cấp khi export.
- **Cấu trúc `rag/`:** `settings/` (nạp YAML, prompt), `retrieval/` (hybrid search, rerank, pipeline), `chat/` (vòng gọi tool, LLM, SSE), `corpus/` (chunk, kho Qdrant/MinIO), `reindex/` (job reindex, build offline, nạp vector), cùng `config.py` (biến môi trường) và `tools/`.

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
- `POST /chat` (SSE): `status`, `tool-start`, `tool-result`, `sources`, `delta`, `done`, `error`.
  - Body: `question`, `history`, `topK`, `context {mentions, earlierMentions, cart, customer, customerDenied}`, `command`, `toolTicket`.
    - `cart[]` có `forWhom` (nhãn "Mua cho", null = chưa gán).
    - `customer` chỉ có `code` (mã khách); tên, SĐT, id khách không sang RAG. `customerDenied = true` khi người hỏi không được xem hồ sơ khách đã @.
  - AI tự gọi công cụ (tối đa 4 lần mỗi lượt): `tim_kien_thuoc` tìm tại chỗ; `tim_san_pham`, `xem_ton_kho`, `kiem_tra_tuong_tac`, `xem_ho_so_khach` gọi ngược backend ở `BACKEND_INTERNAL_URL` bằng `X-Internal-Key` + `toolTicket`. Thiếu một trong hai thì các công cụ này báo lỗi, câu trả lời vẫn hoàn tất.
  - `xem_ho_so_khach` không có tham số và chỉ được đưa cho model khi `context.customer` có giá trị; khách nằm trong vé công cụ do backend ký.
  - `sources[].snippet` là nguyên văn đoạn LLM đã đọc, kèm `contentHash`, `corpusVersion`, `docType`.
  - `done` có `corpusVersion` và `usage`.
  - Corpus chưa build lần đầu: `tim_kien_thuoc` báo "Kho kiến thức chưa sẵn sàng", các công cụ khác vẫn dùng được.
- `POST /admin/reindex {version, full}` trả 202; `GET /admin/reindex/status`. Cùng khoá `X-Internal-Key`.

## 3. Index corpus

Bình thường backend tự gửi tín hiệu sau mỗi lần export. Chạy tay:

| Lệnh | Việc |
|---|---|
| `python -m rag.reindex.reindex_job --latest` | Cập nhật từng phần theo bản export mới nhất |
| `python -m rag.reindex.reindex_job --version <V> --full` | Build lại toàn bộ trên máy này (CPU, mất nhiều giờ) |
| `python -m rag.reindex.offline_build --input documents.jsonl.gz --export-json export.json --device cuda` | Build vector ở máy khác (Colab GPU), ra `vectors-<V>.tar.gz` |
| `python -m rag.reindex.import_vectors --file vectors-<V>.tar.gz` | Nạp file trên vào Qdrant; từ chối khi lệch export, cấu hình hoặc vector |
| `python -m rag.tools.rebuild_snapshot --version <V> --out snapshot.jsonl.gz` | Tái tạo nội dung Qdrant ở phiên bản V |

- Mã thoát của job: 0 thành công, 1 lỗi, 2 đang có job khác.
- Đổi model, revision hoặc `CHUNK_SIZE` thì lần reindex kế tiếp tự build lại toàn bộ. Trong lúc đó câu hỏi được embed bằng model mới trên chỉ mục cũ, nên đổi model hãy dùng đường Colab rồi mới đổi image.
- Notebook: `colab-offline-build.ipynb`.

## Cấu hình YAML và đánh giá

- Tham số chất lượng nằm trong `configs/`: `base.yaml` (mặc định) gộp với `development.yaml` hoặc `production.yaml` theo biến `APP_ENV` (mặc định `production`), rồi tới file experiment nếu có. Tham số chỉ mục (`index`) cố định trong `base.yaml`, experiment chứa khóa `index` sẽ báo lỗi. Khóa sai chính tả cũng báo lỗi nêu đường dẫn khóa.
- Prompt nằm ở `prompts/` (`system_prompt.txt`, `tool_descriptions.yaml`, `query_rewrite.txt`), đường dẫn khai báo trong nhóm `prompts` của YAML.
- Ưu tiên: ở production, env cũ (`TOP_K`, `LLM_MODEL`, `LLM_TEMPERATURE`, `PREFETCH_LIMIT`, `DETECT_TOP_K`, `MAX_DETECTED_DRUGS`) ghi đè YAML. Khi chạy với file experiment, experiment thắng env cho các khóa này. Env của khóa `index` luôn áp dụng.
- Đổi cả bộ tham số chỉ mục: đặt `INDEX_PROFILE=<tên>` để nhóm `index` được thay bằng `configs/index-profiles/<tên>.yaml` (phải ghi đủ mọi khóa). `INDEX_PROFILE=e5-small-baseline` dùng cho eval baseline và để quay lui. Đổi profile thì vector đang phục vụ không còn khớp: phải import bundle dựng đúng profile đó.
- Chạy một experiment: `python -m experiments.run_experiment configs/experiments/exp_002.yaml` (kết quả ở `experiments/results/<name>.json`). Quét lưới: `python -m experiments.sweep experiments/sweep-grid-example.yaml`. Đánh giá trực tiếp: `python -m evaluation.run_eval --config <yaml>`.
- `APP_ENV` phải là `development` hoặc `production` (không đặt = `production`); khóa gốc lạ trong `configs/*.yaml` là lỗi. Mã thoát của `run_experiment`/`run_eval`: 0 đạt ngưỡng, 1 không đạt ngưỡng, 2 không có dữ liệu. Cờ `--dataset <file>` có ở cả hai lệnh (và `sweep`); `--framework deepeval|none` và `--metric-mode measure|evaluate` (chấm tuần tự hay song song qua `deepeval.evaluate()`) chỉ có ở `run_eval`.
- Cài thêm thư viện đánh giá bằng `pip install -r requirements-eval.txt` (deepeval, mlflow-skinny; không có trong image Docker).
- Hiện chưa có bộ dữ liệu vàng (`evaluation/datasets/`) và khung đánh giá chưa được chạy lần nào. Dataset rỗng hoặc không có câu `answerable: true` thì lệnh thoát mã 2 với thông báo rõ.

## Semantic router

Router hỏi Jev (`typesafe/jev-1.14` qua OpenRouter) hai câu có/không trước khi truy xuất: câu không an toàn bị chặn, câu ngoài phạm vi bị từ chối. Bật bằng `router.enabled: true` trong YAML, ngưỡng ở nhóm `router`, nội dung hai câu ở `prompts/router_questions.yaml`. Router lỗi thì câu vẫn đi tiếp.

Đo trước khi bật (gọi API thật, tốn phí): `python -m evaluation.router_eval`.

## Chọn ngữ cảnh (Jev)

Sau khi truy xuất (và chèn đoạn tổng quan), Jev chấm từng đoạn theo thang 0-4. Có hai công tắc độc lập, mặc định đều tắt; tắt cả hai thì không gọi Jev.

- `context_grade.enabled`: bật thì loại đoạn dưới `context_grade.min_score`; không còn đoạn nào và lượt đó chỉ tra kiến thức thì chatbot trả câu từ chối cố định. Đang tắt vì corpus còn thiếu tờ HDSD.
- `retrieval.reranker.enabled`: bật thì lấy `candidates` đoạn, xếp theo điểm Jev, giữ `top_n`; tắt thì giữ thứ tự truy xuất.
- Nội dung thang điểm ở `prompts/context_grade_question.yaml`.
- Đoạn chấm lỗi được giữ lại; Jev sập thì chatbot dùng kết quả truy xuất, không lọc.
- Câu truy vấn và nội dung đoạn corpus được gửi qua OpenRouter (mỗi đoạn một request, tốn phí).

## MLflow cho eval

- MLflow server chạy trên VPS (`https://mlflow.nhathuocso.site`, có xác thực), nhận kết quả eval offline. Khi đặt `RAG_CHAT_TRACE=true` (mặc định tắt), mỗi câu hỏi tới `/chat` còn được ghi thành trace trong experiment `pharmacy-rag-chat`, đã che dữ liệu khách và giữ 30 ngày. Cách dựng, backup, rollback, giới hạn của việc che: `deploy/mlflow/README.md`.
- Biến env cho runner (đặt trong env cục bộ của máy chạy eval, không commit):
  - `MLFLOW_TRACKING_URI=https://mlflow.nhathuocso.site`
  - `MLFLOW_TRACKING_USERNAME` và `MLFLOW_TRACKING_PASSWORD`: tài khoản htpasswd do chủ dự án cấp.
- Artifact đi qua server (`--serve-artifacts`), nên máy chạy eval không cần khóa MinIO.
- Ghi kết quả (PHA-84): có `MLFLOW_TRACKING_URI` (đặt trong `evaluation/stack/.env` hoặc `.env` gốc, hoặc env của shell) thì `run_eval`/`run_experiment` ghi một run vào experiment `pharmacy-rag-eval`, `sweep` ghi một run cha và mỗi cấu hình một run con. Cờ `--no-mlflow` tắt. Client ghim `mlflow-skinny==3.18.0` (cùng bản server).
- Luôn ghi spool local trước: `evaluation/.cache/mlflow-spool/<run_key>/` (`run.json`, `items.json` đủ lý do judge, `report.json`, `traces/`, `state.json`). Không tới được server thì chỉ ghi spool, eval không treo (thoát trong vài giây) và không mất dữ liệu. Khi server về lại: `python -m evaluation.mlflow_replay` (hoặc `--dir <spool>`). Spool không tự xóa; xóa thư mục đã `uploaded` khi không cần nữa.
- Replay khôi phục: params, metrics (mốc thời gian và step gốc), thời gian bắt đầu/kết thúc run, `items.json`, `report.json`, và toàn bộ trace (giữ nguyên `trace_id`). Không khôi phục: trace chưa kịp bắt vì tiến trình chết đột ngột; `mlflow.*` tag gốc của trace (chỉ đặt lại `mlflow.traceName` và `eval.*`); `run_id` trên server là mới; feedback tạo tay trên UI lúc mất mạng. Chi tiết: `docs/superpowers/specs/2026-12-07-pha-84-mlflow-logging-design.md` (§6, workspace gốc).

## Lưu ý

- Luôn nhớ hội thoại: `history` được đưa vào LLM (tối đa 12.000 ký tự, bỏ từ lượt cũ nhất).
- Thông tin chỉ để tham khảo, không thay thế tư vấn của bác sĩ / dược sĩ.
