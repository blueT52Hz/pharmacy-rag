# Stack eval và fixture (PHA-80)

Môi trường eval tách riêng, dữ liệu biết trước, chạy lại cho ra cùng kết quả.
Thiết kế: `docs/superpowers/specs/2026-12-07-pha-80-eval-fixture-stack-design.md` (workspace gốc).

Gồm: Postgres riêng, backend (image `pharmacy-backend:latest` có sẵn), Qdrant riêng. Không có MinIO, OCR, RAG.
Cổng (chỉ `127.0.0.1`): Postgres 5543, backend 3890, Qdrant 6433.

## Chuẩn bị

1. Copy `.env.example` thành `.env`, điền secret và thông số SSH export.
2. Build image backend ở repo backend: `docker build -t pharmacy-backend:latest ../pharmacy-management-system-backend` (nhánh có migration cùng head với `export-meta.json`).
3. Docker Desktop đang chạy.
4. Python venv cho bước embed (torch bản CPU trước để khỏi kéo CUDA):
   `python -m venv .venv`, `.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu`, `.venv\Scripts\python.exe -m pip install -r requirements.txt`.

## Lần đầu (tạo `fixture-v1`)

Chạy từ gốc repo `pharmacy-rag`:

0. `python -m evaluation.stack.eval_stack_cli prepare-leaflets --csv <hdsd_593_thuoc_machine_raw.csv>` - offline: tách mục tờ HDSD (cần repo `pharmacy-ocr` cạnh `pharmacy-rag`), ghi `fixture-v1/leaflet-source/leaflets.jsonl.gz`. Production không có tờ HDSD nên nguồn này dùng tạm.
1. `python -m evaluation.stack.eval_stack_cli export-production --yes` - chỉ `SELECT` trên DB production qua SSH, ghi `fixture-v1/data/*.csv.gz`.
2. Viết `fixture-v1/handwritten.sql` (chi nhánh, sản phẩm, tồn kho, tài khoản eval).
3. `python -m evaluation.stack.eval_stack_cli init --no-corpus`
4. `python -m evaluation.stack.eval_stack_cli snapshot-corpus` - dựng corpus từ DB fixture.
5. `python -m evaluation.stack.eval_stack_cli write-manifest`
6. `python -m evaluation.stack.eval_stack_cli init` - nạp Qdrant, kiểm tra số dòng với manifest.

## Hằng ngày

`python -m evaluation.stack.eval_stack_cli reset` - đưa Postgres và Qdrant về đúng `fixture-v1` trước mỗi lần chạy eval.

`reset` từ chối chạy nếu database mẫu được chụp từ nội dung fixture khác với file hiện tại (mẫu bị đóng dấu bằng sha256 của fixture); khi đó chạy lại `init`. Sửa bất kỳ file nào trong `fixture-v1/` (trừ `manifest.json`) thì chạy lại `write-manifest` rồi `init`.

## Dữ liệu `fixture-v1` và các ca dành cho golden (PHA-81)

Quy mô: 583 thuốc có nội dung tờ HDSD (nguồn tạm: CSV tách mục, không có `han_dung`, 10 dòng bị loại), 8279 tài liệu corpus, 13002 point Qdrant. Tài khoản eval: `EVAL_USERNAME` trong `.env`, vai trò PHARMACY_MANAGER, chi nhánh EVAL01.

Lớp viết tay (`fixture-v1/handwritten.sql`) gồm 2 chi nhánh `EVAL01`, `EVAL02` và 21 sản phẩm mã `EVP-001` đến `EVP-021`. Tồn kho cố định, hạn dùng 2030-12-31.

| Ca | Sản phẩm (mã) | Tồn kho |
|---|---|---|
| Thuốc thông thường, có hàng ở EVAL01 | Hapacol 250 Granule (001), Lorytec 10 (002), Acetylcysteine 200mg (003), Hasan-C 500 (004), Clorpheniramin 4mg (005), Vidirex (006), Omeprazol 20mg (007), Sotstop (008) | EVAL01: 120 / 50 / 500 / 300 / 200 / 80 / 150 / 60 |
| Hết hàng ở EVAL01 | Fexet Tablets 120mg (009), Mebeverine 100 mg (010) | EVAL01: 0. Fexet còn 90 ở EVAL02, Mebeverine không có ở EVAL02 |
| Chỉ có ở EVAL02 | Bromabi Tab (011), Benita Xylo (012) | EVAL02: 70 / 40 |
| Tồn khác nhau giữa hai chi nhánh | Hapacol 250 Granule (001), Aspilets EC (017) | 001: 120 và 200. 017: 110 và 35 |
| Cùng hoạt chất và hàm lượng, khác nhà sản xuất | Glipizid 5 mg (013), Hacutrol 5 (014), Hapizide 5 (015) | EVAL01: 100 / 80 / 60. Hacutrol 5 và Hapizide 5 cùng tập đoàn Hasan-Dermapharm, chỉ khác chuỗi tên nhà sản xuất |
| Thuốc kiểm soát đặc biệt loại 5 | Salbutamol 2mg (020) | EVAL01: 55 |
| Kháng sinh kê đơn | Levorisan 500 (018), Rilipam (021) | EVAL01: 70 / 30 |
| Thuốc kê đơn khác | Plahasan (016), Aspilets EC (017), RIVAHASAN 10 (019) | EVAL01: 90 / 110 / 45 |

Cặp tương tác (nguồn: DDInter, theo số đăng ký thuốc):

| Mức | Cặp |
|---|---|
| Major | Omeprazol 20mg + Plahasan; Sotstop + Aspilets EC; Glipizid 5 mg (hoặc Hacutrol 5, Hapizide 5) + Levorisan 500; RIVAHASAN 10 + Aspilets EC; RIVAHASAN 10 + Sotstop |
| Moderate | Clorpheniramin 4mg + Vidirex; Benita Xylo + Salbutamol 2mg; Aspilets EC + Plahasan |
| Không có tương tác (đã kiểm tra hai chiều) | Hapacol 250 Granule + Levorisan 500; Hapacol 250 Granule + RIVAHASAN 10 |
| Không có ánh xạ DDInter | Mebeverine 100 mg, Bromabi Tab |

Không có ca "sắp hết hạn" vì kết quả phụ thuộc ngày chạy. Danh sách chọn thuốc và lý do: `plans/reports/analyst-261207-0700-fixture-drug-picks.md` (workspace gốc).

## Golden dataset đã đóng băng (PHA-81)

Bộ `golden-v1` ghim `fixture-v1`, nằm trong `evaluation/datasets/`:

| File | Nội dung |
|---|---|
| `golden-v1.json` | 100 câu (g001-g100), schema `Golden` của DeepEval |
| `holdout-v1.json` | 20 câu (h001-h020), không chung thuốc/ca với golden |
| `golden-v1.manifest.json` | sha256 hai file, fixture fingerprint, số câu theo nhóm |

Nạp qua `evaluation.golden_dataset.load_dataset` (kiểm sha256 và fixture). Cách sinh, duyệt, đóng băng: `evaluation/golden/README.md`.

## Runner eval (PHA-82)

Runner (`evaluation/eval_runner.py`) chạy từng golden qua vòng agent đủ 4 tool, in-process, trên backend + Qdrant của stack này. Nó đọc `evaluation/stack/.env`: `EVAL_BACKEND_PORT`, `EVAL_USERNAME`, `EVAL_PASSWORD`, `JWT_ACCESS_SECRET`, `RAG_INTERNAL_KEY`. Đăng nhập một lần, rồi tự ký vé tool cho từng câu (`evaluation/tool_ticket.py`). Mỗi câu thu: `actual_output`, `retrieval_context`, `tools_called` (tên + tham số + ok/lỗi), `usage`, latency, `error`.

`run_eval`, `experiments.sweep` và `experiments.run_experiment` đều cần stack eval đã chạy (`run_eval` tự gọi `apply_rag_env` và đăng nhập backend eval).

Chạy thử vài câu (cần stack đã `reset`; tốn một ít tiền LLM; dùng Python của `.venv`; không chấm judge):

`.venv\Scripts\python.exe -m evaluation.smoke_run --ids g083,g084,g096,g097,g001`

Kết quả ghi ở `evaluation/.cache/smoke-run.json` (gitignore). Id là id trong `golden-v1.json` (g083 = tồn kho qua `tim_san_pham`, g084 = `/ton-kho` có mention, g096 = tương tác qua tên thuốc, g097 = `/tuong-tac` có giỏ hàng, g001 = tra cứu kiến thức).

## Chấm điểm bằng bộ metric DeepEval (PHA-83)

Judge khai báo ở `evaluation.judge_model` trong YAML (đang `google/gemini-3.1-flash-lite`); `run_eval`/`smoke_run --score` từ chối chạy nếu trùng `generation.model`. Mỗi câu chỉ chấm bằng metric hợp loại câu: kiến thức (Answer Relevancy, Faithfulness, Contextual Precision/Recall/Relevancy, Hallucination), liều (thêm `dose_unit`), ngoài dữ liệu (`refusal_correct`), tool (Tool/Argument Correctness, Task Completion, `tool_result_handling`) cộng `tool_sequence`, `unnecessary_tool_calls`, `strict_args_match` tính bằng code và `key_facts_coverage`. Lỗi judge được cô lập theo (câu, metric) và đếm ở `judge_errors`; điểm judge lỗi không vào cache.

Kết quả `run_eval` có thêm: `metrics_by_item`, `metrics_summary` (`by_metric`, `by_type`, mỗi ô có `mean`, `n`, `judge_errors`), `nonfunctional` (latency p50/p95, token, cost, error rate) và `consistency` (cấu hình `evaluation.consistency_runs`/`consistency_subset_size`; `consistency_runs: 1` là tắt; CLI `--consistency-runs N` ghi đè, `--no-deep` bỏ cả bộ metric và Consistency). `experiments.sweep` luôn chạy với `deep=False` (chỉ đường chấm cũ). Điểm key_facts được cache theo từng câu; điểm judge lỗi không vào cache.

Chấm thử vài câu (cần stack đã `reset`, tốn tiền judge):

`.venv\Scripts\python.exe -m evaluation.smoke_run --ids g083,g084,g096,g097,g001,g025,g071 --score [--consistency-runs 2]`

## Ghi kết quả vào MLflow (PHA-84)

`run_eval` ghi mỗi lượt thành một MLflow run khi có `MLFLOW_TRACKING_URI` (xem mục "MLflow cho eval" trong `README.md`). Kết quả có thêm khóa `mlflow` (`status`: `uploaded`, `partial`, `spooled` hoặc `disabled`). Khóa metric dùng `/` để UI gom nhóm: `metric/<tên>`, `metric_n/<tên>`, `metric_judge_errors/<tên>`, `type/<loại>/<tên>`, `nonfunc/<tên>`, `consistency/<tên>`, `golden/<tên>`, `legacy/<framework>/<metric>`, `passed`, `failures_count`. Mỗi câu một trace (span gốc `eval_item`, các lời gọi LLM của chatbot bên trong; lời gọi judge không trace). `items.json` giữ nguyên lý do judge của từng metric từng câu.

Đẩy lại khi server về lại: `.venv\Scripts\python.exe -m evaluation.mlflow_replay`.

## Quy tắc phiên bản

Đổi bất kỳ phần nào (dữ liệu, lớp viết tay, corpus) thì tạo `fixture-v2/` và nâng golden theo (cặp `golden-vN` với `fixture-vN`).
