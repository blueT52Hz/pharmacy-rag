# Chunking Comparison Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (or superpowers:subagent-driven-development) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Công cụ đo và so sánh các cách cắt đoạn tờ HDSD (`hdsd_goc`), ra bảng điểm, biểu đồ và báo cáo.

**Architecture:** Gói `experiments/chunking/` trong `pharmacy-rag`. Dùng lại `chunk_document`, `TextEmbedder`, `encode_document`, `HybridRetriever` của repo; Qdrant chạy trong bộ nhớ (`QdrantClient(":memory:")`), không cần Docker, không đụng collection thật.

**Tech Stack:** Python trong `.venv` của repo, sentence-transformers, qdrant-client 1.20.0, numpy, matplotlib (cài thêm).

**Spec:** `experiments/chunking/chunking-comparison-design.md`

## Global Constraints

- Issue PHA-112. Trước Task 1: tạo nhánh `feat/pha-112-chunking-comparison` từ `develop` của `pharmacy-rag` (theo `docs/linear-issue-workflow.md`). Cây làm việc đang có thay đổi dở thì hỏi user trước.
- Mọi đường dẫn dưới đây tính từ gốc repo `pharmacy-rag`. Lệnh Python: `.venv\Scripts\python.exe -m experiments.chunking.<module>`.
- Không viết test, không chạy lint/typecheck (quy ước dự án, thay cho TDD). Kiểm bằng cách chạy chính công cụ.
- Không commit, không push khi chưa được user đồng ý.
- Lệnh shell chỉ chạy qua subagent.
- Không sửa code trong `rag/`. Không ghi gì lên server production, MinIO chỉ đọc.
- Model `Dqdung205/medical_vietnamese_embedding` revision `b6b9d6ff9b2f2c7e910c352df19f0e6c9c0834de`, BM25 k1 1.2 / b 0.75, RRF, prefetch 30 (đã nằm trong `configs/base.yaml`, đối chiếu trước khi chạy).
- Cỡ mẫu 100 tờ, chạy thử 20; seed 42. Câu hỏi 70 `select` / 30 `holdout`.
- Ngân sách chính 5000 ký tự, phụ 3000. Lặp 1 câu. Cắt theo ý nghĩa: phân vị 10, tối đa 800.
- Dùng gạch ngang `-`, không dùng en/em dash.

## Review Focus

1. Dòng liệt kê đánh số ("1. Uống sau khi ăn.") bị nhận nhầm là tiêu đề mục: không được coi là tiêu đề.
2. Tờ không nhận được tiêu đề nào: vẫn cắt theo độ dài, không mất chữ.
3. Câu trích khác khoảng trắng, xuống dòng hoặc dạng Unicode (NFC/NFD) so với đoạn: vẫn tính đúng.
4. Câu dài hơn giới hạn, dòng bảng dài hơn giới hạn: được cắt nhỏ, không lặp vô hạn, không đoạn nào rỗng.
5. Câu hỏi có câu trích không nằm trong tờ: báo lỗi và dừng, không âm thầm tính là trượt.

## File Structure

```
experiments/chunking/
  __init__.py
  requirements.txt                  matplotlib
  prepare_sample_docs.py            kiểm file corpus, lọc hdsd_goc, lấy mẫu
  leaflet_section_splitter.py       nhận tiêu đề mục, thống kê
  structure_preserving_packer.py    cắt giữ bảng và gạch đầu dòng
  chunking_strategies.py            Variant, Chunk, 3 chiến lược
  question_set.py                   đọc, kiểm, xuất bản duyệt
  retrieval_scorer.py               dựng chỉ mục trong bộ nhớ, tính metric
  run_comparison.py                 CLI chạy các vòng
  render_report_assets.py           bảng markdown, biểu đồ PNG
  .cache/                           file corpus tải về (đã gitignore)
  data/sample-docs.jsonl, data/questions.jsonl
  results/
  chunking-comparison-report.md
```

---

### Task 1: Lấy dữ liệu và chọn mẫu

**Files:**
- Create: `experiments/chunking/__init__.py`, `experiments/chunking/prepare_sample_docs.py`

**Interfaces:**
- Consumes: `rag.corpus.corpus_export_file.verify_export_file(gz_path, export_json)`, `iter_documents(gz_path)`.
- Produces: `data/sample-docs.jsonl` (mỗi dòng là nguyên document corpus: `docId`, `section`, `text`, `metadata`); `load_sample(limit: int | None = None) -> list[dict]`; `drug_id_of(doc: dict) -> str` = `doc["docId"].split(":")[1]`.

- [ ] **Step 1: Tải corpus mới nhất từ production (chỉ đọc)** - subagent dùng SSH theo ghi nhớ "Pharmacy VPS access": lấy `corpus/latest-export.json` và `corpus/<version>/documents.jsonl.gz` từ MinIO trên VPS, copy về `experiments/chunking/.cache/`. Không in credential ra log, xóa file tạm trên VPS sau khi copy.
- [ ] **Step 2: Viết `prepare_sample_docs.py`** - gọi `verify_export_file`; giữ document có `section == "hdsd_goc"`; thân bài = text bỏ dòng đầu; loại thân < 1500 ký tự hoặc tỉ lệ chữ cái trên ký tự không phải khoảng trắng < 0.6; sắp theo `docId`, `random.Random(42).sample` lấy 100 (ít hơn thì lấy hết); ghi file. In: tổng số `hdsd_goc`, số bị loại, số được chọn. 20 tờ chạy thử = 20 dòng đầu.
- [ ] **Step 3: Chạy** `-m experiments.chunking.prepare_sample_docs`. Đạt khi không báo lệch sha256/số dòng và in số tờ chọn. Báo user ba con số này.

### Task 2: Nhận tiêu đề mục

**Files:**
- Create: `experiments/chunking/leaflet_section_splitter.py`

**Interfaces:**
- Produces: `split_sections(body: str) -> list[tuple[str, str]]` (tên mục, nội dung gồm cả dòng tiêu đề; phần trước tiêu đề đầu có tên `""`).

- [ ] **Step 1: Viết `split_sections`** - một dòng là tiêu đề khi (sau khi bỏ `|`, `'` hai đầu):
  - khớp `^\d{1,2}[.)]\s+[^\d]`, dài < 100, không kết thúc bằng `.` hay `;`; hoặc
  - dài <= 60 và bắt đầu bằng một tên mục quen thuộc, theo sau là hết dòng hoặc `:`. Danh sách: chỉ định, chống chỉ định, liều dùng, liều lượng, cách dùng, thận trọng, cảnh báo, tương tác, tác dụng không mong muốn, tác dụng phụ, quá liều, bảo quản, hạn dùng, thành phần, dạng bào chế, quy cách, dược lực học, dược động học, phụ nữ có thai, lái xe.
- [ ] **Step 2: Thêm `main()`** in: tỉ lệ tờ có >= 3 tiêu đề, 20 tiêu đề hay gặp nhất, tiêu đề của 3 tờ ngẫu nhiên.
- [ ] **Step 3: Chạy và chỉnh quy tắc theo dữ liệu thật** cho tới khi tiêu đề của 3 tờ đối chiếu bằng mắt là đúng. Báo user tỉ lệ. Quy tắc khóa lại từ đây, trước khi chấm điểm.

### Task 3: Các chiến lược cắt đoạn

**Files:**
- Create: `experiments/chunking/chunking_strategies.py`, `experiments/chunking/structure_preserving_packer.py`

**Interfaces:**
- Consumes: `split_sections`; `rag.corpus.corpus_chunker.chunk_document(doc_id, text, size)` và `_split_sentences(body, size)`; `TextEmbedder.embed_passages`.
- Produces:

```python
@dataclass(frozen=True)
class Variant:
    name: str
    strategy: str              # "current" | "section" | "semantic"
    size: int = 800
    header: str = "production" # "production" | "none" | "with_section"
    keep_structure: bool = False

@dataclass(frozen=True)
class Chunk:
    doc_id: str
    drug_id: str
    chunk_index: int
    text: str                  # đã gồm tiêu đề đầu đoạn

def make_chunks(doc: dict, variant: Variant, embedder: TextEmbedder) -> list[Chunk]
def pack_with_structure(body: str, size: int) -> list[str]
```

- [ ] **Step 1: Viết `pack_with_structure`** - chuyển logic `split_units` (mode `list_item_and_table_row`) và `pack_units` cùng đoạn lặp tiêu đề bảng trong `index-profiles/chunk_preview.py` (thư mục tham khảo, ngoài repo) sang đây, lặp 1 câu.
- [ ] **Step 2: Viết `make_chunks`** theo bảng dưới. `header` = dòng đầu của `doc["text"]`. Mỗi "khối" được đóng gói bằng `chunk_document(doc_id, f"{header}\n{khối}", size)`, hoặc `pack_with_structure` khi `keep_structure`.
  - `current`: một khối = toàn bộ thân (với `size=800`, `keep_structure=False` chính là code chatbot).
  - `section`: mỗi mục của `split_sections` là một khối.
  - `semantic`: tách câu bằng `_split_sentences`, embed từng câu, độ giống = tích vô hướng hai câu liền nhau, cắt khối tại chỗ `<= numpy.percentile(sims, 10)`; tờ chỉ có 1 câu thì một khối.
  - `header="none"`: bỏ dòng tiêu đề khỏi text đoạn. `"with_section"`: thay `Mục: HDSD gốc` bằng `Mục: <tên mục>`, mục không tên giữ nguyên; chỉ cho `section`, chiến lược khác báo `ValueError`.
- [ ] **Step 3: Chạy thử trên 3 tờ** bằng đoạn lệnh ngắn: với mỗi chiến lược in số đoạn và 2 đoạn đầu. Đạt khi không đoạn rỗng, `current` ra đúng kết quả của `chunk_document`, và mọi dòng của thân bài đều xuất hiện trong ít nhất một đoạn (trừ khoảng trắng và điểm cắt câu dài).

### Task 4: Bộ chấm và CLI, chạy thử 20 tờ

**Files:**
- Create: `experiments/chunking/question_set.py`, `retrieval_scorer.py`, `run_comparison.py`

**Interfaces:**
- Consumes: `make_chunks`, `Variant`, `load_sample`; `QdrantCorpusStore.create_collection/upsert`, `EncodedChunk`, `encode_document`, `document_length`, `to_point_id`, `HybridRetriever.search`, `rag.config.QDRANT_ALIAS`, `rag.settings.settings_loader.get_settings().retrieval`.
- Produces:
  - `question_set.load_questions(path, docs, split: str) -> list[dict]` với khóa `id, split, type, question, drug_id, doc_id, quote`; câu trích không có trong tờ thì `ValueError` kèm id.
  - `question_set.normalize(text: str) -> str` = NFC rồi `" ".join(text.split())`.
  - `retrieval_scorer.evaluate(variant, docs, questions, embedder) -> dict` với khóa `variant, questions, hit_5000, hit_3000, hit_at_6, mrr, top6_chars, chunks, truncated_ratio, prep_seconds, hit_ids`.

- [ ] **Step 1: Viết `question_set.py`** theo giao diện trên.
- [ ] **Step 2: Viết `retrieval_scorer.py`**
  - Collection trong bộ nhớ đặt tên `QDRANT_ALIAS` để `HybridRetriever` dùng nguyên; payload gồm các khóa mà `to_chunk` đọc, cộng `drug_id`. `avg_len` tính trên chính các đoạn của variant. `point_id = to_point_id(f"{doc_id}:{chunk_index}")`.
  - `search(question, limit=30)`, không lọc.
  - Đúng: `chunk.drug_id == q["drug_id"] and normalize(q["quote"]) in normalize(chunk.text)`.
  - `hit_N`: lấy đoạn theo hạng, dừng trước đoạn làm tổng `len(text)` vượt N. `mrr`: trên 30 đoạn trả về.
  - `truncated_ratio`: số đoạn có số token > `embedder.model.max_seq_length`. `prep_seconds`: cắt + embed.
- [ ] **Step 3: Viết `run_comparison.py`**
  - Tham số: `--round 1|2`, `--split select|holdout`, `--limit N`, `--no-score`, `--base <tên>`, `--header`, `--keep-structure`, `--only <tên,...>`.
  - Vòng 1: `current` (strategy current), `section-400`, `section-800`, `section-1200`, `semantic`.
  - Vòng 2 (cần `--base`): base, `<base>+no-header`, `<base>+section-header` (chỉ khi base là section), `<base>+structure`. Có `--header`/`--keep-structure` thì chạy một biến thể ghép.
  - Ghi `results/round<R>-<split>.json` (list các dict của `evaluate`, ghép theo `variant` nếu file đã có). `--no-score` chỉ cắt, embed, in số đoạn và thời gian.
- [ ] **Step 4: Chạy thử** `--round 1 --limit 20 --no-score`. Đạt khi cả 5 cách chạy xong. Báo user thời gian từng cách và ước tính cho 100 tờ. **Nếu quá lâu, dừng lại hỏi user.**

### Task 5: Bộ 100 câu hỏi (cần user duyệt)

**Files:**
- Create: `experiments/chunking/data/questions.jsonl`, `data/questions-review.md`

**Interfaces:**
- Consumes: `load_sample`, `load_questions`.
- Produces: 100 câu đúng định dạng của Task 4, 70 `select` / 30 `holdout`.

- [ ] **Step 1: Soạn nháp** - mỗi tờ tối đa 1 câu; loại: chỉ định, liều dùng, chống chỉ định, tác dụng phụ, tương tác, bảo quản, thông tin trong bảng; câu hỏi nêu tên thuốc, viết như người dùng hỏi, không chép lại câu trích; `quote` nguyên văn 1-2 câu, dài 30-250 ký tự. Soạn từ nội dung tờ, không nhìn kết quả cắt đoạn. Chia 70/30 theo từng loại.
- [ ] **Step 2: Chạy `load_questions` cho cả hai tập.** Đạt khi không lỗi.
- [ ] **Step 3: Xuất `questions-review.md`** (bảng: id, loại, thuốc, câu hỏi, câu trích) và **dừng để user duyệt** (trong chat theo từng đợt nếu user không muốn mở file). Sửa theo góp ý, sau đó khóa.

### Task 6: Chạy các vòng

**Files:**
- Create: `experiments/chunking/results/*.json`

- [ ] **Step 1:** `--round 1 --split select`.
- [ ] **Step 2:** Chọn base: `hit_5000` cao nhất; cách đứng nhì kém không quá 2 câu thì mang cả hai. Hòa thì ưu tiên `current`, rồi `section`, rồi `semantic`.
- [ ] **Step 3:** `--round 2 --split select --base <tên>` cho mỗi base. Hai lựa chọn trở lên cùng tốt hơn base thì chạy thêm biến thể ghép.
- [ ] **Step 4:** Chọn cách thắng theo cùng luật. Chạy `--split holdout --only <2 cách đứng đầu>,current` một lần duy nhất, không chỉnh gì sau đó.
- [ ] **Step 5:** Báo user bảng điểm từng vòng ngay sau khi có.

### Task 7: Bảng, biểu đồ, báo cáo

**Files:**
- Create: `experiments/chunking/requirements.txt`, `render_report_assets.py`, `chunking-comparison-report.md`, `results/*.png`

**Interfaces:**
- Consumes: các file `results/round<R>-<split>.json`.

- [ ] **Step 1:** `requirements.txt` ghi `matplotlib`; cài vào `.venv`.
- [ ] **Step 2:** Viết `render_report_assets.py` - mỗi file kết quả ra một bảng markdown (`results/<tên>.md`) và một biểu đồ cột ngang PNG của `hit_5000`, sắp giảm dần, cách `current` và cách đứng đầu tô màu khác, nhãn "x/N".
- [ ] **Step 3:** Chạy, mở PNG kiểm chữ không đè, nhãn đúng số trong JSON.
- [ ] **Step 4:** Viết báo cáo (tiếng Việt, ngắn): mục đích và cách làm; 3 chiến lược có ví dụ; bảng và biểu đồ vòng 1, vòng 2, kiểm tra cuối; 2-3 câu cách thắng tìm được mà `current` trượt và ngược lại (từ `hit_ids`); lý do chọn, ghi "tốt hơn rõ ràng" nếu hơn `current` >= 3/30, ngược lại "chưa khác biệt rõ"; giới hạn (chỉ đo bước tìm kiếm, 100 tờ HDSD, câu hỏi do AI soạn, chưa thử trong chatbot, không thử lặp 0/2 câu và gộp mục ngắn).
- [ ] **Step 5:** Đối chiếu mọi con số trong báo cáo với JSON. Báo user, hỏi có commit không.
