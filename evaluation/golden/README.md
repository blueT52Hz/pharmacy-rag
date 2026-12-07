# Golden dataset (PHA-81)

Bộ đề + đáp án chuẩn đóng băng cho eval: `golden-v1` (100 câu) + holdout (20 câu), schema `Golden` của DeepEval, ghim `fixture-v1`.
Thiết kế: `docs/superpowers/specs/2026-12-07-pha-81-golden-dataset-design.md` (workspace gốc).

## Chuẩn bị

1. Stack eval đã dựng và vừa `python -m evaluation.stack.eval_stack_cli reset` (Qdrant + Postgres đúng `fixture-v1`).
2. Venv có `requirements-eval.txt` (`deepeval==4.3.7`): `.venv\Scripts\python.exe -m pip install -r requirements-eval.txt`.
3. `OPENROUTER_API_KEY` trong `.env` gốc repo. Model sinh: `synthesizer_model` trong `group_plan.yaml`.

## Các bước (từ gốc repo)

1. `python -m evaluation.golden.golden_cli sample` - lấy chunk theo nhóm, ghi `drafts/contexts.json`.
2. `python -m evaluation.golden.golden_cli synthesize` - sinh câu + đáp án + `key_facts`, ghi `drafts/knowledge.json`. Tốn tiền: không chạy lại khi đã có file (trừ `--force`).
3. Viết câu `khong_dau` trong `handwritten_goldens.yaml` (viết lại câu trong `knowledge.json`, `derived_from: <ctx_id>`).
4. `python -m evaluation.golden.golden_cli assemble` - ghi `drafts/golden-v1.draft.yaml`, `drafts/holdout-v1.draft.yaml`.
5. Duyệt và sửa hai file nháp. Câu `spare: true` là dự phòng; thay câu = đổi cờ `spare` của hai câu cùng nhóm và cùng nguồn (cùng quota: nhóm `tra_cuu_muc` có 2 nguồn, tờ HDSD và DDInter bệnh/thức ăn, nhận ra bằng `ctx_id` dạng `tra_cuu_muc-q0-...` / `-q1-...`). `freeze` kiểm số câu theo từng quota nên đổi chéo nguồn sẽ bị từ chối.
6. `python -m evaluation.golden.golden_cli freeze` - loại câu `spare`, đánh lại id liên tục `g001..g100`, `h001..h020` (id nháp giữ ở `draft_id`, nguồn sinh ở `ctx_id`), kiểm rồi ghi `evaluation/datasets/golden-v1.json`, `holdout-v1.json`, `golden-v1.manifest.json`.

Thiếu câu ở một nhóm sau khi duyệt: `synthesize --group <nhóm> --extra <N> [--quota <i>] [--split holdout]` (lấy thêm N context chưa dùng của phía đó, mặc định golden, ghi nối; `assemble` in sẵn lệnh đúng quota thiếu), rồi `assemble --force` (mất phần đã sửa trong nháp, nên sinh bù trước khi duyệt).

## Phân bố

| Nhóm | golden | holdout | Nguồn |
|---|---|---|---|
| tra_cuu_muc | 24 | 5 | Synthesizer (gồm 4+1 câu tương tác thuốc - bệnh/thức ăn; không lấy mục tương tác thuốc - thuốc) |
| lieu_dung | 12 | 2 | Synthesizer |
| chong_chi_dinh | 12 | 2 | Synthesizer |
| hoat_chat_trieu_chung | 8 | 2 | Synthesizer |
| so_sanh | 8 | 2 | Synthesizer, 2 thuốc cùng hoạt chất |
| khong_dau | 6 | 1 | Viết tay từ câu đã sinh |
| ngoai_du_lieu | 12 | 2 | Viết tay |
| tool_backend | 18 | 4 | Viết tay theo ca fixture (tồn kho, tìm sản phẩm, tương tác) |

Golden và holdout không dùng chung thuốc (câu sinh) và không trùng ca (câu viết tay).

## Quy tắc phiên bản

`golden-vN` đi cặp `fixture-vN`. Loader (`evaluation/golden_dataset.py`) từ chối khi file khác sha256 trong manifest hoặc fixture đã đổi. Đổi fixture (ví dụ PHA-86 thêm text gốc tờ HDSD vào corpus) thì làm `golden-v2`: câu hỏi, đáp án giữ nguyên, tra lại `context` theo `relevant` (thuốc + mục).
