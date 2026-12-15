# So sánh cách tìm kiếm: dense, sparse, hybrid + RRF

Ngày chạy: 13/12/2026

## 1. Kết luận

**Giữ hybrid + RRF (đang dùng).** Không cách nào hơn hybrid rõ ràng ở cả 70 câu lẫn 30 câu cất riêng.

- Khi không lọc: hybrid hòa với dense và hơn sparse (70 câu: 58, 59, 49; 30 câu: 26, 25, 21).
- Khi đã lọc theo thuốc: hybrid hơn sparse 3 câu trên 70 câu nhưng hòa trên 30 câu (27 và 27). Lợi thế so với sparse chưa chắc chắn. Dense thấp hơn (59/70, 25/30).

## 2. Cách đo

- 100 tờ HDSD, cách cắt đang dùng (gom câu 800 ký tự, lặp 1 câu, có tiêu đề).
- 70 câu hỏi (bộ `select` của thí nghiệm chunking), sau đó kiểm tra lại trên 30 câu cất riêng (bộ này đã dùng hai lần ở thí nghiệm chunking).
- Một chỉ mục dùng chung cho cả 3 cách, chỉ đổi cách tìm. Cách chấm giống [thí nghiệm chunking](../chunking/chunking-comparison-report.md).
- Luật: chênh từ 3 câu trở lên ở cột "Trong 5000" mới coi là hơn rõ ràng.
- Hybrid ra 58/70 và 65/70, khớp các lần đo trước.

## 3. Kết quả

Không lọc thuốc:

| Cách tìm | Trong 5000 | Trong 3000 | Hit@1 | Hit@3 | Hit@6 | Hit@20 | MRR |
|---|---|---|---|---|---|---|---|
| Dense | 59/70 | 45 | 25 | 45 | 60 | 65 | 0.535 |
| Sparse | 49/70 | 41 | 26 | 41 | 50 | 57 | 0.507 |
| **Hybrid + RRF (đang dùng)** | 58/70 | 49 | 27 | 49 | 60 | 68 | 0.575 |

Có lọc theo thuốc:

| Cách tìm | Trong 5000 | Trong 3000 | Hit@1 | Hit@3 | Hit@6 | Hit@20 | MRR |
|---|---|---|---|---|---|---|---|
| Dense | 59/70 | 47 | 25 | 47 | 60 | 67 | 0.544 |
| Sparse | 62/70 | 57 | 37 | 56 | 64 | 69 | 0.680 |
| **Hybrid + RRF (đang dùng)** | **65/70** | 58 | 30 | 58 | 66 | 69 | 0.636 |

### Kiểm tra trên 30 câu cất riêng

| Cách tìm | Lọc thuốc | Trong 5000 | Trong 3000 | Hit@1 | Hit@3 | Hit@6 | Hit@20 | MRR |
|---|---|---|---|---|---|---|---|---|
| Dense | không | 25/30 | 19 | 13 | 19 | 25 | 28 | 0.569 |
| Sparse | không | 21/30 | 20 | 11 | 19 | 21 | 27 | 0.533 |
| Hybrid + RRF | không | 26/30 | 22 | 16 | 22 | 27 | 28 | 0.652 |
| Dense | có | 25/30 | 21 | 14 | 21 | 25 | 29 | 0.609 |
| Sparse | có | 27/30 | 24 | 15 | 25 | 27 | 30 | 0.686 |
| Hybrid + RRF | có | 27/30 | 25 | 17 | 26 | 27 | 30 | 0.704 |

## 4. Đọc kết quả

- **Dense** hầu như không đổi khi lọc (59 và 59).
- **Sparse** phụ thuộc nhiều vào việc lọc: 49 lên 62. Suy đoán: khi không lọc, các từ chung giữa nhiều tờ làm nó lẫn thuốc.
- **Sparse khi đã lọc hơn hybrid về Hit@1 trên 70 câu** (37 so với 30, MRR 0.680 so với 0.636), nhưng 30 câu cất riêng không lặp lại (15 so với 17, MRR 0.686 so với 0.704). Coi như chưa có khác biệt.

## 5. Giới hạn

- Cả câu hỏi đều nêu tên thuốc và được soạn từ nội dung tờ, có thể có lợi cho sparse.
- Lọc theo thuốc giả sử nhận diện thuốc luôn đúng.
- Chỉ đo bước tìm kiếm trên 100 tờ, chưa đo câu trả lời của chatbot.
- Chưa chỉnh tham số hybrid (số đoạn lấy trước khi trộn: 30).

## 6. Chạy lại

```powershell
.venv\Scripts\python.exe -m experiments.retrieval.compare_search_methods
.venv\Scripts\python.exe -m experiments.retrieval.compare_search_methods --split holdout
```
