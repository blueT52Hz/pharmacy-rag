# So sánh các cách cắt đoạn (chunking) cho tờ hướng dẫn sử dụng thuốc

Issue: [PHA-112](https://linear.app/pharmacy-do-an/issue/PHA-112) · Ngày chạy: 11/11/2026 · Thiết kế: [chunking-comparison-design.md](chunking-comparison-design.md)

## 1. Kết luận

**Giữ cách cắt đang dùng**: gom câu đến đủ 800 ký tự, lặp 1 câu giữa hai đoạn liền nhau, mỗi đoạn có dòng tiêu đề "Thuốc | Hoạt chất | Mục".

- Hơn mọi cách khác trên 70 câu dùng để chọn (58/70, cách đứng nhì 54/70).
- Giữ được thứ hạng trên 30 câu cất riêng (26/30, so với 23/30).
- Ít đoạn nhất nên cũng chuẩn bị nhanh nhất.
- Dòng tiêu đề rất quan trọng: bỏ đi còn 38/70.

Kết luận này chỉ nói về **bước tìm kiếm trên tờ HDSD**. Xem mục 8.

## 2. Cách đo

| Thành phần | Giá trị |
|---|---|
| Dữ liệu | 100 tờ HDSD (`hdsd_goc`) lấy ngẫu nhiên (seed 42) từ corpus phiên bản `20261209-110816` |
| Câu hỏi | 100 câu, mỗi câu có một đoạn trích nguyên văn làm đáp án. 70 câu để chọn, 30 câu cất riêng |
| Tìm kiếm | Giữ nguyên cho mọi cách: vector (`Dqdung205/medical_vietnamese_embedding`) kết hợp từ khóa BM25, Qdrant trong bộ nhớ |
| Phạm vi tìm | Tất cả đoạn của cả 100 tờ, không lọc theo thuốc, không rerank |
| Thế nào là đúng | Đoạn của đúng thuốc và chứa **trọn** câu trích |

**Metric chính:** số câu có đoạn đúng nằm trong **5000 ký tự đầu** của danh sách kết quả (tính cả dòng tiêu đề). Dùng ngân sách ký tự thay vì "6 đoạn đầu" để cách cắt đoạn dài không được lợi chỉ vì dài.

Metric phụ: trúng trong 3000 ký tự, Hit@6 (có trong 6 đoạn đầu), MRR (đoạn đúng càng đứng cao thì càng lớn).

**Luật chọn, chốt trước khi chấm:** chênh không quá 2 câu coi như hòa. Hơn từ 3 câu trở lên mới ghi "tốt hơn rõ ràng". Đây là ngưỡng tự đặt, không phải kiểm định thống kê.

## 3. Các cách đem so

| Cách | Làm thế nào |
|---|---|
| Đang dùng | Cả tờ là một dòng câu, gom đến đủ 800 ký tự |
| Theo mục (400 / 800 / 1200) | Chia theo tiêu đề mục ("Chỉ định", "Liều dùng"...), mục dài quá giới hạn mới cắt tiếp |
| Theo ý nghĩa | Tính vector từng câu, cắt ở 10% chỗ hai câu liền nhau ít giống nhau nhất, tối đa 800 ký tự |

Ví dụ minh họa (rút gọn, không phải đầu ra thật), với một tờ có hai mục ngắn "Chỉ định" và "Chống chỉ định":

```
Đang dùng:    [Chỉ định ... Chống chỉ định ...]          gộp chung vì còn chỗ
Theo mục:     [Chỉ định ...]  [Chống chỉ định ...]       mỗi mục một đoạn
Theo ý nghĩa: [Chỉ định ... câu 1 Chống chỉ định] [...]  cắt ở chỗ đổi chủ đề
```

Cách theo mục nhận được từ 3 mục trở lên ở 99/100 tờ.

## 4. Vòng 1: chọn cách cắt

![Vòng 1](report-assets/round1.png)

| Cách | Trong 5000 | Trong 3000 | Hit@6 | MRR | Số đoạn | Ký tự của 6 đoạn đầu | Chuẩn bị (giây) |
|---|---|---|---|---|---|---|---|
| **Đang dùng** | **58/70** | 49/70 | 60/70 | 0.575 | 1954 | 4955 | 603 |
| Theo mục 800 | 54/70 | 49/70 | 52/70 | 0.529 | 2770 | 3612 | 644 |
| Theo mục 400 | 52/70 | 49/70 | 47/70 | 0.493 | 5089 | 2364 | 823 |
| Theo ý nghĩa | 51/70 | 44/70 | 48/70 | 0.554 | 3123 | 3488 | 1602 |
| Theo mục 1200 | 51/70 | 46/70 | 53/70 | 0.533 | 2173 | 4554 | 619 |

Không đoạn nào bị model embedding cắt đuôi (giới hạn của model là 8192 token).

Ở mức 3000 ký tự, ba cách bằng nhau (49). Lợi thế của cách đang dùng chỉ rõ khi được lấy nhiều chữ hơn.

## 5. Vòng 2: dòng tiêu đề đầu đoạn

![Vòng 2](report-assets/round2.png)

| Cách | Trong 5000 | Trong 3000 | Hit@6 | MRR |
|---|---|---|---|---|
| **Có tiêu đề** | **58/70** | 49/70 | 60/70 | 0.575 |
| Bỏ tiêu đề | 38/70 | 32/70 | 36/70 | 0.419 |

Giải thích hợp lý nhất: câu hỏi nhắc tên thuốc, còn đoạn nằm giữa tờ HDSD thường không có tên thuốc. Không có tiêu đề thì đoạn "người suy thận nặng không dùng" không biết là của thuốc nào.

**Bỏ thử nghiệm "giữ trọn bảng và gạch đầu dòng"** (khác thiết kế ban đầu):

- Chỉ 3/100 tờ có dòng bảng nhận ra được (từ 2 dấu `|`), 1 trong số đó là dòng địa chỉ cuối tờ.
- Phần lớn bảng đã bị OCR đọc rời thành từng ô, mỗi ô một dòng, nên không còn hàng để giữ.
- Cách đang dùng vốn không cắt đôi một dòng gạch đầu dòng, trừ khi dòng dài quá giới hạn.

Thử nghiệm này chưa chạy nên không có số đo.

## 6. Kiểm tra cuối trên 30 câu cất riêng

Cách thắng trùng với cách đang dùng, nên đổi sang so với cách đứng nhì (theo mục 800), chốt trước khi chạy 30 câu này. Chỉ chạy một lần.

![Kiểm tra cuối](report-assets/holdout.png)

| Cách | Trong 5000 | Trong 3000 | Hit@6 | MRR |
|---|---|---|---|---|
| **Đang dùng** | **26/30** | 22/30 | 27/30 | 0.652 |
| Theo mục 800 | 23/30 | 22/30 | 22/30 | 0.628 |

Hơn 3 câu, đạt ngưỡng "tốt hơn rõ ràng". Mức 3000 ký tự vẫn bằng nhau.

## 7. Ví dụ câu thắng và thua

So cách đang dùng với cách theo mục 800 (trong 5000 ký tự):

| Câu | Nội dung hỏi | Đang dùng | Theo mục 800 |
|---|---|---|---|
| q027 | Trường hợp nào không được uống Macrina? | trúng | trượt |
| q028 | Bromabi Tab là thuốc trị bệnh gì? | trúng | trượt |
| q099 | Những ai không được dùng Nicsea 20? | trúng | trượt |
| q007 | Đang uống warfarin, thêm Claxitapc thì nguy cơ gì? | trượt | trúng |
| q042 | Thận kém đến mức nào thì cấm dùng ForminHasan XR 500? | trượt | trúng |
| q020 | Defaran dùng cùng metoclopramide, colestyramine? | trượt | trúng |

Trên 70 câu: 9 câu chỉ cách đang dùng trúng, 5 câu chỉ cách theo mục trúng. Trên 30 câu: 4 và 1. Không cách nào hơn ở mọi câu.

**Vì sao cách đang dùng nhỉnh hơn (suy đoán, chưa kiểm chứng từng câu):** đoạn của nó dài hơn (6 đoạn đầu khoảng 4955 ký tự, so với 3612), nên ít ký tự bị tốn cho dòng tiêu đề lặp lại và mỗi đoạn mang nhiều ngữ cảnh hơn. Cách theo mục tạo nhiều đoạn rất ngắn từ các mục ngắn.

## 8. Giới hạn

- **Chỉ đo bước tìm kiếm.** Chưa đo câu trả lời của chatbot, chưa có rerank hay lọc theo thuốc. Nếu lọc theo thuốc trước thì dòng tiêu đề có thể bớt quan trọng hơn.
- **Chỉ tờ HDSD.** Phần lớn thuốc trong corpus không có tờ HDSD (khoảng 1% thuốc có), nên không suy ra được cho các loại tài liệu khác.
- **Mẫu nhỏ:** 100 tờ, 100 câu. Chênh vài câu có thể đổi khi đổi bộ câu hỏi.
- **Câu hỏi do AI soạn**, người làm đồ án duyệt. Câu yếu được sửa trước khi chấm, sau đó khóa.
- **Cách chấm có thể lợi cho đoạn dài:** đoạn phải chứa trọn câu trích, câu trích bị cắt đôi thì tính trượt.
- **Chưa thử:** độ lặp 0 hoặc 2 câu, gộp mục ngắn, ngưỡng khác của cách theo ý nghĩa, giữ bảng.
- **Dữ liệu có nhiễu:** chữ OCR sai, bảng bị rời, một số tờ chỉ có chữ trên vỏ hộp.

## 9. Chạy lại

Từ thư mục `pharmacy-rag`, cần file `data/sample-docs.jsonl` và `data/questions.jsonl`:

```powershell
.venv\Scripts\python.exe -m experiments.chunking.run_comparison --round 1
.venv\Scripts\python.exe -m experiments.chunking.run_comparison --round 2 --base current --only current+no-header
.venv\Scripts\python.exe -m experiments.chunking.run_comparison --round 1 --split holdout --only current,section-800
.venv\Scripts\python.exe -m pip install -r experiments\chunking\requirements.txt
.venv\Scripts\python.exe -m experiments.chunking.render_report_assets
```

Trên máy CPU, ba lượt đo mất khoảng 1 giờ 50 phút.
