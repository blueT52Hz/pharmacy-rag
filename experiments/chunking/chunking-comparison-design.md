# Thiết kế: so sánh các chiến lược chunking

Ngày: 2026-12-11. Issue: PHA-112. Trạng thái: đã duyệt.

## 1. Mục đích

Chọn chiến lược chunking phù hợp cho tờ HDSD dựa trên số đo, và viết báo cáo giải thích vì sao chọn.

## 2. Làm và không làm

**Làm:** giữ cố định embedding và tìm kiếm, chỉ đổi cách cắt đoạn, chấm điểm và so sánh.

**Không làm:** áp dụng vào chatbot đang chạy; so model embedding, cách tìm kiếm, reranker, prompt hay câu trả lời của AI; giao diện.

**Coi là hỏng nếu:** điểm khác nhau do nguyên nhân khác ngoài cách cắt, hoặc người đọc không hiểu vì sao cách thắng lại thắng.

## 3. Các cách đã cân nhắc

| Việc | Đã chọn | Đã loại và lý do |
|---|---|---|
| Cách chấm | Bộ câu hỏi mới có câu trích đáp án | Golden sẵn có: chỉ đáp án vào các mục đã tách. AI chấm câu trả lời: chậm, tốn tiền, khó biết lỗi do đâu |
| Tài liệu | Chỉ `hdsd_goc` | Thêm mục ngắn: trả lời sẵn, che mất khác biệt. Toàn bộ corpus: quá nặng |
| Phạm vi tìm | Tất cả đoạn, không lọc theo thuốc | Lọc theo thuốc: chỉ tìm trong một tờ, cách nào cũng dễ trúng |
| Thứ tự thử | 2 vòng | 5 vòng: khó hiểu, nhiều lần chạy. Thử mọi cách ghép: gần 200 lần |

## 4. Dữ liệu

- `documents.jsonl.gz` mới nhất trong MinIO của server production là corpus đầy đủ chưa cắt. Chỉ đọc, kiểm sha256 như code reindex.
- Lọc tài liệu `section = hdsd_goc`, bỏ tờ quá ngắn hoặc đọc lỗi nặng.
- Lấy **100 tờ**, chọn ngẫu nhiên với hạt giống cố định, lưu thành file. Ít hơn 100 thì lấy hết.
- **Chạy thử 20 tờ trước:** kiểm code, kiểm tỉ lệ nhận đúng tiêu đề mục, đo thời gian mỗi cách. Quá lâu thì bàn lại.
- Tên thuốc, hoạt chất lấy từ dòng tiêu đề sẵn có (`Thuốc: X | Hoạt chất: Y | Mục: HDSD gốc`).

## 5. Bộ câu hỏi

- Khoảng 100 câu: AI soạn nháp, người làm đồ án duyệt.
- Mỗi câu: câu hỏi (có tên thuốc), thuốc đúng, câu trích nguyên văn 1-2 câu từ tờ HDSD.
- Trải đều: chỉ định, liều dùng, chống chỉ định, tác dụng phụ, tương tác, bảo quản, thông tin trong bảng.
- Chia cố định 70 câu để chọn, 30 câu cất riêng. Duyệt xong thì khóa.

## 6. Cách chạy và chấm

**Giữ cố định:** model `Dqdung205/medical_vietnamese_embedding` revision `b6b9d6ff9b2f2c7e910c352df19f0e6c9c0834de`, BM25 (k1 1.2, b 0.75), tìm kết hợp RRF, prefetch 30. Ưu tiên dùng lại code embedding và tìm kiếm của repo này.

**Đoạn đúng:** thuộc đúng thuốc và chứa trọn câu trích (bỏ qua khác biệt khoảng trắng, xuống dòng).

**Metric:**

1. **Chính: Hit trong 5.000 ký tự.** Lấy đoạn theo thứ hạng từ trên xuống đến khi đoạn kế tiếp làm tổng vượt 5.000 ký tự (tính cả tiêu đề). Không giới hạn ở 6 đoạn.
2. Hit@6.
3. MRR.
4. Độ dài 6 đoạn đầu, số đoạn tạo ra, tỉ lệ đoạn dài quá mức model đọc được, thời gian chuẩn bị dữ liệu.

Hai cách vào vòng cuối được chấm thêm ở mức 3.000 ký tự để kiểm kết luận có vững không.

## 7. Các cách đem so

**Vòng 1: chiến lược chunking.** Mọi cách dùng cùng tiêu đề đầu đoạn (tên thuốc, hoạt chất).

| Cách | Mô tả |
|---|---|
| Đang dùng | Gom câu đến đủ 800 ký tự, lặp 1 câu. Gọi đúng `rag/corpus/corpus_chunker.py`, không mô phỏng |
| Theo mục 400 / 800 / 1200 | Mỗi mục một đoạn, dài quá giới hạn mới cắt tiếp, lặp 1 câu trong cùng mục |
| Theo ý nghĩa | Vector từng câu, cắt ở 10% chỗ độ giống hai câu liền nhau thấp nhất của mỗi tờ, tối đa 800 ký tự |

Nhận tiêu đề mục: dòng đánh số ("3. Chỉ định") cộng đối chiếu danh sách tên mục quen thuộc. Chỉnh theo dữ liệu thật khi chạy thử, **trước** khi chấm điểm.

**Vòng 2: cải thiện cách thắng vòng 1.** Mỗi lần đổi một yếu tố, rồi ghép các lựa chọn tốt.

- Tiêu đề đầu đoạn: không có / tên thuốc và hoạt chất / thêm tên mục (chỉ áp dụng khi cách đó biết tên mục).
- Giữ trọn bảng và gạch đầu dòng: có / không.

Nếu hai cách đầu vòng 1 chênh không quá 2 câu thì mang cả hai sang vòng 2.

Không thử: độ lặp 0/2 câu, gộp mục ngắn (dự đoán ảnh hưởng ít, ghi vào phần giới hạn).

## 8. Chọn cách thắng

- Xếp theo metric chính trên 70 câu. Chênh không quá 2 câu coi như hòa, ưu tiên cách đơn giản và nhanh hơn.
- Cách thắng và cách đang dùng chạy trên 30 câu cất riêng.
- Hơn từ 3 câu trở lên: ghi "tốt hơn rõ ràng", ít hơn: "chưa khác biệt rõ". Đây là ngưỡng tự chọn, không phải kiểm định thống kê.

## 9. Sản phẩm

Tất cả nằm trong `experiments/chunking/` của repo `pharmacy-rag`. Thư mục `index-profiles/` chỉ để tham khảo.

- Công cụ chạy, một lệnh ra điểm, chạy lại ra cùng kết quả.
- Danh sách 100 tờ và bộ câu hỏi.
- Bảng điểm đủ metric, mỗi cách một dòng.
- Biểu đồ cột ngang (ảnh PNG, sinh tự động từ kết quả, chèn vào báo cáo): metric chính của từng cách, cho vòng 1, vòng 2 và kiểm tra cuối, đánh dấu cách đang dùng và cách thắng.
- Báo cáo ngắn gọn để tham khảo (không theo mẫu quyển đồ án): cách làm, 3 chiến lược có ví dụ, bảng so sánh, ví dụ câu thắng/thua, lý do chọn, giới hạn (chỉ đo bước tìm kiếm, chỉ 100 tờ HDSD, câu hỏi do AI soạn, chưa thử trong chatbot).

## 10. Người làm tự quyết

Cấu trúc file code, cách lưu vector tạm, định dạng bảng, đưa file dữ liệu vào git hay không, loại thư mục này khỏi Docker image.

## 11. Thay đổi trong lúc chạy (đã duyệt 11/12/2026, ghi vào báo cáo)

**Kết quả đến lúc quyết định** (70 câu, số câu trúng trong 5000 ký tự): current 58, section-800 54, section-400 52, section-1200 51, semantic 51, current+no-header 38.

**Thay đổi 1: bỏ thử nghiệm "giữ trọn bảng và gạch đầu dòng" ở vòng 2.** Lý do, từ 100 tờ trong mẫu:

- Dòng bảng được nhận ra khi có ít nhất 2 dấu `|`. Chỉ 3/100 tờ có dòng như vậy, trong đó 1 là dòng địa chỉ ở cuối tờ.
- Phần lớn bảng đã bị OCR đọc rời thành từng ô, mỗi ô một dòng, nên không còn hàng để giữ.
- Cách `current` vốn không cắt đôi một dòng gạch đầu dòng, trừ khi dòng dài quá giới hạn.

Chưa chạy thử nên không có số đo cho thử nghiệm này. Không viết `structure_preserving_packer.py`.

**Thay đổi 2: kiểm tra cuối so `current` với `section-800` (cách đứng nhì).** Cách thắng trùng với cách đang dùng nên phép so ở mục 8 không còn ý nghĩa. Mục đích mới: xem thứ hạng có giữ nguyên trên 30 câu cất riêng không. `section-800` được chọn theo điểm của 70 câu, trước khi chạy 30 câu này.
