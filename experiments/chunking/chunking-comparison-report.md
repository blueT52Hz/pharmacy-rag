# So sánh các cách cắt đoạn (chunking) cho tờ hướng dẫn sử dụng thuốc

Issue: [PHA-112](https://linear.app/pharmacy-do-an/issue/PHA-112) · Ngày chạy: 11 đến 12/12/2026 · Thiết kế: [chunking-comparison-design.md](chunking-comparison-design.md)

## 1. Kết luận

**Giữ cách cắt đang dùng**: gom câu đến đủ 800 ký tự, lặp 1 câu giữa hai đoạn liền nhau, mỗi đoạn có dòng tiêu đề "Thuốc | Hoạt chất | Mục".

- Hơn mọi cách khác trên 70 câu dùng để chọn (58/70, cách đứng nhì 54/70).
- Giữ được thứ hạng trên 30 câu cất riêng (26/30, so với 23/30).
- Ít đoạn nhất nên cũng chuẩn bị nhanh nhất.
- Dòng tiêu đề rất quan trọng khi không lọc thuốc: bỏ đi còn 38/70.
- Các độ dài khác (400, 600, 1200) và số câu lặp khác (0, 2) không hơn rõ ràng. Lặp 2 câu hơn 3 câu trên 70 câu nhưng chỉ hơn 1 câu trên 30 câu cất riêng (27 so với 26), nên coi là chưa khác biệt rõ. Các metric phụ của lặp 2 câu nghiêng về phía nó, cái giá là thêm khoảng 14% số đoạn (mục 5).

Kết luận này chỉ nói về **bước tìm kiếm trên tờ HDSD**. Xem mục 9.

## 2. Cách đo

| Thành phần | Giá trị |
|---|---|
| Dữ liệu | 100 tờ HDSD (`hdsd_goc`) lấy ngẫu nhiên (seed 42) từ corpus phiên bản `20261209-110816` |
| Câu hỏi | 100 câu, mỗi câu có một đoạn trích nguyên văn làm đáp án. 70 câu để chọn, 30 câu cất riêng |
| Tìm kiếm | Giữ nguyên cho mọi cách: vector (`Dqdung205/medical_vietnamese_embedding`) kết hợp từ khóa BM25, Qdrant trong bộ nhớ |
| Phạm vi tìm | Tất cả đoạn của cả 100 tờ, không lọc theo thuốc, không rerank |
| Thế nào là đúng | Đoạn của đúng thuốc và chứa **trọn** câu trích |

**Metric chính:** số câu có đoạn đúng nằm trong **5000 ký tự đầu** của danh sách kết quả (tính cả dòng tiêu đề). Dùng ngân sách ký tự thay vì "6 đoạn đầu" để cách cắt đoạn dài không được lợi chỉ vì dài.

Metric phụ: trúng trong 3000 ký tự, MRR (đoạn đúng càng đứng cao thì càng lớn), và Hit@k: đoạn đúng nằm trong k đoạn đầu, với k = 1, 3, 6, 20. Vì mỗi câu hỏi chỉ có một đáp án chuẩn nên Recall@6 luôn bằng Hit@6, không báo cáo riêng.

Hit@20 chỉ dùng để xem dư địa cho rerank. Nó hơi lợi cho cách cắt đoạn dài, vì 20 đoạn dài chứa nhiều chữ hơn 20 đoạn ngắn.

**Luật chọn, chốt trước khi chấm:** chênh không quá 2 câu coi như hòa. Hơn từ 3 câu trở lên mới ghi "tốt hơn rõ ràng". Đây là ngưỡng tự đặt, không phải kiểm định thống kê.

## 3. Các cách đem so

| Cách | Làm thế nào |
|---|---|
| Gom câu 800 ký tự, có tiêu đề (đang dùng) | Cả tờ là một dòng câu, gom đến đủ 800 ký tự |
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

| Cách | Trong 5000 | Trong 3000 | Hit@1 | Hit@3 | Hit@6 | Hit@20 | MRR |
|---|---|---|---|---|---|---|---|
| **Gom câu 800, có tiêu đề (đang dùng)** | **58/70** | 49/70 | 27 | **49** | **60** | **68** | 0.575 |
| Theo mục 800 | 54/70 | 49/70 | 27 | 45 | 52 | 63 | 0.529 |
| Theo mục 400 | 52/70 | 49/70 | 25 | 42 | 47 | 57 | 0.493 |
| Theo ý nghĩa | 51/70 | 44/70 | **32** | 43 | 48 | 61 | 0.554 |
| Theo mục 1200 | 51/70 | 46/70 | 27 | 45 | 53 | 61 | 0.533 |

| Cách | Số đoạn | Ký tự của 6 đoạn đầu | Chuẩn bị (giây) |
|---|---|---|---|
| **Gom câu 800, có tiêu đề (đang dùng)** | 1954 | 4955 | 601 |
| Theo mục 800 | 2770 | 3612 | 648 |
| Theo mục 400 | 5089 | 2364 | 853 |
| Theo ý nghĩa | 3123 | 3488 | 1664 |
| Theo mục 1200 | 2173 | 4554 | 620 |

Không đoạn nào bị model embedding cắt đuôi (giới hạn của model là 8192 token). Vòng 1 được chạy hai lần, ra cùng điểm số.

Ở mức 3000 ký tự, ba cách bằng nhau (49). Lợi thế của cách đang dùng chỉ rõ khi được lấy nhiều chữ hơn.

**Cách theo ý nghĩa có Hit@1 cao nhất** (32, so với 27): nó hay đưa đoạn đúng lên hạng nhất, nhưng từ Hit@3 trở đi lại thua cách đang dùng. Luật chọn dựa trên metric chính nên kết luận không đổi, nhưng mỗi cách có một mặt mạnh riêng.

**Dư địa cho rerank:** cách đang dùng có Hit@20 là 68/70 nhưng Hit@1 chỉ 27/70. Đoạn đúng gần như luôn có trong kết quả, nhưng thường không đứng đầu.

## 5. Tinh chỉnh cách gom câu

### Vòng 2: dòng tiêu đề đầu đoạn

![Vòng 2](report-assets/round2.png)

| Cách | Trong 5000 | Trong 3000 | Hit@1 | Hit@3 | Hit@6 | Hit@20 | MRR |
|---|---|---|---|---|---|---|---|
| **Có tiêu đề** | **58/70** | 49/70 | 27 | 49 | 60 | 68 | 0.575 |
| Bỏ tiêu đề | 38/70 | 32/70 | 23 | 30 | 36 | 52 | 0.419 |

Tiêu đề giúp đưa đoạn đúng vào nhóm đầu nhiều hơn là lên hạng nhất: Hit@3 chênh 19 câu, Hit@1 chỉ chênh 4 câu.

Giải thích hợp lý nhất: câu hỏi nhắc tên thuốc, còn đoạn nằm giữa tờ HDSD thường không có tên thuốc. Không có tiêu đề thì đoạn "người suy thận nặng không dùng" không biết là của thuốc nào.

**Kiểm tra bổ sung: ghi tên mục vào tiêu đề của cách theo mục.** Ở vòng 1, cách theo mục tách được tên mục (chỉ định, liều dùng...) nhưng tiêu đề vẫn ghi "Mục: HDSD gốc". Để chắc cách theo mục không thua chỉ vì thiếu thông tin này, đã chạy thêm biến thể ghi đúng tên mục (70 câu, không lọc thuốc).

| Cách | Trong 5000 | Trong 3000 | Hit@1 | Hit@3 | Hit@6 | Hit@20 | MRR |
|---|---|---|---|---|---|---|---|
| Gom câu 800, có tiêu đề (đang dùng) | **58/70** | 49 | 27 | 49 | 60 | 68 | 0.575 |
| Theo mục 800, tiêu đề "HDSD gốc" | 54/70 | 49 | 27 | 45 | 52 | 63 | 0.529 |
| Theo mục 800, tiêu đề ghi tên mục | 55/70 | 47 | 28 | 43 | 52 | 63 | 0.532 |
| Theo mục 800, bỏ tiêu đề | 38/70 | 30 | 20 | 25 | 34 | 44 | 0.360 |

Ghi tên mục chỉ hơn 1 câu (55 so với 54) và vẫn kém gom câu 3 câu, nên kết luận vòng 1 giữ nguyên. Cả ba cách đều có cùng loại tiêu đề, nên tiêu đề không phải lý do gom câu thắng. Nguyên nhân hợp lý hơn: cách theo mục ra nhiều đoạn ngắn hơn (6 đoạn đầu chỉ khoảng 3600 ký tự, so với khoảng 4950 của gom câu) nên phủ ít nội dung hơn. Cách theo ý nghĩa chưa thử với tiêu đề khác vì không có tên mục để ghi.

**Bỏ thử nghiệm "giữ trọn bảng và gạch đầu dòng"** (khác thiết kế ban đầu):

- Chỉ 3/100 tờ có dòng bảng nhận ra được (từ 2 dấu `|`), 1 trong số đó là dòng địa chỉ cuối tờ.
- Phần lớn bảng đã bị OCR đọc rời thành từng ô, mỗi ô một dòng, nên không còn hàng để giữ.
- Cách đang dùng vốn không cắt đôi một dòng gạch đầu dòng, trừ khi dòng dài quá giới hạn.

Thử nghiệm này chưa chạy nên không có số đo.

### Vòng 3: độ dài đoạn của cách gom câu

![Vòng 3](report-assets/round3.png)

Chỉ đổi độ dài đoạn, số câu lặp giữ nguyên 1 câu, có tiêu đề. 70 câu, không lọc thuốc.

| Độ dài | Trong 5000 | Trong 3000 | Hit@1 | Hit@3 | Hit@6 | Hit@20 | MRR | Số đoạn | Ký tự của 6 đoạn đầu |
|---|---|---|---|---|---|---|---|---|---|
| 400 | 56/70 | 53 | 31 | 45 | 53 | 61 | 0.567 | 4556 | 2710 |
| 600 | 57/70 | 51 | 34 | 48 | 56 | 65 | 0.614 | 2758 | 3849 |
| **800 (đang dùng)** | **58/70** | 49 | 27 | 49 | 60 | 68 | 0.575 | 1954 | 4955 |
| 1200 | 56/70 | 49 | 35 | 51 | 61 | 66 | 0.649 | 1224 | 7212 |

- **Không độ dài nào hơn rõ ràng.** Ở metric chính, cả bốn mức chênh nhau không quá 2 câu (56 đến 58), tức hòa theo luật đã chốt. Giữ 800.
- **Đoạn dài hơn xếp đoạn đúng cao hơn:** Hit@1 từ 27 (800) lên 35 (1200), MRR từ 0.575 lên 0.649. Nhưng 6 đoạn đầu của mức 1200 chứa 7212 ký tự, gấp rưỡi so với 4955 của mức 800, nghĩa là đưa nhiều chữ hơn cho AI đọc. Đoạn dài cũng dễ chứa trọn câu trích hơn (xem giới hạn ở mục 9).
- **Đoạn ngắn hơn lợi khi ngân sách chữ nhỏ:** ở 3000 ký tự, mức 400 đạt 53 so với 49 của mức 800.
- Vì chênh không đủ ngưỡng nên không chạy kiểm tra trên 30 câu cất riêng.

**Khi lọc theo thuốc** (thăm dò, 70 câu, chỉ tìm trong các đoạn của đúng thuốc):

| Độ dài | Trong 5000 | Trong 3000 | Hit@1 | Hit@3 | Hit@6 | Hit@20 | MRR |
|---|---|---|---|---|---|---|---|
| 400 | 62/70 | 58 | 28 | 50 | 57 | 64 | 0.583 |
| 600 | 65/70 | 56 | 37 | 51 | 63 | 65 | 0.663 |
| **800 (đang dùng)** | **65/70** | 58 | 30 | 58 | 66 | 69 | 0.636 |
| 1200 | 59/70 | 52 | 34 | 57 | 66 | 68 | 0.667 |

- **800 vẫn đứng đầu hoặc hòa:** hòa với 600 (65), hơn 400 ba câu và hơn 1200 sáu câu.
- **Mức 1200 tụt khi có lọc** (59), dù Hit@6 vẫn cao (66). Lý do hợp lý: 5000 ký tự chỉ chứa khoảng 4 đoạn dài 1200, ít hơn 6 đoạn dài 800, nên phủ được ít phần tờ hơn.
- Mức 600 có Hit@1 cao hơn (37 so với 30) nhưng Hit@3 và Hit@6 thấp hơn (51 so với 58, 63 so với 66).

Tổng hợp metric chính (trong 5000 ký tự) ở hai điều kiện:

| Độ dài | Không lọc thuốc | Có lọc thuốc |
|---|---|---|
| 400 | 56 | 62 |
| 600 | 57 | 65 |
| **800** | **58** | **65** |
| 1200 | 56 | 59 |

### Vòng 4: số câu lặp giữa hai đoạn

![Vòng 4](report-assets/round4.png)

Cách gom câu 800 ký tự, có tiêu đề, chỉ đổi số câu lặp. 70 câu.

Không lọc thuốc:

| Số câu lặp | Trong 5000 | Trong 3000 | Hit@1 | Hit@3 | Hit@6 | Hit@20 | MRR | Số đoạn |
|---|---|---|---|---|---|---|---|---|
| 0 | 58/70 | 53 | 34 | 53 | 58 | 67 | 0.636 | 1747 |
| **1 (đang dùng)** | 58/70 | 49 | 27 | 49 | 60 | 68 | 0.575 | 1954 |
| 2 | **61/70** | 50 | 36 | 50 | 61 | 68 | 0.645 | 2220 |

Có lọc thuốc (thăm dò):

| Số câu lặp | Trong 5000 | Trong 3000 | Hit@1 | Hit@3 | Hit@6 | Hit@20 | MRR | Số đoạn |
|---|---|---|---|---|---|---|---|---|
| 0 | 63/70 | 57 | 34 | 57 | 64 | 68 | 0.663 | 1747 |
| **1 (đang dùng)** | 65/70 | 58 | 30 | 58 | 66 | 69 | 0.636 | 1954 |
| 2 | **67/70** | 56 | 36 | 55 | 67 | 69 | 0.678 | 2220 |

- **Lặp 2 câu hơn 3 câu** ở điều kiện chính (61 so với 58), đạt ngưỡng "hơn rõ ràng" nên cần kiểm tra trên 30 câu cất riêng. Khi lọc thuốc chỉ hơn 2 câu (67 so với 65), tức hòa.
- **Lặp 0 câu hòa với lặp 1 câu** ở metric chính (58 so với 58 và 63 so với 65), nhưng số đoạn ít hơn 11%.
- Lặp nhiều hơn làm tăng số đoạn: 2220 so với 1954 (khoảng 14%), kéo theo chi phí lập chỉ mục và dung lượng.
- Đã thử khoảng 15 biến thể trên cùng 70 câu, nên việc chọn biến thể cao nhất có thể là may rủi một phần. Đây là lý do cần kiểm tra lại trên 30 câu cất riêng.

## 6. Kiểm tra cuối trên 30 câu cất riêng

Cách thắng trùng với cách đang dùng, nên đổi sang so với cách đứng nhì (theo mục 800), chốt trước khi chạy 30 câu này. Chỉ chạy một lần.

![Kiểm tra cuối](report-assets/holdout.png)

| Cách | Trong 5000 | Trong 3000 | Hit@1 | Hit@3 | Hit@6 | Hit@20 | MRR |
|---|---|---|---|---|---|---|---|
| **Gom câu 800, có tiêu đề (đang dùng)** | **26/30** | 22/30 | 16 | 22 | 27 | 28 | 0.652 |
| Theo mục 800 | 23/30 | 22/30 | 17 | 20 | 22 | 26 | 0.628 |

Hơn 3 câu, đạt ngưỡng "tốt hơn rõ ràng". Mức 3000 ký tự vẫn bằng nhau, và Hit@1 hai cách gần như bằng nhau (16 và 17).

**Kiểm tra lần hai: lặp 2 câu** (từ vòng 4, chỉ chạy một lần). Lặp 2 câu hơn 3 câu trên 70 câu nên được đem kiểm tra trên cùng 30 câu cất riêng này. Đây là lần nhìn thứ hai vào 30 câu đó.

| Cách | Trong 5000 | Trong 3000 | Hit@1 | Hit@3 | Hit@6 | Hit@20 | MRR |
|---|---|---|---|---|---|---|---|
| Lặp 1 câu (đang dùng) | 26/30 | 22 | 16 | 22 | 27 | 28 | 0.652 |
| Lặp 2 câu | 27/30 | 27 | 16 | 26 | 28 | 28 | 0.687 |

Metric chính chỉ hơn 1 câu (27 so với 26), dưới ngưỡng 3 câu, nên **chưa khác biệt rõ**. Nhưng các metric phụ nghiêng về lặp 2 câu: trong 3000 ký tự hơn 5 câu, Hit@3 hơn 4 câu, MRR cao hơn. Xu hướng này lặp lại ở cả 70 câu (Hit@1 36 so với 27, MRR 0.645 so với 0.575). Với 30 câu và nhiều lần thử, chưa đủ để khẳng định, nhưng đáng đo lại bằng bộ golden.

## 7. Thăm dò: khi lọc theo thuốc

Chatbot thật lọc theo thuốc khi nhận ra tên thuốc. Ở phần này mỗi câu chỉ được tìm trong các đoạn của đúng thuốc đó (mã thuốc lấy từ bộ câu hỏi, coi như nhận diện luôn đúng). Chỉ chạy trên 70 câu để chọn, 3 cách. Đây là phép đo thăm dò, **không dùng để chọn lại cách thắng**.

| Cách | Trong 5000 | Trong 3000 | Hit@1 | Hit@3 | Hit@6 | Hit@20 | MRR |
|---|---|---|---|---|---|---|---|
| **Gom câu 800, có tiêu đề (đang dùng)** | **65/70** | 58/70 | 30 | 58 | 66 | 69 | 0.636 |
| Theo mục 800 | 63/70 | 55/70 | 27 | 52 | 56 | 68 | 0.577 |
| Gom câu 800, bỏ tiêu đề | 65/70 | 52/70 | 30 | 50 | 63 | 70 | 0.614 |

So với không lọc thuốc, cách đang dùng được: trong 5000 từ 58 lên 65, Hit@6 từ 60 lên 66, Hit@1 chỉ từ 27 lên 30.

- **Cách đang dùng vẫn không thua.** Trong 5000 ký tự nó hơn theo mục 800 chỉ 2 câu, tức hòa theo luật đã chốt. Hit@6 hơn 10 câu, nhưng phần này một phần do đoạn dài hơn (6 đoạn đầu chứa nhiều chữ hơn).
- **Tiêu đề bớt quan trọng.** Khi đã lọc thuốc, bỏ tiêu đề không làm tụt điểm ở metric chính (65 so với 65). Tiêu đề vẫn giúp ở nhóm đầu (Hit@3: 58 so với 50, trong 3000 ký tự: 58 so với 52). Kết luận "tiêu đề rất quan trọng" (mục 5) chủ yếu đúng khi **không** lọc thuốc.
- **Tìm đúng đoạn khi đã lọc thuốc khá ổn:** Hit@6 là 66/70 (94%). Nhưng Hit@1 chỉ 30/70 (43%): đoạn đúng thường có mặt trong nhóm đầu mà không đứng đầu.
- **Về rerank:** với 6 đoạn đưa cho AI, tìm đúng đã đạt 94% nên rerank ít cần để tìm đoạn đúng. Giá trị còn lại là đưa ít đoạn hơn (Hit@3 là 83%, thấp hơn Hit@6 là 94%) để tiết kiệm token. Hit@20 gần 100% vì mỗi tờ chỉ có khoảng 20 đoạn, nên không còn ý nghĩa.

Giả định nhận diện thuốc luôn đúng nên điểm thật sẽ thấp hơn. Vẫn chỉ gồm câu có nêu tên thuốc.

## 8. Ví dụ câu thắng và thua

So cách đang dùng với cách theo mục 800 (trong 5000 ký tự):

| Câu | Nội dung hỏi | Gom câu 800 (đang dùng) | Theo mục 800 |
|---|---|---|---|
| q027 | Trường hợp nào không được uống Macrina? | trúng | trượt |
| q028 | Bromabi Tab là thuốc trị bệnh gì? | trúng | trượt |
| q099 | Những ai không được dùng Nicsea 20? | trúng | trượt |
| q007 | Đang uống warfarin, thêm Claxitapc thì nguy cơ gì? | trượt | trúng |
| q042 | Thận kém đến mức nào thì cấm dùng ForminHasan XR 500? | trượt | trúng |
| q020 | Defaran dùng cùng metoclopramide, colestyramine? | trượt | trúng |

Trên 70 câu: 9 câu chỉ cách đang dùng trúng, 5 câu chỉ cách theo mục trúng. Trên 30 câu: 4 và 1. Không cách nào hơn ở mọi câu.

**Vì sao cách đang dùng nhỉnh hơn (suy đoán, chưa kiểm chứng từng câu):** đoạn của nó dài hơn (6 đoạn đầu khoảng 4955 ký tự, so với 3612), nên ít ký tự bị tốn cho dòng tiêu đề lặp lại và mỗi đoạn mang nhiều ngữ cảnh hơn. Cách theo mục tạo nhiều đoạn rất ngắn từ các mục ngắn.

## 9. Giới hạn

- **Chỉ đo bước tìm kiếm.** Chưa đo câu trả lời của chatbot, chưa có rerank. Phần chính (mục 4 đến 6) đo khi không lọc theo thuốc, phần lọc theo thuốc chỉ là thăm dò (mục 7).
- **Chỉ tờ HDSD.** Phần lớn thuốc trong corpus không có tờ HDSD (khoảng 1% thuốc có), nên không suy ra được cho các loại tài liệu khác.
- **Cả 100 câu hỏi đều nêu tên thuốc**, để mỗi câu có đúng một đáp án chuẩn. Chưa đo câu không nêu tên thuốc (ví dụ hỏi theo triệu chứng), loại câu mà chatbot không lọc được theo thuốc. Kết luận về dòng tiêu đề vì vậy chỉ chắc chắn cho câu có tên thuốc. Đo loại câu kia cần bộ câu hỏi và cách chấm khác (nhiều đoạn có thể là đáp án đúng).
- **Mẫu nhỏ:** 100 tờ, 100 câu. Chênh vài câu có thể đổi khi đổi bộ câu hỏi.
- **Câu hỏi do AI soạn**, người làm đồ án duyệt. Câu yếu được sửa trước khi chấm, sau đó khóa.
- **Cách chấm có thể lợi cho đoạn dài:** đoạn phải chứa trọn câu trích, câu trích bị cắt đôi thì tính trượt.
- **Chưa thử:** gộp mục ngắn, ngưỡng khác của cách theo ý nghĩa, giữ bảng. Cách gom câu đã thử 4 độ dài (vòng 3) và 3 mức lặp (vòng 4).
- **Thử nhiều biến thể trên cùng 70 câu** (khoảng 15), nên chọn biến thể cao nhất có phần may rủi. 30 câu cất riêng đã được nhìn hai lần (lần 1: so với theo mục 800, lần 2: so với lặp 2 câu).
- **Dữ liệu có nhiễu:** chữ OCR sai, bảng bị rời, một số tờ chỉ có chữ trên vỏ hộp.

## 10. Chạy lại

Từ thư mục `pharmacy-rag`, cần file `data/sample-docs.jsonl` và `data/questions.jsonl`:

```powershell
.venv\Scripts\python.exe -m experiments.chunking.run_comparison --round 1
.venv\Scripts\python.exe -m experiments.chunking.run_comparison --round 2 --base current --only current+no-header
.venv\Scripts\python.exe -m experiments.chunking.run_comparison --round 1 --split holdout --only current,section-800
.venv\Scripts\python.exe -m experiments.chunking.run_comparison --round 3
.venv\Scripts\python.exe -m experiments.chunking.run_comparison --round 3 --drug-filter
.venv\Scripts\python.exe -m experiments.chunking.run_comparison --round 4
.venv\Scripts\python.exe -m experiments.chunking.run_comparison --round 4 --drug-filter
.venv\Scripts\python.exe -m experiments.chunking.run_comparison --round 4 --split holdout --only current-overlap-2
.venv\Scripts\python.exe -m experiments.chunking.run_comparison --round 1 --drug-filter --only current,section-800
.venv\Scripts\python.exe -m experiments.chunking.run_comparison --round 2 --base current --drug-filter --only current+no-header
.venv\Scripts\python.exe -m experiments.chunking.run_comparison --round 2 --base section-800
.venv\Scripts\python.exe -m pip install -r experiments\chunking\requirements.txt
.venv\Scripts\python.exe -m experiments.chunking.render_report_assets
```

Trên máy CPU, ba lượt đo mất khoảng 1 giờ 50 phút.
