# Customer Support Intent Classification: báo cáo dự án

## 1. Bài toán

**Bối cảnh.** Một cửa hàng trực tuyến nhận tin nhắn hỗ trợ ở dạng tự do. Trước khi xử lý, nhân viên phải đọc và xác định khách đang cần gì: hủy đơn, đổi địa chỉ, hỏi chính sách hoàn tiền hay gặp lỗi thanh toán. Dự án xây một classifier gợi ý intent cho mỗi tin nhắn và chuyển tin nhắn đến bộ phận phụ trách, để rút ngắn bước phân loại ban đầu.

**Người dùng.** Nhân viên các bộ phận hỗ trợ (đơn hàng và vận chuyển, hoàn tiền, thanh toán, chăm sóc khách hàng chung). Hệ thống trả top-3 intent kèm score và đưa tin nhắn vào hộp thư bộ phận; nhân viên xác nhận, sửa hoặc chuyển bộ phận. Model không được nối trực tiếp với thao tác nghiệp vụ, vì một lần hủy đơn nhầm tốn kém hơn nhiều so với vài giây xác nhận.

**Phạm vi.** Tin nhắn tiếng Anh, một nhãn trong 8 intent:

| Intent | Ý nghĩa |
|---|---|
| `cancel_order` | Hủy đơn |
| `change_shipping_address` | Đổi địa chỉ giao hàng |
| `track_order` | Theo dõi đơn |
| `check_refund_policy` | Hỏi điều kiện hoàn tiền |
| `get_refund` | Yêu cầu hoàn tiền |
| `track_refund` | Theo dõi hoàn tiền |
| `payment_issue` | Sự cố thanh toán |
| `contact_human_agent` | Gặp nhân viên |

**Vì sao 8 trong 27 intent của Bitext.**
- Bám một bài toán nghiệp vụ: hỗ trợ sau khi mua, phủ vòng đời đơn hàng (theo dõi, hủy, đổi địa chỉ, hoàn tiền, thanh toán, gặp nhân viên) và gắn được với 4 bộ phận xử lý. Các nhóm tài khoản, hóa đơn, newsletter, đánh giá, khiếu nại thuộc bài toán khác.
- Giữ có chủ đích các ranh giới khó để đánh giá có ý nghĩa: ba intent hoàn tiền (hỏi điều kiện, yêu cầu mới, hỏi tiến độ) và cặp hủy ↔ theo dõi đơn.
- Không đưa các cặp nhãn gần trùng nghĩa của Bitext (`contact_customer_service` ↔ `contact_human_agent`, `change_order` ↔ `change_shipping_address`, `delivery_period` ↔ `track_order`) để lỗi phản ánh model chứ không phản ánh nhãn mơ hồ. Đây là lựa chọn thiết kế, chưa đo bằng thí nghiệm.
- Cái giá: mọi câu ngoài 8 intent bị ép vào một lớp; mục 6 đo hệ quả và mục 8 tóm tắt cách giảm.

**Metric.**
- **Macro-F1 là metric chính.** Các lớp lệch nhau khoảng 2,4 lần (`cancel_order` 294 mẫu train, `payment_issue` 694), và lỗi ở lớp nhỏ quan trọng ngang lớp lớn. Accuracy dễ bị lớp lớn che lấp.
- **Recall từng lớp và confusion matrix** dùng để thấy cặp lớp nào hay nhầm.
- **Latency p50/p95** cho API, vì gợi ý phải xuất hiện gần như ngay khi nhân viên mở tin nhắn.

Lợi ích nghiệp vụ (thời gian tiết kiệm mỗi ticket) chưa đo được nếu không có thử nghiệm với người dùng thật. Đây là giả thuyết, không phải kết quả.

## 2. Dữ liệu

**Nguồn.** Bitext Customer Support dataset, revision `430d1a89…`: 26.872 dòng, 27 intent. Bitext là dữ liệu hybrid: câu seed thật được mở rộng bằng NLG và có curator duyệt. Vì vậy dữ liệu sạch và nhiều biến thể, nhưng mang dấu template rõ.

**Lọc.**

| Bước | Số dòng |
|---|---:|
| 8 intent trong phạm vi | 7.956 |
| Sau loại trùng (NFKC, lowercase, thay placeholder `{{Order Number}}`, chuẩn hóa khoảng trắng) | 6.659 |

Text gốc được giữ nguyên làm input, kể cả lỗi chính tả và khẩu ngữ, để model học được độ bền.

**Chia tập theo nhóm gần trùng.** Bitext có nhiều câu chỉ khác nhau vài ký tự. Chia ngẫu nhiên theo câu sẽ đưa "anh em sinh đôi" vào cả train và test, làm điểm test bị thổi phồng. Quy trình chia:

1. Nối các cặp có cosine TF-IDF ký tự 3–5 gram ≥ 0,90 thành connected components. Kết quả: 4.137 nhóm, nhóm lớn nhất 39 câu.
2. Chia theo nhóm, phân tầng theo lớp, tỉ lệ khoảng 70/15/15, seed 20261123.

Kết quả: train / validation / test = 4.656 / 1.002 / 1.001, không có nhóm nào nằm ở hai split. TF-IDF này chỉ dùng để chia tập, không dùng làm đặc trưng model.

**Mất cân bằng lớp.** Lớp nhỏ nhất (`cancel_order`, 294) bằng khoảng 42% lớp lớn nhất (`payment_issue`, 694). Mức lệch này vừa phải, nên tôi không oversample hay đặt class weight mà dùng macro-F1 để theo dõi lớp nhỏ. Kết quả xác nhận lựa chọn này: trên test, `cancel_order` đạt recall 63/63, và hai lỗi test đều đi theo chiều ngược lại (`track_order` bị đoán thành `cancel_order`).

**Augmentation.** Bitext đã có sẵn biến thể typo, viết tắt và khẩu ngữ, nên augmentation ngẫu nhiên kiểu EDA (đổi từ, xóa từ, chèn typo) gần như không thêm thông tin. Thay vào đó, tôi bổ sung có mục tiêu: 40 câu (5 câu mỗi lớp) nhắm đúng ba nhóm lỗi tìm được ở bước phân tích (mục 4):
- paraphrase xa template,
- câu phủ định,
- ranh giới ba intent hoàn tiền.

Câu được sinh bằng LLM, kiểm tra không trùng nguyên văn với train, validation và bộ kiểm thử hành vi, và không đọc test. Mỗi câu chỉ thêm một lần, không nhân bản. Tác động được đo bằng thí nghiệm đối chứng ở mục 5.

Chi tiết kiểm định dữ liệu: [DATA_REVIEW](../reports/DATA_REVIEW.md).

## 3. Phương pháp

**Thứ tự thử.** Tôi đi từ đơn giản đến phức tạp để mỗi bước có mốc so sánh:

1. **Word TF-IDF + Logistic Regression.** Baseline nhanh, dễ giải thích, cho biết bài toán khó đến đâu.
2. **Character TF-IDF** (ablation). Lỗi baseline tập trung ở từ sai chính tả, nên giả thuyết là n-gram ký tự sẽ bền hơn.
3. **BERT-Tiny** (2 tầng, 4,4M tham số). Kiểm tra xem một encoder pretrained rất nhỏ, chạy được trên CPU, đã đủ hiểu ngữ cảnh hay chưa.
4. **BERT-base-uncased** (110M tham số). Model chính.

**Vì sao chọn BERT-base-uncased.**
- Dữ liệu tiếng Anh, câu ngắn (không câu nào vượt 96 token). Một encoder cỡ base là đủ, không cần model sinh văn bản cho bài toán phân loại đóng.
- Tin nhắn chat viết hoa/thường tùy tiện, nên bản uncased tránh việc chữ hoa làm phân mảnh từ vựng.
- Fine-tune vừa một GPU T4 miễn phí trên Colab (peak 1,66 GiB VRAM). Inference trên CPU khoảng 120 ms mỗi request, chấp nhận được cho công cụ hỗ trợ nhân viên.
- BERT-Tiny thua cả character baseline trên bộ kiểm thử hành vi (11/24 so với 14/24). Encoder phải đủ lớn mới học được ngữ cảnh như phủ định và paraphrase.

**Cấu hình fine-tune.**

| Tham số | Giá trị |
|---|---|
| Revision | `86b5e093…` |
| Optimizer | AdamW, LR 2e-5, weight decay 0,01, warm-up 10% |
| Batch / max length | 16 / 96 |
| Precision | FP16 trên T4 |
| Seed | 20261123 |
| Lịch train | 873 optimizer steps (khoảng 3 epoch), đánh giá và lưu checkpoint mỗi 291 steps |
| Chọn checkpoint | macro-F1 validation |

Mỗi run lưu config, hash code và dữ liệu, `history.json`, `console.log` (log thật từ Colab) và manifest SHA-256 của trọng số trong `reports/experiments/<run>/`.

**Kết quả validation.**

| Model | Validation macro-F1 | Bộ hành vi (24 câu đơn intent) |
|---|---:|---:|
| Word TF-IDF + LR | 0,98282 | 13/24 |
| Character TF-IDF + LR | 0,99087 | 14/24 |
| BERT-Tiny | 0,98376 | 11/24 |
| BERT-base v1 | 0,99915 | 15/24 |

Validation gần trần với mọi model, nên không phân biệt được chúng. Đây là lý do tôi xây thêm bộ kiểm thử hành vi: 36 câu tự soạn gồm paraphrase, typo, phủ định, câu mơ hồ, ngoài phạm vi và nhiều intent. Bộ này đo đúng thứ validation Bitext không đo được.

**Ablation có kiểm soát (word → character n-gram).** Giữ nguyên split, classifier, `min_df`, C và seed; chỉ đổi analyzer.
- Macro-F1 validation: 98,28% → 99,09%.
- Sửa 8 lỗi (cả 6 lỗi `cancel_order` sai chính tả), phát sinh 2 lỗi mới (câu "i dont want order …" bị chọn `track_order`).
- Đánh đổi: thời gian fit 0,16 s → 0,56 s, số feature 1.621 → 3.702.

Chi tiết: [ablation_char_v1](../reports/experiments/ablation_char_v1/REVIEW.md).

## 4. Đánh giá và phân tích lỗi

**Kết quả của model đã chọn (BERT-base augmentation v2).**

| Bộ đánh giá | Kết quả | Đo cái gì |
|---|---|---|
| Test Bitext | 999/1.001 · accuracy 99,80% · macro-F1 0,99694 | Phân loại trong cùng phân bố với train |
| Challenge set, 48 câu đơn intent | 40/48 · accuracy 83,33% · macro-F1 0,83258 | Cách diễn đạt mới, phủ định, ranh giới hoàn tiền |
| Câu phủ định trong challenge | 11/16 | Hiểu "không muốn X, chỉ muốn Y" |

Challenge set gồm 80 tình huống tổng hợp, nhãn được chốt và khóa hash trước khi chạy model. 32 tình huống còn lại (mơ hồ, ngoài phạm vi, nhiều intent) không tính vào accuracy vì classifier đóng không có hành động "hỏi lại" hay "từ chối". Tôi dùng chúng để đo một hành vi khác: **cả hai model trả score ≥ 0,9 cho 18/32 tình huống này**. Nghĩa là một ngưỡng confidence đơn giản không đủ để lọc câu model không nên trả lời.

**Các nhóm lỗi lặp lại.** Tôi đọc từng lỗi qua các vòng baseline → BERT → challenge → test:

| Nhóm lỗi | Ví dụ | Nhận định |
|---|---|---|
| Typo, dính từ ở từ khóa chính | `how can i tfack purchase {{Order Number}}` → `cancel_order` (cả 2 lỗi test) | Giả thuyết: khi từ khóa "track" bị viết sai, model bám vào "purchase/order", vốn hay xuất hiện ở lớp hủy đơn. Chưa có thí nghiệm sửa chính tả đối chứng để xác nhận. Character n-gram sửa được ở baseline; BERT vẫn còn với typo nặng. |
| Phủ định | "Do not cancel my order. I only want to know where it is." → `cancel_order`, score 0,99 | Model nhận từ khóa "cancel" mà bỏ qua "do not". Không cải thiện sau augmentation (11/16 trước và sau). |
| Ranh giới hoàn tiền | "are charges of services refundable" → `payment_issue` | Hỏi điều kiện (`check_refund_policy`) dễ nhầm với yêu cầu (`get_refund`) và với thanh toán. |
| Paraphrase xa template | "Checkout failed after I entered my card details." → `change_shipping_address` | Câu không chứa từ khóa thường gặp trong Bitext. |
| Score cao trên câu sai | 5 lỗi phủ định trên challenge có score 0,74–0,99; 4/5 lỗi trên 0,85 | Softmax chưa hiệu chỉnh; không dùng score làm ngưỡng tự động hóa. |
| Lối tắt "order" → hủy/theo dõi đơn | "I was charged twice for order 48213" → `cancel_order` | Trong train, placeholder `{{Order Number}}` và từ "order" chỉ xuất hiện ở `cancel_order` và `track_order`. Câu hoàn tiền, thanh toán, gặp nhân viên có kèm mã đơn bị kéo về hai lớp này (probe ở dưới). |

Điểm chung: model học từ khóa và template rất tốt (nên test Bitext gần 100%), nhưng chưa học quan hệ ngữ nghĩa giữa các vế câu. Chênh lệch 99,8% so với 83,3% chính là khoảng cách giữa "cùng phân bố" và "cách nói mới".

**Kiểm tra thêm sau khi chốt model** (notebook 09, cấu hình chốt trước trong `configs/calibration_v1.json`, không đọc test, không train lại):

- **Mã đơn thật thay placeholder.** 16 câu tự viết × 4 biến thể mã đơn. Với `{{Order Number}}`, model chỉ đúng 6/16: cả 10 câu hoàn tiền, thanh toán, gặp nhân viên bị đoán hủy hoặc theo dõi đơn. Với mã thật (`48213`, `A-7731`, `#100245678`), model đúng 10–11/16, và chỉ 9–10/16 câu giữ nguyên dự đoán so với bản placeholder. Đây là lối tắt học từ dữ liệu: test Bitext có cùng thiên lệch nên không phát hiện được, và là rủi ro chuyển nhầm bộ phận khi khách thật kèm mã đơn.
- **Hiệu chỉnh score.** Temperature fit trên validation ra T = 0,636: model hơi thiếu tự tin trên validation. ECE validation giảm 0,0045 → 0,0014, nhưng ECE challenge tăng 0,112 → 0,135. T học trên dữ liệu cùng phân bố không chuyển sang được cách nói mới, nên không áp vào API.
- **Tách câu ngoài phạm vi bằng score.** AUROC 0,70 (ngẫu nhiên là 0,5). Ngưỡng 0,9 giữ 36/48 câu đúng phạm vi nhưng vẫn để lọt 10/22 câu mơ hồ/ngoài phạm vi; câu nhiều intent còn có score trung bình cao hơn câu đúng phạm vi.

Chi tiết: [test](../reports/experiments/test_final_v1/REVIEW.md), [challenge](../reports/experiments/challenge_v1/REVIEW.md), [behavior](../reports/experiments/behavior_v1/REVIEW.md), [calibration và probe](../reports/experiments/calibration_v1/REVIEW.md).

## 5. Cải tiến dựa trên lỗi

**Vòng lặp cải tiến.**

| Vòng | Lỗi quan sát | Can thiệp | Kết quả |
|---|---|---|---|
| 1 | Baseline sai từ khóa sai chính tả | Word → character n-gram | Macro-F1 validation +0,81 điểm; hết lỗi typo `cancel_order` |
| 2 | Validation gần trần, không phân biệt được model | Xây bộ kiểm thử hành vi 36 câu | Thấy rõ lỗi phủ định và paraphrase mà validation che |
| 3 | Lỗi paraphrase và ranh giới hoàn tiền trên BERT-base | Thêm 40 câu train có mục tiêu (thí nghiệm dưới) | Challenge 36 → 40/48 |
| 4 | Phủ định không cải thiện; score cao trên câu sai | Không tự động hóa; bắt buộc người xác nhận trong API | Ghi thành hướng tiếp theo |

**Thí nghiệm đối chứng (vòng 3).** Hai run BERT-base khởi tạo từ cùng pretrained revision, cùng seed, LR, batch và đúng 873 optimizer steps. Biến duy nhất là thành phần dữ liệu: control 4.656 câu, treatment 4.696 câu. Vì cùng số bước nên số epoch thực tế là 3,00 và 2,97. Tôi chạy lại control trong cùng môi trường thay vì so với run v1 cũ, để loại khác biệt do phiên bản thư viện.

| Chỉ số | Control v2 | Augmentation v2 |
|---|---:|---:|
| Macro-F1 validation | 99,92% | 99,85% |
| Bộ hành vi (24 câu) | 15/24 | 18/24 |
| Challenge (48 câu) | 36/48 | 40/48 |
| Macro-F1 challenge | 0,7019 | 0,8326 |
| Recall `track_order` (challenge) | 0/6 | 4/6 |
| Recall `check_refund_policy` (challenge) | 6/6 | 4/6 |
| Phủ định (challenge) | 11/16 | 11/16 |

So từng câu trên challenge:
- **Được:** sửa 6 lỗi, chủ yếu cách hỏi trạng thái giao hàng.
- **Mất:** phát sinh 2 lỗi mới, đều ở `check_refund_policy`.
- **Không đổi:** phủ định.

Trên validation, cả hai cùng đúng 1.001/1.002 câu; macro-F1 lệch 0,07 điểm chỉ vì câu sai rơi vào lớp khác. Trên challenge, augmentation tăng rõ. Tôi chọn augmentation v2 và chỉ sau đó mới chạy test một lần.

Giới hạn của kết luận: một seed, mỗi intent chỉ 6 câu challenge, nên chưa đủ để khẳng định ý nghĩa thống kê. Hai model chỉ khác nhau ở 8 câu (6 câu control sai và augmentation đúng, 2 câu ngược lại); kiểm định McNemar chính xác hai phía cho p ≈ 0,29. Bộ hành vi đã được dùng để thiết kế dữ liệu bổ sung, nên điểm 18/24 chỉ mang tính chẩn đoán. Challenge set được xây sau và không trùng nguyên văn với 40 câu train mới, nhưng cùng dựa trên các nhóm lỗi đã biết, nên vẫn chưa phải bộ kiểm thử độc lập hoàn toàn.

## 6. Đóng góp riêng và hướng tiếp theo

**Những gì tự thiết kế thêm ngoài bài giảng.**
1. **Chia tập theo connected components gần trùng** thay vì chia ngẫu nhiên. Cách này tránh rò rỉ giữa các câu gần như giống nhau trong dữ liệu sinh bằng template.
2. **Hai tầng đánh giá:** test cùng phân bố và challenge set có nhãn khóa hash trước inference, kèm 32 tình huống "không nên phân loại". Nhờ vậy thấy được khoảng cách 99,8% so với 83,3% mà một con số tổng sẽ che mất.
3. **Phân tích "sai mà tự tin".** Đo tỉ lệ câu ngoài khả năng của model vẫn có score ≥ 0,9 (18/32). Đây là lý do thiết kế sản phẩm theo hướng người xác nhận thay vì đặt ngưỡng tự động.
4. **Giao diện có vòng xác nhận.** Web cho phép nhân viên chọn cả các nhãn ngoài classifier (`needs_clarification`, `out_of_scope`, `multiple_intents`). Đây là bước đầu để thu dữ liệu cho các hành vi model chưa có.
5. **Nhìn lại bằng góc vận hành: chuyển đúng bộ phận.** Ở trung tâm hỗ trợ, tin nhắn trước hết được chuyển vào hàng chờ của bộ phận phụ trách. Tôi gộp 8 intent thành 4 bộ phận (đơn hàng và vận chuyển, hoàn tiền, thanh toán, chăm sóc khách hàng chung), chốt cách gộp trong `configs/routing_v1.json` trước khi đếm, rồi tính lại trên dự đoán đã lưu, không chạy lại model.

| Bộ | Intent đúng | Bộ phận đúng |
|---|---:|---:|
| Test | 999/1.001 | 1.001/1.001 |
| Challenge, 48 câu | 40/48 | 46/48 |
| Challenge, câu phủ định | 11/16 | 14/16 |

6/8 lỗi intent trên challenge vẫn đến đúng bộ phận, kể cả câu "Do not cancel my order…". Hai câu chuyển sai đều là câu phủ định nhắc tới bộ phận khác. Điểm yếu chuyển sang chỗ khác: 21/22 câu mơ hồ hoặc ngoài phạm vi vẫn bị đẩy vào một bộ phận chuyên môn thay vì hàng chờ chung, và ngưỡng score 0,9 chỉ giảm còn 12/22. Từ đó, thiết kế phù hợp cho doanh nghiệp là hai tầng: tự động chuyển bộ phận cho câu trong phạm vi, gợi ý intent có người xác nhận trong từng bộ phận, và cần thêm lớp "cần phân loại thủ công" trước khi bật tự động chuyển. Chi tiết: [routing_v1](../reports/experiments/routing_v1/REVIEW.md).

**Hướng tiếp theo.**
- **Phủ định:** thêm dữ liệu cặp đối lập ("cancel" / "do not cancel, just track"), hoặc thử NLI-style auxiliary task. Đánh giá trên một development set mới, không dùng lại challenge v1.
- **Lối tắt "order":** bổ sung câu nhắc mã đơn cho mọi intent và thay mã đơn bằng token trung tính ở cả train lẫn inference, rồi đo lại bằng probe mã đơn.
- **Abstention:** temperature scaling trên validation không giúp được trên cách nói mới (mục 4). Cần một development set có cách nói mới để hiệu chỉnh, hoặc một phương pháp phát hiện ngoài phạm vi riêng, trước khi đặt ngưỡng "chuyển người".
- **Ngoài phạm vi và nhiều intent:** thêm lớp `other` (vào hàng chờ chung) hoặc chuyển sang multi-label với sigmoid. Đây là điều kiện để bật tự động chuyển bộ phận (điểm 5 ở trên).
- **Tối ưu triển khai:** INT8 đã nhanh hơn khoảng 3 lần (mục 7) nhưng lệch ở ranh giới hoàn tiền. Bước tiếp theo là đánh giá INT8 trên một development set mới, hoặc thử quantization-aware training hay DistilBERT nếu cần chạy CPU nhanh hơn mà không mất chất lượng.
- **Lộ trình nâng giá trị thương mại.** Gợi ý intent một mình tiết kiệm ít, vì phân loại là việc người làm nhanh; phần tốn thời gian là tra cứu, soạn trả lời và xử lý. Thứ tự đề xuất:
  1. Tự trả lời các intent chỉ hỏi thông tin (`track_order`, `track_refund`, `check_refund_policy`) bằng dữ liệu đơn hoặc chính sách; khách luôn có nút gặp người. Các intent có thao tác (hủy, đổi địa chỉ, hoàn tiền, thanh toán) vẫn qua người duyệt.
  2. Trích mã đơn, số tiền khỏi tin nhắn, kéo sẵn dữ liệu đơn và điền sẵn biểu mẫu thao tác để nhân viên chỉ duyệt. Thay mã đơn bằng token trung tính trước khi phân loại cũng gỡ lối tắt "order".
  3. Soạn sẵn câu trả lời theo intent; ưu tiên tin khẩn (trừ tiền hai lần, lỗi thanh toán).
  4. Thêm lớp `other` từ 19 intent còn lại của Bitext để câu ngoài phạm vi vào hàng chờ chung; chỉ bật tự xử lý khi score đã được hiệu chỉnh trên một development set có cách nói mới.
  Đo bằng tỉ lệ tin không cần người, thời gian xử lý mỗi ticket, thời gian phản hồi đầu tiên và tỉ lệ chuyển nhầm, trong một thử nghiệm có và không có hệ thống.
- **Dữ liệu thật:** thu tin nhắn có sự đồng ý, nhãn do hai người gán độc lập, đo thời gian xử lý có và không có gợi ý.

## 7. Triển khai

**Kiến trúc.** FastAPI phục vụ `/health`, `/predict`, các endpoint help desk (`/tickets`, chuyển bộ phận, xác nhận, `/feedback.jsonl`) và trang web tĩnh trên cùng server. Sơ đồ: [architecture.md](architecture.md).

**Help desk mô phỏng (theo phân tích chuyển bộ phận ở mục 6).** Web mô phỏng 4 tài khoản bộ phận. Tin nhắn khách gửi qua `POST /tickets` được phân loại rồi tự chuyển đến bộ phận có tổng xác suất cao nhất. Trong hộp thư, nhân viên xác nhận intent thuộc bộ phận mình; tin không thuộc phạm vi thì bấm chuyển sang một trong ba bộ phận còn lại kèm lý do (sai bộ phận, ngoài phạm vi, nhiều yêu cầu, cần hỏi lại). Trên challenge, top-1 đúng 40/48 nhưng top-3 chứa intent đúng ở cả 48/48 câu (top-2: 47/48), nên khi model sai nhân viên thường sửa bằng một lựa chọn. Mỗi lần chuyển (`misroute`) hay sửa intent (`intent_correction`) được ghi thành báo lỗi, tải về dạng JSONL để rà soát nhãn và bổ sung dữ liệu train. Đây là vòng thu dữ liệu cho chính những điểm yếu đã đo: câu phủ định, câu ngoài phạm vi và câu mơ hồ. Không đặt ngưỡng tự động đưa vào hàng chờ chung, vì score không tách được câu mơ hồ với câu đúng phạm vi (mục 4).

**Khi khởi động,** API đọc `COMPLETE.json` của run, so SHA-256 từng tệp trọng số với manifest và với `configs/test_final_v1.json`. Sai phiên bản thì không khởi động. Model chỉ được nạp một lần.

**Mỗi request:**
- Input phải là chuỗi không rỗng, tối đa 2.000 ký tự; vi phạm trả HTTP 422.
- Tokenizer cắt ở 96 token và trả cờ `truncated` nếu có cắt.
- Response gồm top-3 intent, bộ phận phụ trách và điểm bộ phận, `model_version`, `server_ms`, và hai trường cố định `requires_human_confirmation=true`, `action_executed=false`.
- Inference được tuần tự hóa bằng lock vì chạy một process.

**Đo tốc độ** (CPU Colab): 5 request warm-up, rồi 30 request tuần tự trên 3 câu cố định.

| | p50 | p95 |
|---|---:|---:|
| HTTP loopback | 119,55 ms | 131,61 ms |
| Thời gian xử lý trong server | 116,77 ms | 128,60 ms |

Khoảng 98% thời gian nằm trong server (tokenize và forward pass), tầng HTTP chỉ thêm khoảng 3 ms, nên muốn nhanh hơn phải tối ưu model (ONNX/INT8, model nhỏ hơn) chứ không phải tầng HTTP. Số đo chưa gồm mạng từ trình duyệt đến Colab, cold-start hay tải đồng thời.

**Export ONNX và thử INT8.** Notebook 08 export model đã chọn sang ONNX opset 17 (batch và độ dài câu động) và tạo bản INT8 bằng dynamic quantization. Tiêu chí đạt được chốt trong `configs/onnx_v1.json` trước khi export; parity chạy trên validation và challenge, không đọc test.

| CPU 2 luồng, 30 lượt | PyTorch FP32 | ONNX FP32 | ONNX INT8 |
|---|---:|---:|---:|
| Kích thước | 417,7 MiB | 417,9 MiB | 105,1 MiB |
| p50 (tokenize + forward) | 105,82 ms | 115,87 ms | 34,12 ms |
| Nhãn trùng PyTorch, validation | | 100% | 99,80% |
| Validation macro-F1 | 0,99847 | 0,99847 | 0,99673 |
| Challenge, đúng / 48 | 40 | 40 | 39 |

- **ONNX FP32 khớp số học:** logit lệch tối đa 8,8 × 10⁻⁶ (ngưỡng 0,001), nhãn trùng 100% trên cả hai bộ. Trên CPU này ONNX FP32 không nhanh hơn PyTorch ở p50.
- **INT8 đạt tiêu chí chốt trước** (nhãn trùng ≥ 99%, macro-F1 validation giảm ≤ 0,005), nhỏ hơn khoảng 4 lần và nhanh hơn khoảng 3,1 lần. Nhưng trên challenge, INT8 đổi nhãn 4/80 tình huống, mất 1 câu đúng; các thay đổi rơi vào ranh giới hoàn tiền và theo dõi đơn, đúng nhóm model vốn yếu.
- **Quyết định:** API giữ PyTorch FP32, vì latency khoảng 120 ms đã đủ cho công cụ gợi ý có người xác nhận. INT8 dành cho trường hợp cần chạy trên CPU yếu, sau khi đánh giá lại trên development set mới.

Chi tiết: [onnx_v1](../reports/experiments/onnx_v1/REVIEW.md).

**Kiểm thử.** `tests/test_api.py` kiểm contract của API bằng predictor giả: input hợp lệ, 5 dạng input lỗi trả 422, `/health`, trang web và luồng help desk (tạo, chuyển, xác nhận, báo lỗi, các mã lỗi 404/409/422). `tests/test_routing.py` kiểm logic chuyển bộ phận không cần FastAPI. Phép kiểm với model thật nằm trong `reports/experiments/demo_v1/benchmark.json`.

**Bảo mật và dữ liệu.** `/predict` không lưu nội dung tin nhắn. Hàng chờ và báo lỗi của help desk nằm trong bộ nhớ một process (tối đa 500 tin), mất khi tắt server; ghi ra đĩa chỉ khi đặt `FEEDBACK_LOG`. Chưa có authentication, phân quyền theo tài khoản và rate limiting, nên demo chỉ chạy trong môi trường kiểm soát.

## 8. Quyết định chính và đánh đổi

| Quyết định | Vì sao | Cái giá | Tối ưu hoặc giảm thiểu |
|---|---|---|---|
| 8/27 intent, giữ ranh giới khó | Bám vòng đời đơn; phân tích lỗi có ý nghĩa | Câu ngoài phạm vi bị ép vào 8 lớp (21/22 chuyển nhầm bộ phận) | Nhân viên chuyển lại và báo lỗi; lớp `other` là bước tiếp theo |
| Chia theo nhóm gần trùng | Tránh rò rỉ câu gần giống nhau giữa train và test | Thêm một bước tiền xử lý; điểm test không so trực tiếp được với các kết quả chia ngẫu nhiên | Kiểm chứng: không nhóm nào nằm ở hai split; split khóa SHA-256 |
| BERT-base thay vì TF-IDF | Bộ hành vi 15–18/24 so với 14/24; hiểu ngữ cảnh tốt hơn | 418 MiB, khoảng 106 ms/câu trên CPU, cần GPU để train | ONNX khớp số học; INT8 nhanh 3 lần nhưng lệch ở ranh giới hoàn tiền nên giữ FP32 |
| +40 câu theo nhóm lỗi | `track_order` trên challenge 0/6 → 4/6 | Phát sinh 2 lỗi mới; phủ định không đổi | Thí nghiệm đối chứng cùng seed và số bước; chọn trên validation + challenge |
| Người xác nhận, hiển thị top-3 | 18/32 câu không nên phân loại vẫn có score ≥ 0,9; hiệu chỉnh trên validation không chuyển sang cách nói mới | Tốn công nhân viên | Tự chuyển bộ phận (46/48 đúng); top-3 chứa intent đúng 48/48; lộ trình tự trả lời ở mục 6 |
| Test chạy một lần | Con số không bị tối ưu theo test | Không tinh chỉnh tiếp trên test | Challenge set, probe mã đơn và phân tích bộ phận để tìm lỗi |

## 9. Kết luận

- Pipeline đầy đủ và tái lập được: dữ liệu khóa hash, chia tập chống rò rỉ, baseline, ablation, thí nghiệm đối chứng, test chạy một lần, export ONNX có kiểm parity, API và help desk có kiểm thử.
- Model đạt gần trần trên dữ liệu cùng nguồn (999/1.001) nhưng còn yếu với cách nói mới (40/48), câu phủ định và câu ngoài phạm vi. Hai lối tắt quan trọng được tìm ra bằng kiểm thử hành vi và probe: bám từ khóa bỏ qua phủ định, và "order" → hủy/theo dõi đơn.
- Nhìn theo vận hành, phần lớn lỗi intent vẫn đến đúng bộ phận (46/48), nên thiết kế hai tầng (model chuyển bộ phận, nhân viên xác nhận intent, lỗi được ghi lại để train tiếp) là cách đưa model này vào dùng an toàn.
- Việc tiếp theo có giá trị nhất là dữ liệu: câu có mã đơn cho mọi intent, cặp câu phủ định, lớp "cần phân loại thủ công", và một development set có cách nói mới để hiệu chỉnh score.
