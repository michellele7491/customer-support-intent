# Ablation: word n-gram → character n-gram

## Thiết kế

Chỉ thay thành phần biểu diễn: word unigram/bigram → `char_wb` 3–5 gram. Các yếu tố khác giữ nguyên: `min_df=2`, sublinear TF, Logistic Regression `C=1` lbfgs, seed, train và validation. TF-IDF fit chỉ trên train. `scripts/compare_baselines.py` kiểm tra hai run dùng cùng dữ liệu, nhãn, seed và code train trước khi so sánh.

Giả thuyết: n-gram ký tự giữ được tín hiệu của từ khóa bị viết sai (ví dụ "cncel" vẫn chia sẻ "cel", "ncel" với "cancel").

## Kết quả

| Metric | Word | Character |
|---|---:|---:|
| Accuracy | 98,60% | 99,20% |
| Macro-F1 | 98,28% | 99,09% |
| Đúng / 1.002 | 988 | 994 |
| Số feature | 1.621 | 3.702 |
| Thời gian fit | 0,157 s | 0,564 s |
| Predict batch 1.002 câu | 0,015 s | 0,062 s |

## So sánh từng câu

8 câu được sửa, 2 câu mới sai, 6 câu cả hai cùng sai.

- **Được:** cả 6 lỗi `cancel_order` sai chính tả, lỗi *requestreimbursements*, và một câu hỏi chính sách hoàn phí. Giả thuyết về typo được xác nhận trên validation.
- **Mất:** "i dont want order {{Order Number}}" và "i dont want purchase {{Order Number}}" bị chọn `track_order` thay vì `cancel_order`. Giả thuyết: tín hiệu phủ định "dont want" bị loãng giữa rất nhiều n-gram của "order/purchase".
- **Còn lại:** 5 câu hỏi hoàn phí dịch vụ và câu "when can I expect a refund".

## Kết luận

Character n-gram là baseline cổ điển tốt hơn (+0,81 điểm macro-F1), đổi lại fit chậm hơn khoảng 3,6 lần và gấp đôi số feature. Lỗi phủ định xuất hiện ở đây là tín hiệu đầu tiên rằng đặc trưng bề mặt không đủ, và cần encoder có ngữ cảnh. Thời gian là phép đo local một lượt, chỉ dùng để so tương đối.
