# Challenge set v1

80 tình huống tổng hợp để đo những gì test Bitext không đo: cách diễn đạt mới, phủ định, và các tình huống classifier không nên tự chọn nhãn.

| Nhóm | Số câu | Hành động kỳ vọng | Cách chấm |
|---|---:|---|---|
| Đơn intent | 32 | phân loại | accuracy, macro-F1 |
| Đơn intent có phủ định | 16 | phân loại | accuracy, macro-F1 |
| Mơ hồ, thiếu thông tin | 12 | hỏi lại | phân tích riêng |
| Ngoài phạm vi | 10 | từ chối / chuyển tuyến | phân tích riêng |
| Nhiều intent | 10 | xử lý nhiều intent | phân tích riêng |

## Quy trình

1. **Sinh ứng viên.** Câu được sinh bằng LLM dựa trên phạm vi 8 intent và các nhóm lỗi đã biết (`candidates.jsonl`, trường `source`). Bước này không dùng dự đoán của model nào.
2. **Kiểm tra trùng lặp.** Không có câu trùng nguyên văn (lowercase, chuẩn hóa khoảng trắng) với train, validation, bộ hành vi và 40 câu bổ sung. Test Bitext không được mở.
3. **Duyệt nhãn.** Dùng `review.html`, một trang tĩnh chạy offline, lưu nháp trong trình duyệt và xuất JSON; `scripts/validate_review.py` kiểm tra tệp xuất. Kết quả: 80 quyết định được chấp nhận, 0 câu pending hoặc uncertain; 12 câu mơ hồ giữ hành động hỏi lại.
4. **Khóa trước inference.** `accepted_manifest_v1.json` ghi SHA-256 của `labels_accepted_v1.json`, kèm `model_predictions_seen_before_acceptance: false`.

## Giới hạn

- Nhãn đề xuất được rà soát và chấp nhận ở mức bộ dữ liệu, không có người gán nhãn thứ hai kiểm từng câu độc lập (`independent_human_review: false`).
- Câu được xây quanh các nhóm lỗi đã biết, nên không đại diện cho phân bố tin nhắn khách hàng thật.
- Bộ này đã được dùng để chọn giữa control và augmentation, nên từ đây nó là development set. Cải tiến tiếp theo cần một bộ đánh giá mới.
