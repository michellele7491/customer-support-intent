# Placeholder probe v1

Bitext thay số đơn hàng bằng placeholder `{{Order Number}}`, còn khách thật gõ số cụ thể. Bộ probe này kiểm tra model có đổi dự đoán khi placeholder được thay bằng mã đơn thật hay không.

- 16 câu gốc (2 câu mỗi intent) được viết riêng cho probe, không lấy từ Bitext. Nhãn chốt trước khi chạy model.
- Mỗi câu có 4 biến thể chỉ khác ở mã đơn: `{{Order Number}}`, `48213`, `A-7731`, `#100245678`. Tổng 64 câu.
- Chạy bằng `scripts/calibrate_and_probe.py` (notebook 09). Không dùng để train hay chọn model.

Giới hạn: câu do tác giả viết, số lượng nhỏ; đây là phép kiểm tra độ bền, không phải đánh giá tổng quát.
