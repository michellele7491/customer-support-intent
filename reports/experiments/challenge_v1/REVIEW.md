# Đánh giá trên challenge set v1

## Thiết lập

Hai model v2 (control và augmentation) được chạy trên 80 tình huống của `data/evaluation_v1`. Nhãn đã khóa hash trước inference.
- **48 câu đơn intent** (32 thường, 16 phủ định) được chấm accuracy và macro-F1.
- **32 tình huống** mơ hồ, ngoài phạm vi hoặc nhiều intent được phân tích riêng.

Trước khi dự đoán, script kiểm hash nhãn và trọng số của cả hai model. Accuracy, macro-F1 và confusion matrix được tính lại từ dự đoán từng câu để đối chiếu với `results.json`.

## Kết quả

| Chỉ số | Control v2 | Augmentation v2 |
|---|---:|---:|
| Đúng / 48 | 36 | 40 |
| Accuracy | 75,00% | 83,33% |
| Macro-F1 | 0,7019 | 0,8326 |
| Đơn intent thường | 25/32 | 29/32 |
| Phủ định | 11/16 | 11/16 |
| Recall `track_order` | 0/6 | 4/6 |
| Recall `check_refund_policy` | 6/6 | 4/6 |

So từng câu (`paired.json`): augmentation sửa 6 lỗi, phát sinh 2 lỗi mới, 6 lỗi chung.

## Phân tích

- **Hỏi trạng thái giao hàng:** cải thiện rõ nhất. Control không nhận ra câu `track_order` nào (0/6), chủ yếu nhầm sang `track_refund`. Sau augmentation, recall lên 4/6.
- **Đánh đổi ở hoàn tiền:** hai lỗi mới đều thuộc `check_refund_policy`.
  - "Would an opened package still qualify for money back?" → `get_refund`.
  - "I have no refund to track. Does your policy cover goods damaged on arrival?" → `payment_issue`.

  Ranh giới giữa "hỏi điều kiện" và "mở yêu cầu" vẫn mong manh.
- **Phủ định không đổi (11/16).** Ví dụ: "Do not change the delivery address. Help me resolve the error when paying…" → `change_shipping_address`, score 0,993. Model bám vào cụm hành động được nhắc đến mà bỏ qua "do not".
- **Tự tin sai trên tình huống ngoài khả năng:** cả hai model trả score ≥ 0,9 cho 18/32 tình huống mơ hồ, ngoài phạm vi hoặc nhiều intent. Score cao không phải tín hiệu đủ để tự động xử lý.

Mỗi intent chỉ có 6 câu, nên chênh lệch 4 câu là tín hiệu định hướng, chưa đủ để khẳng định ý nghĩa thống kê.

## Quyết định

- Chọn **augmentation v2** làm model của prototype, kèm điều kiện mọi dự đoán phải được người xác nhận.
- Chạy test một lần với model này: [test_final_v1](../test_final_v1/REVIEW.md).
- Challenge v1 đã được dùng để chọn model, nên từ đây là development set. Các cải tiến tiếp theo (phủ định, hỏi lại, ngoài phạm vi) cần một bộ đánh giá mới.

Môi trường: CPU, không câu nào bị cắt. Thời gian batch 10,61 s (control) và 5,82 s (augmentation) là số đo một lượt không có warm-up, không dùng để so tốc độ hai model.
