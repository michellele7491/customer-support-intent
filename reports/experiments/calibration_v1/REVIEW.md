# Calibration v1: hiệu chỉnh score, tách câu ngoài phạm vi và probe mã đơn thật

## Thiết lập

Notebook 09 chạy `scripts/calibrate_and_probe.py` trên model đã chọn `bert_base_aug_v2` (CPU Colab, torch 2.14.1, transformers 4.57.6). Mọi lựa chọn được chốt trước trong `configs/calibration_v1.json`: temperature T chỉ fit trên validation; challenge v1 và probe chỉ dùng để báo cáo; test không được đọc. SHA-256 của script, config và tệp probe trong `spec.json` khớp với repository; hash các tệp kết quả khớp `COMPLETE.json`. Không train lại model.

## 1. Temperature scaling

T fit trên validation bằng NLL: **T = 0,636** (< 1). Trên validation, model đang hơi *thiếu* tự tin so với độ chính xác 99,9%, nên phép hiệu chỉnh làm score cao hơn.

| Bộ | Accuracy | ECE trước | ECE sau | NLL trước | NLL sau | Score TB trước → sau |
|---|---:|---:|---:|---:|---:|---|
| Validation (1.002) | 99,90% | 0,0045 | 0,0014 | 0,0058 | 0,0025 | 0,996 → 0,999 |
| Challenge, câu một intent (48) | 83,33% | 0,112 | 0,135 | 0,494 | 0,667 | 0,915 → 0,956 |

- Trên validation, hiệu chỉnh tốt hơn, nhưng validation đã gần trần nên gần như không còn gì để hiệu chỉnh.
- Trên challenge (cách nói mới), hiệu chỉnh làm **xấu hơn**: score tăng trong khi chỉ đúng 83%. T học từ dữ liệu cùng phân bố không chuyển sang được dữ liệu lệch phân bố.
- **Quyết định:** không áp T vào API. Muốn hiệu chỉnh có ích cần một development set có cách nói mới (không dùng lại challenge v1 để fit).

## 2. Tách câu trong phạm vi với câu mơ hồ / ngoài phạm vi

Score là xác suất cao nhất. 48 câu một intent so với 22 câu mơ hồ hoặc ngoài phạm vi; 10 câu nhiều intent báo riêng.

| | AUROC | Score TB: trong phạm vi | mơ hồ/ngoài phạm vi | nhiều intent |
|---|---:|---:|---:|---:|
| Trước hiệu chỉnh | 0,698 | 0,915 | 0,812 | 0,952 |
| Sau hiệu chỉnh | 0,688 | 0,956 | 0,892 | 0,990 |

Số câu có score ≥ ngưỡng (trước hiệu chỉnh): ngưỡng 0,9 giữ 36/48 câu trong phạm vi nhưng vẫn để lọt 10/22 câu mơ hồ/ngoài phạm vi và 8/10 câu nhiều intent. Score tách được một phần (AUROC 0,70, ngẫu nhiên là 0,5) nhưng không đủ để làm ngưỡng tự động; câu nhiều intent còn có score cao hơn câu đúng phạm vi. Kết luận này củng cố thiết kế hiện tại: nhân viên xác nhận và chuyển lại khi sai.

## 3. Probe: mã đơn thật thay placeholder

16 câu tự viết (2 câu mỗi intent, không trùng Bitext), mỗi câu 4 biến thể chỉ khác ở mã đơn.

| Biến thể | Đúng / 16 | Trùng dự đoán với bản placeholder |
|---|---:|---:|
| `{{Order Number}}` | 6 | 16 |
| `48213` | 10 | 10 |
| `A-7731` | 11 | 10 |
| `#100245678` | 10 | 9 |

- 6 câu thuộc ba intent đơn hàng (hủy, đổi địa chỉ, theo dõi) đúng ở cả 4 biến thể.
- 10 câu còn lại (hoàn tiền, thanh toán, gặp nhân viên) đều nhắc "order …". Với placeholder, cả 10 câu bị đoán thành `cancel_order` hoặc `track_order`. Với mã thật, model đúng thêm 4–5 câu; trong 6 câu còn sai với mã `48213`, 4 câu vẫn bị kéo về hủy hoặc theo dõi đơn. Ví dụ "my payment for order 48213 keeps getting declined" đúng, còn "I was charged twice for order 48213" vẫn bị đoán `cancel_order`.

**Nguyên nhân, kiểm chứng trên train** (`train_order_mentions.json`): trong 4.656 câu train, placeholder `{{Order Number}}` chỉ xuất hiện ở `cancel_order` (272/294 câu) và `track_order` (511/531 câu); từ "order" gần như chỉ có ở hai lớp này (`get_refund` 2%, các lớp khác 0%). Model đã học một **lối tắt từ dữ liệu**: thấy "order" hoặc placeholder là nghiêng về hủy/theo dõi đơn. Test Bitext không phát hiện được vì test có cùng thiên lệch.

**Ý nghĩa vận hành:** khách thật hay kèm mã đơn khi hỏi hoàn tiền hay thanh toán; những tin này có nguy cơ bị chuyển nhầm sang bộ phận đơn hàng. Vòng báo lỗi của help desk sẽ ghi lại đúng loại lỗi này.

**Hướng sửa (chưa làm):** bổ sung dữ liệu có nhắc mã đơn cho mọi intent (counterfactual augmentation), thay mã đơn bằng một token trung tính ở cả train và inference, rồi đánh giá lại bằng chính probe này trên một model mới.

## Giới hạn

Probe chỉ 64 câu do tác giả viết; challenge 48 + 22 câu tổng hợp; một model, một seed. Đây là phép kiểm tra chẩn đoán, không phải đánh giá tổng quát.
