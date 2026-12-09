# Routing v1: từ gợi ý intent sang chuyển đúng bộ phận

## Câu hỏi

Trong vận hành thực tế, việc đầu tiên với một tin nhắn là chuyển nó vào hàng chờ của bộ phận phụ trách; nhân viên bộ phận đó mới xử lý chi tiết. Nếu nhìn bài toán theo cách này, các lỗi của classifier 8 intent nguy hiểm đến đâu?

## Thiết kế

Không train hay chạy lại model. Script `scripts/analyze_routing.py` đọc dự đoán đã lưu của model đã chọn (`bert_base_aug_v2`) và gộp 8 intent thành 4 bộ phận theo `configs/routing_v1.json`. Cách gộp và quy tắc chấm được chốt trước khi đếm.

| Bộ phận | Intent |
|---|---|
| Đơn hàng và vận chuyển | `cancel_order`, `change_shipping_address`, `track_order` |
| Hoàn tiền | `check_refund_policy`, `get_refund`, `track_refund` |
| Thanh toán | `payment_issue` |
| Chăm sóc khách hàng chung | `contact_human_agent`; nhận cả câu ngoài phạm vi, mơ hồ, score thấp |

- **Quy tắc chuyển:** bộ phận có tổng xác suất softmax cao nhất. Validation chỉ lưu intent top-1 nên dùng bộ phận của intent đó.
- **Câu không phân loại được:** câu mơ hồ và ngoài phạm vi chỉ được tính là đúng nếu vào hàng chờ chung; câu nhiều intent đúng nếu vào hàng chờ chung hoặc một trong các bộ phận liên quan.
- Test không được dùng để ra quyết định nào; chỉ báo cáo.

## Kết quả: câu một intent

| Bộ | Intent đúng | Bộ phận đúng | Lỗi intent vẫn đúng bộ phận |
|---|---:|---:|---:|
| Validation | 1.001/1.002 | 1.002/1.002 | 1/1 |
| Test | 999/1.001 | 1.001/1.001 | 2/2 |
| Challenge (48 câu) | 40/48 | 46/48 | 6/8 |
| Challenge, câu phủ định | 11/16 | 14/16 | |

Macro-F1 theo bộ phận trên challenge: 0,944 (theo intent: 0,833).

- Câu "Do not cancel my order. I only want to know where it is." bị đoán `cancel_order`, nhưng vẫn vào đúng bộ phận đơn hàng. Hai lỗi test (track bị đoán thành cancel) cũng vậy.
- Chỉ 2 câu chuyển sai bộ phận, đều là câu phủ định nhắc tới bộ phận khác:
  - "I have no refund to track. Does your policy cover goods damaged on arrival?" → thanh toán (đúng: hoàn tiền).
  - "Do not change the delivery address. Help me resolve the error when paying." → đơn hàng (đúng: thanh toán).

## Kết quả: câu không nên tự động phân loại (32 tình huống)

| Nhóm | Số câu | Chuyển chấp nhận được | Bị chuyển vào |
|---|---:|---:|---|
| Mơ hồ | 12 | 1 | đơn hàng 7, hoàn tiền 4, chung 1 |
| Ngoài phạm vi | 10 | 0 | đơn hàng 7, hoàn tiền 3 |
| Nhiều intent | 10 | 10 | đơn hàng 5, chung 2, hoàn tiền 2, thanh toán 1 |

Đây là điểm yếu thật của routing: model chỉ có 8 lớp nên câu mơ hồ hoặc ngoài phạm vi vẫn bị đẩy vào một bộ phận chuyên môn, thay vì vào hàng chờ chung.

Thêm ngưỡng score (dưới ngưỡng → hàng chờ chung) chỉ giảm được một phần. Bảng dưới chỉ để mô tả; không chọn ngưỡng trên challenge.

| Ngưỡng | Câu 1 intent: tự chuyển đúng / sai / vào hàng chờ chung | Câu không phân loại được: vào hàng chờ chung / tự chuyển chấp nhận được / tự chuyển sai |
|---:|---|---|
| 0,5 | 46 / 2 / 0 | 3 / 10 / 19 |
| 0,7 | 45 / 2 / 1 | 5 / 10 / 17 |
| 0,9 | 42 / 1 / 5 | 11 / 9 / 12 |

Ở ngưỡng 0,9 vẫn còn 12/22 câu mơ hồ hoặc ngoài phạm vi bị tự chuyển sai, vì score chưa hiệu chỉnh (đã thấy ở mục 4 báo cáo).

## Kết luận cho bài toán doanh nghiệp

- **Tầng 1, chuyển bộ phận:** model hiện tại đã đủ tốt với câu thuộc phạm vi: 46/48 trên challenge và 100% trên test. Phần lớn lỗi intent, kể cả lỗi phủ định, không làm tin nhắn đến sai người.
- **Tầng 2, gợi ý intent trong bộ phận:** giữ như thiết kế hiện tại, nhân viên xác nhận, vì lỗi trong cùng bộ phận (hủy hay theo dõi đơn, ba loại hoàn tiền) vẫn ảnh hưởng thao tác.
- **Điều kiện để tự động chuyển:** cần một lớp "khác / cần phân loại thủ công" hoặc bộ phát hiện ngoài phạm vi, cùng với hiệu chỉnh score. Ngưỡng đơn thuần không đủ.

Giới hạn: challenge chỉ 48 + 32 câu tổng hợp, một model, một seed. Cách gộp bộ phận là giả định hợp lý cho một cửa hàng trực tuyến, chưa đối chiếu với cơ cấu một doanh nghiệp cụ thể.
