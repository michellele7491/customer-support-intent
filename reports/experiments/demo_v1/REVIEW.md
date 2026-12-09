# API demo v1: latency và kiểm tra chức năng

> Bản v1 chỉ gợi ý intent. Bản hiện tại của `app/` thêm chuyển bộ phận và help desk mô phỏng, nên hash mã nguồn ghi trong `benchmark.json` là của bản v1. Số đo của bản mới: chạy lại notebook 07 (`demo_v2`).

## Thiết lập

Notebook 07 chạy FastAPI với model `bert_base_aug_v2` (phiên bản `5c99c51267a6`) trên CPU Colab, Python 3.13.18. `benchmark.json` ghi SHA-256 của `app/main.py`, `app/static/index.html` và `configs/test_final_v1.json` tại thời điểm đo, khớp với mã nguồn trong repository.

## Latency

5 request warm-up, rồi 30 request tuần tự xoay vòng 3 câu:
- "Where is my order?"
- "Please help me request a refund."
- "I do not want to cancel my order. Where is it?"

| | p50 | p95 (nearest-rank) |
|---|---:|---:|
| HTTP loopback | 119,55 ms | 131,61 ms |
| Trong server (`server_ms`) | 116,77 ms | 128,60 ms |

Cả 30 response đều trả cùng `model_version`. Median và p95 được tính lại từ 30 số đo thô và khớp với báo cáo.

Tầng HTTP chỉ thêm khoảng 3 ms; phần còn lại là tokenize và forward pass của BERT-base trên CPU. Muốn giảm latency phải tối ưu model (ONNX Runtime, INT8, model nhỏ hơn), không phải tầng API.

Số đo không gồm: mạng từ trình duyệt qua proxy Colab, cold-start, tải đồng thời. Thông tin CPU chi tiết không được ghi lại trong lượt này.

## Kiểm tra input lỗi

Chuỗi rỗng, chuỗi chỉ có khoảng trắng và chuỗi dài hơn 2.000 ký tự đều trả HTTP 422.

## Kiểm tra trên web

Ảnh chụp giao diện khi chạy cho thấy:
- Dự đoán đúng với câu hủy đơn và câu lỗi thanh toán.
- Dự đoán sai với câu phủ định, câu mơ hồ và câu ngoài phạm vi; các câu này đúng là lý do cần bước xác nhận.

Thao tác xác nhận/sửa intent chỉ cập nhật trạng thái trong trang, không gửi về server và không thực hiện giao dịch.
