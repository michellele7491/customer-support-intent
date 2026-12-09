# ONNX v1: export, kiểm parity và thử INT8

## Thiết lập

Notebook 08 export model đã chọn `bert_base_aug_v2` (SHA-256 `5c99c512…`) sang ONNX opset 17 với batch và độ dài câu động, sau đó tạo thêm bản INT8 bằng dynamic quantization của ONNX Runtime. Môi trường: Colab CPU x86_64, 2 luồng, Python 3.13.18, torch 2.14.1+cpu, transformers 4.57.6, onnx 1.23.2, onnxruntime 1.32.0 (`environment.json`).

Tiêu chí đạt được ghi vào `configs/onnx_v1.json` trước khi export. Parity chạy trên validation (1.002 câu) và challenge v1 (80 tình huống); split test không được đọc (`test_accessed: false`). SHA-256 của `scripts/export_onnx.py` trong `spec.json` khớp với mã nguồn trong repository; hash các tệp kết quả khớp `COMPLETE.json`. Hai tệp `.onnx` không được commit.

## Kiểm tra theo tiêu chí chốt trước

| Tiêu chí | Ngưỡng | Kết quả | Đạt |
|---|---:|---:|:---:|
| ONNX FP32: logit lệch tối đa so với PyTorch | ≤ 0,001 | 8,8 × 10⁻⁶ | ✓ |
| ONNX FP32: tỉ lệ nhãn trùng PyTorch | 100% | 100% (validation và challenge) | ✓ |
| INT8: tỉ lệ nhãn trùng trên validation | ≥ 99% | 99,80% (2/1.002 câu đổi nhãn) | ✓ |
| INT8: macro-F1 validation giảm | ≤ 0,005 | 0,0017 | ✓ |

## Chất lượng

| Bộ | PyTorch FP32 | ONNX FP32 | ONNX INT8 |
|---|---:|---:|---:|
| Validation: đúng / 1.002 | 1.001 | 1.001 | 999 |
| Validation: macro-F1 | 0,99847 | 0,99847 | 0,99673 |
| Challenge: đúng / 48 | 40 | 40 | 39 |
| Challenge: macro-F1 | 0,83258 | 0,83258 | 0,80762 |
| Challenge: nhãn trùng PyTorch (80 tình huống) | | 100% | 95% |

ONNX FP32 cho kết quả giống hệt PyTorch. INT8 đạt các tiêu chí chốt trên validation, nhưng trên challenge đổi nhãn 4/80 tình huống:
- `eval-v1-014` (hỏi đơn đang đóng gói hay đã giao cho hãng vận chuyển): `track_order` → `change_shipping_address`, từ đúng thành sai.
- `eval-v1-025` (đăng ký hoàn tiền cho sạc hỏng): `get_refund` → `track_refund`, từ đúng thành sai.
- `eval-v1-027` (tạo yêu cầu hoàn tiền cho đơn D19): `check_refund_policy` → `get_refund`, từ sai thành đúng.
- `eval-v1-067` (câu ngoài phạm vi, không tính điểm): `check_refund_policy` → `change_shipping_address`.

Hai câu validation đổi nhãn cũng nằm ở nhóm hoàn tiền. Lượng tử hóa làm lệch đúng ở ranh giới mà model vốn đã yếu (mục 4 báo cáo).

## Kích thước và tốc độ

5 lượt warm-up, rồi 30 lượt tuần tự, mỗi lượt một câu, xoay vòng 3 câu cố định. Thời gian đo gồm tokenize và forward pass trong cùng process, không qua HTTP.

| | Kích thước | p50 | p95 (nearest-rank) | Trung bình |
|---|---:|---:|---:|---:|
| PyTorch FP32 | 417,7 MiB | 105,82 ms | 252,48 ms | 124,30 ms |
| ONNX FP32 | 417,9 MiB | 115,87 ms | 152,26 ms | 119,09 ms |
| ONNX INT8 | 105,1 MiB | 34,12 ms | 72,09 ms | 40,69 ms |

- INT8 nhỏ hơn khoảng 4 lần và p50 nhanh hơn khoảng 3,1 lần so với PyTorch.
- ONNX FP32 không nhanh hơn PyTorch ở p50 (chậm hơn khoảng 9,5%). p95 của PyTorch cao do vài lượt cuối chậm bất thường (175–265 ms); với 30 lượt trên CPU Colab dùng chung, p95 chỉ mang tính tham khảo.

## Quyết định

API tiếp tục dùng PyTorch FP32:
- ONNX FP32 khớp số học nhưng không cải thiện tốc độ trên CPU này.
- INT8 nhanh và nhỏ hơn rõ rệt, đạt tiêu chí chốt trước, nhưng làm giảm 1 câu đúng trên challenge và đổi nhãn ở ranh giới hoàn tiền và theo dõi đơn. Latency hiện tại (khoảng 120 ms) đã đủ cho công cụ gợi ý có người xác nhận, nên chưa cần đánh đổi.
- INT8 là lựa chọn khi cần chạy trên CPU yếu hoặc tiết kiệm bộ nhớ. Trước khi dùng cần đánh giá lại trên một bộ development mới, không dùng lại challenge v1.

Giới hạn: một lượt đo, một loại CPU, 30 request tuần tự; chưa đo tải đồng thời hay cold-start.
