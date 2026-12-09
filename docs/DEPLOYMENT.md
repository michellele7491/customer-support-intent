# Triển khai API và web

## Yêu cầu

Thư mục run `bert_base_aug_v2` hoàn chỉnh, gồm `COMPLETE.json` và `model/` (trọng số, tokenizer, config). Trọng số không có trong repository. Khi khởi động, API kiểm SHA-256 của từng tệp với manifest và với `configs/test_final_v1.json`; sai lệch thì không khởi động.

## Chạy local

Cài PyTorch phù hợp hệ điều hành, rồi từ thư mục gốc:

```bash
python -m pip install -r requirements-serve.txt
export MODEL_RUN_DIR="/path/to/customer-support-runs/bert_base_aug_v2"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

- Web: http://127.0.0.1:8000
- Tài liệu OpenAPI: http://127.0.0.1:8000/docs

```bash
curl -s http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text": "Where is my order?"}'
```

## Chạy trên Colab

Mở `notebooks/07_api_demo_colab.ipynb` và chạy tuần tự.
- Server bind localhost trong runtime, web được mở qua proxy của Colab.
- Notebook đo latency, kiểm tra luồng help desk rồi ghi kết quả vào `customer-support-runs/demo_v2/` (`demo_v1/` là bản đo trước khi thêm chuyển bộ phận).
- Ô cuối dừng server.

## API

| Endpoint | Mô tả |
|---|---|
| `GET /health` | `status`, `model_version`, `device` |
| `POST /predict` | Body `{"text": "..."}`: chuỗi không rỗng, tối đa 2.000 ký tự. Trả top-3 intent, `department`, `department_score` |
| `GET /departments` | 4 bộ phận, intent mỗi bộ phận được xác nhận, các lý do chuyển |
| `POST /tickets` | Tạo tin nhắn, phân loại và tự chuyển đến bộ phận (HTTP 201) |
| `GET /tickets?department=…` | Hộp thư của một bộ phận |
| `POST /tickets/{id}/transfer` | Body `{"to_department", "reason"}`: chuyển sang bộ phận khác, ghi báo lỗi `misroute` |
| `POST /tickets/{id}/confirm` | Body `{"intent"}`: xác nhận intent; nếu khác intent model đoán thì ghi báo lỗi `intent_correction` |
| `GET /feedback`, `GET /feedback.jsonl` | Báo lỗi cho model, xem hoặc tải dạng JSONL để rà soát và bổ sung dữ liệu train |
| `GET /` | Web help desk mô phỏng |

**Help desk mô phỏng.** Tin nhắn được chuyển đến bộ phận có tổng xác suất cao nhất theo cách gộp trong `configs/routing_v1.json`. Web có 4 tài khoản bộ phận mô phỏng (đơn hàng và vận chuyển, hoàn tiền, thanh toán, chăm sóc khách hàng chung). Nhân viên xác nhận intent thuộc bộ phận mình; tin không thuộc phạm vi thì chuyển sang bộ phận khác kèm lý do. Bộ phận chung có thêm nhãn `needs_clarification`, `out_of_scope`, `multiple_intents`. Không có ngưỡng tự động đưa vào hàng chờ chung, vì score chưa hiệu chỉnh (xem `reports/experiments/routing_v1/REVIEW.md`).

Mã lỗi: bộ phận hoặc lý do không hợp lệ, intent không thuộc bộ phận đang giữ tin → 422; không tìm thấy tin → 404; chuyển về chính bộ phận đang giữ, hoặc thao tác trên tin đã xác nhận → 409.

Input không hợp lệ (thiếu trường, rỗng, chỉ có khoảng trắng, sai kiểu, quá dài) trả HTTP 422. Câu dài hơn 96 token bị cắt và response trả `truncated: true`.

## Latency

5 request warm-up, rồi 30 request tuần tự trên 3 câu cố định, CPU Colab:

| | p50 | p95 |
|---|---:|---:|
| HTTP loopback | 119,55 ms | 131,61 ms |
| Trong server | 116,77 ms | 128,60 ms |

Số đo này là latency một request khi model đã nóng. Nó không gồm mạng từ trình duyệt đến Colab, cold-start hay tải đồng thời. Dữ liệu thô: `reports/experiments/demo_v1/benchmark.json`. Bản v2 chỉ thêm phép gộp xác suất theo bộ phận sau forward pass; chạy lại notebook 07 để có số đo `demo_v2`.

## Kiểm thử

```bash
python -m unittest discover -s tests -v
```

Test dùng predictor giả để kiểm contract của API và luồng help desk, nên không cần trọng số. `tests/test_routing.py` kiểm logic chuyển bộ phận, chuyển tiếp và báo lỗi mà không cần FastAPI.

## Giới hạn vận hành

- Chạy một process, inference được tuần tự hóa bằng lock.
- Chưa có authentication và rate limiting: chỉ chạy trong môi trường kiểm soát.
- `/predict` không lưu nội dung tin nhắn. Help desk mô phỏng giữ tin nhắn và báo lỗi trong bộ nhớ của một process (tối đa 500 tin), mất khi tắt server. Đặt biến môi trường `FEEDBACK_LOG=<đường dẫn .jsonl>` nếu muốn ghi báo lỗi ra đĩa; tệp này chứa nội dung tin nhắn, không commit.
