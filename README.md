# Customer Support Intent Classification

**Tác giả:** Le Thi Minh Tam · Mini project cuối module Natural Language Processing.

Phân loại tin nhắn hỗ trợ khách hàng tiếng Anh vào 8 intent và chuyển đến bộ phận phụ trách của một cửa hàng trực tuyến. Model chính là BERT-base fine-tune, phục vụ qua FastAPI và một web help desk mô phỏng 4 bộ phận: tin nhắn tự vào hộp thư bộ phận, nhân viên xác nhận intent hoặc chuyển sang bộ phận khác, mỗi lần chuyển hay sửa được ghi thành dữ liệu báo lỗi. Hệ thống không tự hủy đơn hay hoàn tiền.

## Kết quả chính

| Phép đo | Kết quả |
|---|---|
| Test Bitext (giữ riêng, chạy một lần) | 999/1.001 · macro-F1 0,99694 |
| Challenge set tự xây (48 câu, cách nói mới) | 40/48 · macro-F1 0,83258 |
| Cải tiến dữ liệu (+40 câu theo nhóm lỗi) | Challenge 36/48 → 40/48 (sửa 6, phát sinh 2) |
| Chuyển đúng bộ phận (8 intent → 4 bộ phận) | Test 1.001/1.001 · challenge 46/48 |
| ONNX FP32 / INT8 (CPU, 2 luồng) | FP32 khớp PyTorch (logit lệch ≤ 8,8 × 10⁻⁶) · INT8 105 MiB, p50 34 ms (PyTorch: 418 MiB, 106 ms) |
| API (CPU, 30 request sau warm-up) | HTTP p50 119,55 ms · p95 131,61 ms |

## Phát hiện chính

- **Hai bộ đánh giá đo hai việc khác nhau.** Test Bitext cùng nguồn với train nên gần 100%; challenge set gồm cách nói mới, câu phủ định và ranh giới hoàn tiền mới cho thấy model còn yếu. Ví dụ "Do not cancel my order. I only want to know where it is." vẫn bị gán `cancel_order` với score 0,99.
- **Lỗi intent phần lớn không làm sai bộ phận.** 6/8 lỗi trên challenge vẫn đến đúng bộ phận, nên hệ thống được thiết kế hai tầng: model tự chuyển bộ phận, nhân viên xác nhận intent. Điểm yếu còn lại là câu mơ hồ và ngoài phạm vi (21/22 bị đẩy vào một bộ phận chuyên môn).
- **Lối tắt từ dữ liệu.** Trong train, mã đơn và từ "order" chỉ xuất hiện ở hủy và theo dõi đơn. Probe 16 câu: câu hoàn tiền, thanh toán có kèm mã đơn bị kéo về hai lớp này (placeholder 6/16, mã thật 10–11/16 đúng).
- **Score không làm ngưỡng tự động được.** Temperature scaling fit trên validation giảm ECE validation (0,0045 → 0,0014) nhưng làm ECE challenge tăng (0,112 → 0,135); ngưỡng 0,9 vẫn để lọt 10/22 câu mơ hồ. Vì vậy giữ bước người xác nhận.
- **INT8 nhanh hơn khoảng 3 lần nhưng đổi nhãn 4/80 câu challenge** ở ranh giới hoàn tiền, nên API giữ PyTorch FP32.

Mỗi lựa chọn chính (phạm vi 8/27 intent, BERT-base, dữ liệu bổ sung, người xác nhận, test chạy một lần) kèm lý do, cái giá và cách giảm thiểu: [báo cáo mục 8](docs/report.md#8-quyết-định-chính-và-đánh-đổi). Lộ trình nâng giá trị thương mại: [mục 6](docs/report.md#6-đóng-góp-riêng-và-hướng-tiếp-theo).

## Luồng xử lý

```mermaid
flowchart LR
    A[Tin nhắn khách hàng] --> B[Web demo]
    B -->|POST /tickets| C[FastAPI: kiểm input]
    C --> D[WordPiece tokenizer, tối đa 96 token]
    D --> E[BERT-base fine-tune]
    E --> F[Softmax 8 intent → top-3]
    F --> R[Gộp theo bộ phận → hộp thư bộ phận]
    R --> G[Nhân viên xác nhận intent hoặc chuyển bộ phận khác]
    G --> H[Báo lỗi cho model: JSONL]
```

Model chỉ quyết định tin nhắn vào hộp thư nào: response luôn có `requires_human_confirmation=true` và `action_executed=false`. Sơ đồ dữ liệu, huấn luyện, đánh giá và sơ đồ model: [docs/architecture.md](docs/architecture.md).

## Intent

`cancel_order`, `change_shipping_address`, `track_order`, `check_refund_policy`, `get_refund`, `track_refund`, `payment_issue`, `contact_human_agent`.

## Tài liệu

- [Báo cáo dự án](docs/report.md): bài toán, dữ liệu, phương pháp, đánh giá, phân tích lỗi, cải tiến, triển khai
- [Kiến trúc và luồng xử lý](docs/architecture.md)
- [Slide](docs/presentation.html): mở bằng trình duyệt, chuyển trang bằng phím mũi tên
- [Cấu trúc repository](docs/PROJECT_STRUCTURE.md)
- [Nguồn dữ liệu và model](DATA_SOURCES.md)
- [Hiệu chỉnh score và probe mã đơn](reports/experiments/calibration_v1/REVIEW.md): ECE, câu ngoài phạm vi, lối tắt "order"
- [Chuyển đúng bộ phận](reports/experiments/routing_v1/REVIEW.md): góc nhìn vận hành, gộp intent thành bộ phận
- [Export ONNX và INT8](reports/experiments/onnx_v1/REVIEW.md): kiểm parity, kích thước, tốc độ
- Log và kết quả từng thí nghiệm: `reports/experiments/<run>/`

## Chuẩn bị dữ liệu

Các run đã dùng Python 3.13 và transformers 4.57.6. Nên tạo môi trường riêng và cài PyTorch theo thiết bị; trên Colab, giữ bản torch có sẵn.

```bash
python -m pip install -r requirements-data.txt
python scripts/download_data.py     # tải Bitext theo revision cố định, kiểm SHA-256
python scripts/prepare_data.py      # loại trùng, chia train/val/test theo nhóm gần trùng
```

Dữ liệu thô, dữ liệu đã xử lý và trọng số model không được commit. Script tải lại nguồn và dựng lại split đúng như khi thí nghiệm, kiểm tra qua `data/processed/split_hashes.json`.

## Huấn luyện và đánh giá

Baseline chạy trên máy cá nhân:

```bash
PYTHONPATH=src python -m support_intent.train --config configs/baseline.json
PYTHONPATH=src python -m support_intent.train --config configs/ablation_char.json
```

Toàn bộ luồng cũng có dạng notebook, chạy theo thứ tự; chi tiết trong [docs/COLAB.md](docs/COLAB.md). Notebook 01–02 chạy trên CPU (Colab hoặc máy), 03–04 cần GPU T4:

| Notebook | Nội dung |
|---|---|
| 01 | Tải dữ liệu, lọc trùng, chia theo nhóm gần trùng, kiểm SHA-256 split |
| 02 | Baseline TF-IDF word và ablation character, đối chiếu với số đã báo cáo |
| 03 | Fine-tune BERT-base v1 |
| 04 | Thí nghiệm đối chứng control và augmentation |
| 05 | Đánh giá trên challenge set |
| 06 | Đánh giá cuối trên test |
| 07 | API, web demo và đo latency |
| 08 | Export ONNX, kiểm parity với PyTorch, thử INT8 và so latency/kích thước trên CPU |
| 09 | Hiệu chỉnh score (temperature scaling, ECE), tách câu ngoài phạm vi bằng score, kiểm tra mã đơn thật thay placeholder |

Model được chọn trên validation và challenge. Test chỉ chạy một lần sau khi đã chốt model.

## Tải model

Trọng số không nằm trong repository. Model đã chốt (`bert_base_aug_v2`, 434 MB) ở Google Drive:

**[bert_base_aug_v2 trên Google Drive](https://drive.google.com/drive/folders/14fOvzsQShwaRloiBTr_0lS8mGEZJagSw?usp=sharing)**

Tải cả thư mục và giữ nguyên cấu trúc, không đổi tên tệp:

```
bert_base_aug_v2/
├── COMPLETE.json          # manifest: SHA-256 của từng tệp trong model/
└── model/
    ├── model.safetensors
    ├── config.json
    ├── tokenizer.json
    ├── tokenizer_config.json
    ├── special_tokens_map.json
    ├── vocab.txt
    └── training_args.bin
```

SHA-256 của `model.safetensors` khớp `model_sha256` trong `configs/test_final_v1.json`, tức đúng model đã chạy test. Thư mục chỉ gồm model cuối, không kèm checkpoint trung gian hay log huấn luyện.

## Chạy API và web

Cần thư mục `bert_base_aug_v2` ở mục trên. Khi khởi động, API kiểm SHA-256 của mọi tệp trong `model/` theo `COMPLETE.json`, đối chiếu trọng số với `configs/test_final_v1.json` và từ chối chạy nếu sai phiên bản.

```bash
python -m pip install -r requirements-serve.txt
export MODEL_RUN_DIR="/path/to/bert_base_aug_v2"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

Mở http://127.0.0.1:8000 để dùng help desk mô phỏng; tài liệu API ở `/docs`. Danh sách endpoint (`/predict`, `/tickets`, chuyển bộ phận, xác nhận, `/feedback.jsonl`) trong [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

```bash
python -m unittest discover -s tests -v
```

Unit test kiểm tra contract của API (validate input, mã lỗi, luồng chuyển bộ phận và báo lỗi) bằng một predictor giả, nên chạy được mà không cần trọng số. Kết quả với model thật nằm trong [test](reports/experiments/test_final_v1/REVIEW.md), [challenge](reports/experiments/challenge_v1/REVIEW.md) và [demo](reports/experiments/demo_v1/REVIEW.md).

## Giới hạn

- Dữ liệu Bitext là dữ liệu hybrid, được mở rộng bằng NLG, không phải ticket khách hàng thật. Điểm test không suy rộng sang môi trường thực.
- Model là classifier đóng 8 lớp: câu ngoài phạm vi, câu nhiều intent hay câu cần hỏi lại vẫn bị ép vào một lớp.
- Score là softmax chưa hiệu chỉnh, không dùng làm xác suất đúng; temperature scaling fit trên validation không cải thiện được trên cách nói mới (notebook 09).
- Model học lối tắt từ dữ liệu: trong Bitext, mã đơn và từ "order" chỉ xuất hiện ở hủy và theo dõi đơn, nên câu hoàn tiền, thanh toán có kèm mã đơn dễ bị đoán thành hai lớp này.
- Help desk là mô phỏng: 4 tài khoản bộ phận không có đăng nhập hay phân quyền, hàng chờ nằm trong bộ nhớ một process. Chưa có rate limiting; chỉ dùng trong môi trường kiểm soát.

## Ghi nguồn và quyền sử dụng

- **Dữ liệu:** [Bitext Customer Support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset), giấy phép CDLA-Sharing-1.0 theo dataset card. Repository **không chứa** CSV gốc hay split đã xử lý; script tải lại đúng revision và kiểm SHA-256. Chi tiết: [DATA_SOURCES.md](DATA_SOURCES.md).
- **Model nền:** [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) (giấy phép Apache-2.0). Trọng số fine-tune không được phát hành trong repository.
- **Dữ liệu tự tạo:** 40 câu train bổ sung và challenge set là câu tổng hợp, sinh theo các nhóm lỗi đã quan sát và có duyệt nhãn; không phải tin nhắn khách hàng thật.
- **Code:** giấy phép MIT ([LICENSE](LICENSE)). Giấy phép này chỉ áp dụng cho code và tài liệu của repository, không áp dụng cho dataset và model bên thứ ba ở trên.
- **Phạm vi sử dụng:** dự án học tập, phi thương mại. Kết quả chỉ dùng để gợi ý intent cho nhân viên xác nhận, không tự thực hiện hủy đơn hay hoàn tiền.
