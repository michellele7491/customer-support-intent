# Chạy trên Colab

BERT-base được fine-tune và đánh giá trên Colab (GPU T4). Code chạy trực tiếp từ Google Drive. Output của mỗi run nằm ở một thư mục riêng, tách khỏi code, để cập nhật code không ghi đè checkpoint.

## Bố cục trên Drive

```text
MyDrive/Project/
├── customer-support-intent/          # clone repository này + data/processed sau khi chạy prepare_data.py
└── customer-support-runs/            # output, không đặt trong repo
    ├── bert_base_v1/
    ├── bert_base_control_v2/
    ├── bert_base_aug_v2/             # model đã chọn
    ├── challenge_v1_<timestamp>/
    ├── test_final_v1/
    ├── demo_v1/
    └── reviews/                      # gói kết quả (không kèm trọng số) tải về máy
```

Mỗi run BERT-base có checkpoint cần khoảng 5 GB trống trên Drive.

## Thứ tự notebook

| Notebook | Việc làm | Thiết bị | Output |
|---|---|---|---|
| `01_data_preparation` | Tải Bitext, lọc trùng, chia theo nhóm gần trùng, kiểm SHA-256 split với bản đã công bố | CPU | bản sao tạm, không ghi đè repository |
| `02_baseline_tfidf` | Baseline TF-IDF word, ablation character, so từng câu và đối chiếu với số đã báo cáo | CPU | bản sao tạm, không ghi đè repository |
| `03_bert_base_colab` | Smoke test 2 bước, rồi fine-tune BERT-base v1 | T4 | `bert_base_v1/` |
| `04_data_ablation_colab` | Control v2 và augmentation v2, mỗi run 873 steps | T4 | `bert_base_control_v2/`, `bert_base_aug_v2/` |
| `05_challenge_evaluation_colab` | Đánh giá hai model v2 trên 80 tình huống, không train | T4 hoặc CPU | `challenge_v1_<timestamp>/` |
| `06_final_test_colab` | Đánh giá model đã chốt trên test, một lần | T4 hoặc CPU | `test_final_v1/` |
| `07_api_demo_colab` | Chạy FastAPI, mở web qua proxy Colab, đo latency | CPU | `demo_v1/` |
| `08_onnx_export_colab` | Export ONNX FP32 và INT8, parity trên validation và challenge, latency CPU | CPU | `onnx_v1/` |
| `09_calibration_probe_colab` | Temperature scaling fit trên validation, ECE và AUROC ngoài phạm vi trên challenge, probe mã đơn thật; không đọc test | CPU hoặc T4 | `calibration_v1/` |

Mỗi notebook kết thúc bằng một ô đóng gói kết quả (config, log, metrics, dự đoán, hash; không kèm trọng số) vào `customer-support-runs/reviews/`. Các tệp trong `reports/experiments/` của repo được lấy từ những gói này.

## Khi Colab bị ngắt kết nối

- Kết nối lại T4 và chạy lại notebook từ ô đầu.
- Run đã có `COMPLETE.json` được bỏ qua. Run đang dở tiếp tục từ checkpoint gần nhất; phần giữa hai checkpoint sẽ chạy lại.
- Khi resume, script kiểm fingerprint của config, code và dữ liệu, và dừng nếu có thay đổi. Muốn đổi cấu hình thì tạo run ID mới thay vì resume.
- Nếu runtime không được cấp GPU (hết quota), cài lại torch không giải quyết được; chờ quota hoặc dùng CPU cho các notebook đánh giá.

## Kỷ luật đánh giá

- Notebook 03 và 04 không đọc test.
- Notebook 05 chạy trên nhãn challenge đã khóa hash. Kết quả dùng để chọn giữa control và augmentation.
- Notebook 08 so ONNX với PyTorch theo tiêu chí chốt trước trong `configs/onnx_v1.json`, và không đọc test.
- Notebook 06 dùng model, max length và batch size cố định trong `configs/test_final_v1.json`. Nếu output đã hoàn tất với đúng phiên bản, notebook tái sử dụng kết quả thay vì chạy lại.
