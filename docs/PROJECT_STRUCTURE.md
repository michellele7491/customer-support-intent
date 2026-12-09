# Cấu trúc repository

```text
customer-support-intent/
├── README.md
├── LICENSE                       # MIT, chỉ áp dụng cho code
├── DATA_SOURCES.md               # nguồn, revision, giấy phép dữ liệu và model
├── requirements-data.txt         # tải và chuẩn bị dữ liệu, baseline
├── requirements-train.txt        # fine-tune
├── requirements-serve.txt        # API
├── requirements-onnx.txt         # export ONNX, ONNX Runtime
├── configs/                      # cấu hình từng run (JSON)
│   ├── baseline.json             # word TF-IDF + LR
│   ├── ablation_char.json        # character TF-IDF + LR
│   ├── pretrained_bert_tiny.json
│   ├── bert_base_colab.json      # BERT-base v1
│   ├── bert_base_control_v2.json # đối chứng
│   ├── bert_base_aug_v2.json     # + 40 câu bổ sung
│   ├── test_final_v1.json        # model đã chốt + SHA-256 trọng số
│   ├── onnx_v1.json              # export ONNX + tiêu chí parity chốt trước
│   ├── routing_v1.json           # cách gộp intent thành bộ phận, chốt trước khi đếm
│   └── calibration_v1.json       # hiệu chỉnh score và probe, chốt trước khi chạy
├── src/support_intent/
│   ├── train.py                  # baseline TF-IDF, chỉ đọc train/validation
│   └── finetune.py               # fine-tune BERT-Tiny trên CPU
├── scripts/
│   ├── download_data.py          # tải Bitext, kiểm SHA-256
│   ├── prepare_data.py           # kiểm định, loại trùng, chia theo nhóm
│   ├── download_encoder.py
│   ├── train_colab.py            # BERT-base v1 trên T4
│   ├── train_data_ablation.py    # control / augmentation v2
│   ├── compare_baselines.py      # so từng câu giữa hai baseline
│   ├── evaluate_behavior.py      # bộ kiểm thử hành vi 36 câu
│   ├── evaluate_challenge.py     # challenge set 80 tình huống
│   ├── evaluate_test.py          # test cuối
│   ├── export_onnx.py            # ONNX FP32/INT8, parity, latency CPU
│   ├── analyze_routing.py        # gộp intent thành bộ phận, tính lại trên dự đoán đã lưu
│   ├── calibrate_and_probe.py    # temperature scaling, ECE, AUROC ngoài phạm vi, probe mã đơn
│   ├── validate_review.py        # kiểm tra tệp nhãn đã duyệt
│   └── inspect_checkpoints.py
├── notebooks/                    # 01–02 CPU (Colab hoặc máy), 03–09 Colab
├── data/
│   ├── raw/                      # chỉ commit source.json + dataset card
│   ├── processed/                # chỉ commit split_hashes.json
│   ├── behavior/                 # 36 câu kiểm thử hành vi
│   ├── augmentation/             # 40 câu train bổ sung + manifest
│   ├── evaluation_v1/            # challenge set, nhãn đã khóa, công cụ duyệt nhãn
│   └── probes/                   # 16 câu × 4 biến thể mã đơn (placeholder, số, chữ-số, #dài)
├── reports/
│   ├── DATA_REVIEW.md            # kiểm định dữ liệu
│   ├── data_audit.json
│   └── experiments/<run>/        # config, metrics, history, console.log, REVIEW.md
├── app/
│   ├── main.py                   # FastAPI: /health, /predict, /
│   └── static/index.html         # web demo
├── tests/test_api.py             # contract test cho API
└── docs/                         # báo cáo, kiến trúc, slide, hướng dẫn Colab và triển khai
```

## Quy ước

- **Mỗi thí nghiệm có một run ID và thư mục riêng.** Các script fine-tune trên Colab từ chối chạy lại run đã có `COMPLETE.json`. Muốn đổi cấu hình thì tạo run mới.
- **Mọi đầu vào đều được ghi hash:** dữ liệu, code, revision model và trọng số. Script đánh giá kiểm hash trước khi chạy.
- **Test chỉ được đọc bởi `scripts/evaluate_test.py`.** Code train và chọn model không mở test.
- **Không commit** dữ liệu thô, split đã xử lý, trọng số, dự đoán từng câu trên Bitext hay ghi chú cá nhân (xem `.gitignore`).
