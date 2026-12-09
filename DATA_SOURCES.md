# Nguồn dữ liệu và model

## Dataset

[bitext/Bitext-customer-support-llm-chatbot-training-dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset), revision `430d1a89bd93bd1fa23c16f29dd53e73f0087443`.

- URL, kích thước và SHA-256 của từng tệp: `data/raw/source.json`. Dataset card gốc: `data/raw/README.md`.
- Giấy phép theo dataset card: CDLA-Sharing-1.0.
- Repository không chứa CSV gốc hay split đã xử lý. `scripts/download_data.py` và `scripts/prepare_data.py` tải và dựng lại các tệp này.

## Model nền

[google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased), revision `86b5e0934494bd15c9632b12f734a8a67f723594`.

- SHA-256 của checkpoint đã chọn được ghi trong `configs/test_final_v1.json`.
- Trọng số fine-tune không có trong repository.
- Nếu phân phối trọng số, giữ attribution và giấy phép của model gốc.

## Dữ liệu tự tạo

Hai bộ dữ liệu là câu tổng hợp, sinh bằng LLM theo các nhóm lỗi đã quan sát. Cả hai không phải mẫu khách hàng thật.

| Tệp | Mô tả |
|---|---|
| `data/augmentation/train_additions_v1.jsonl` | 40 câu train bổ sung |
| `data/evaluation_v1/` | Challenge set 80 tình huống |

Mỗi dòng có trường `source` ghi rõ cách tạo và trạng thái duyệt nhãn. Giấy phép code của repository không áp dụng cho dataset và model bên thứ ba.
