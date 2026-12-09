# Fine-tune BERT-Tiny v1

## Mục đích

Kiểm tra xem một encoder pretrained rất nhỏ, chạy được trên CPU laptop, có đủ để vượt baseline TF-IDF trên các lỗi ngữ cảnh (phủ định, paraphrase) hay không.

## Cấu hình

| Tham số | Giá trị |
|---|---|
| Checkpoint | `google/bert_uncased_L-2_H-128_A-2`, revision `30b0a37c…`, Apache-2.0 |
| Kiến trúc | 2 tầng, hidden 128; head 8 lớp khởi tạo mới; fine-tune toàn bộ 4.386.952 tham số |
| Train / validation | 4.656 / 1.002 (cùng split và hash với baseline) |
| Optimizer | AdamW, LR 5e-5, weight decay 0,01, clip gradient 1,0 |
| Batch / max length / epoch | 32 / 96 / 5 |
| Thiết bị | CPU, 2 luồng |
| Seed | 20261123 |
| Chọn checkpoint | macro-F1 validation |

## Kết quả

| Phương pháp | Macro-F1 validation | Bộ hành vi (24 câu) |
|---|---:|---:|
| Word TF-IDF + LR | 98,28% | 13/24 |
| Character TF-IDF + LR | 99,09% | 14/24 |
| BERT-Tiny | 98,38% | 11/24 |

- Checkpoint tốt nhất ở epoch 5: accuracy validation 98,60%, 14 lỗi.
- Train loss theo epoch: 1,783 → 1,078 → 0,596 → 0,315 → 0,173 (`history.json`). Loss vẫn giảm ở epoch cuối, model chưa hội tụ hoàn toàn.
- Bộ hành vi: paraphrase 4/8, typo 3/8, phủ định 4/8.
- Tài nguyên: 5 epoch train + validation mất khoảng 39,35 giây; peak RSS khoảng 339 MiB.

## Lỗi điển hình

- "Do not cancel my order; only change where it is delivered" → `cancel_order`.
- "Where is the parcel I bought last week?" → `track_refund`.

## Kết luận

Với 2 tầng và hidden 128, BERT-Tiny không vượt character baseline trên cả validation lẫn bộ hành vi. Encoder quá nhỏ không tự động hiểu được phủ định. Mới có một run, nên chưa tách được ảnh hưởng của kích thước model, số epoch hay learning rate. Bước tiếp theo là thử encoder cỡ base trên GPU: [BERT-base v1](../bert_base_v1/REVIEW.md).

## Tái lập

```bash
python -m pip install -r requirements-train.txt
python scripts/download_encoder.py
PYTHONPATH=src python -m support_intent.finetune
```

Script ghi vào run `bert_tiny_v1` và từ chối ghi đè nếu thư mục đã có. `metadata.json` lưu hash code, checkpoint nguồn, split và artifact.
