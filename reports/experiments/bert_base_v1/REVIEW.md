# Fine-tune BERT-base v1 (Colab T4)

## Cấu hình

`google-bert/bert-base-uncased` (revision `86b5e093…`):

| Tham số | Giá trị |
|---|---|
| Epoch | 3 |
| Batch / max length | 16 / 96 |
| LR / warm-up / weight decay | 2e-5 / 10% / 0,01 |
| Precision | FP16 |
| Seed | 20261123 |
| Chọn checkpoint | macro-F1 validation, đánh giá mỗi epoch |

Không mẫu train hay validation nào vượt 96 token. Log đầy đủ: `console.log`; loss và metric theo bước: `history.json`.

## Kết quả

| Model | Macro-F1 validation | Bộ hành vi (24 câu) |
|---|---:|---:|
| Word TF-IDF | 98,28% | 13/24 |
| Character TF-IDF | 99,09% | 14/24 |
| BERT-Tiny | 98,38% | 11/24 |
| **BERT-base** | **99,92%** | **15/24** |

- Macro-F1 validation theo epoch: 99,72% → 99,73% → 99,92%. Checkpoint tốt nhất ở epoch 3, step 873.
- Đúng 1.001/1.002 câu validation. Câu sai duy nhất: "are charges of services refundable" (`check_refund_policy` → `payment_issue`).
- Bộ hành vi: paraphrase 5/8, typo 5/8, phủ định 5/8.

## Lỗi trên bộ hành vi

| Câu | Dự đoán | Score | Nhóm |
|---|---|---:|---|
| "Do not cancel my order; only change where it is delivered." | cancel_order | 0,991 | Phủ định |
| "send my existing oder to a diferent street adress." | contact_human_agent | 0,988 | Typo nặng |
| "Checkout failed after I entered my card details." | change_shipping_address | 0,912 | Paraphrase xa template |
| "My payment failed and I want to talk to a person." | contact_human_agent | 0,996 | Nhiều intent, chỉ bắt được một |

Cả bốn lỗi đều có score trên 0,9, nên đặt ngưỡng 0,8 hay 0,9 cũng không chặn được.

## Tài nguyên

| Đại lượng | Giá trị |
|---|---|
| GPU | Tesla T4, VRAM 14,56 GiB |
| Train + validation | khoảng 92,33 giây |
| Peak CUDA allocated | 1,66 GiB |
| Phiên bản | Python 3.13.16, torch 2.14.1+cu130, transformers 4.57.6 |

## Quyết định

BERT-base tốt nhất trên cả hai phép đo. Nhưng validation đã gần trần, nên tăng epoch hay đổi siêu tham số trên tập này không còn nhiều giá trị. Lỗi còn lại nằm ở cách diễn đạt mà train thiếu. Bước tiếp theo vì vậy là can thiệp vào dữ liệu: bổ sung câu có mục tiêu cho paraphrase, phủ định và ranh giới hoàn tiền, đo bằng thí nghiệm đối chứng ([bert_base_aug_v2](../bert_base_aug_v2/REVIEW.md)).

Kiểm tra tái lập:
- Hash code và dữ liệu khớp bản local.
- Đủ 1.002 ID, câu và nhãn validation, cùng 36 ca hành vi.
- Accuracy, macro-F1 và confusion matrix tính lại từ `validation_predictions` khớp `metrics.json`.
