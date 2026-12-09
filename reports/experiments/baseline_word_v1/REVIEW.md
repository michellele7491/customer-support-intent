# Baseline: word TF-IDF + Logistic Regression

## Cấu hình

- **Đặc trưng:** word unigram và bigram, `min_df=2`, sublinear TF. Vocabulary và IDF fit chỉ trên train.
- **Classifier:** Logistic Regression, `C=1`, lbfgs, `max_iter=1000`, seed 20261123.
- **Input:** chỉ cột `instruction`; không dùng response, flags hay category.

## Kết quả validation

| Metric | Giá trị |
|---|---:|
| Accuracy | 98,60% |
| Macro-F1 | 98,28% |
| Đúng / tổng | 988 / 1.002 |
| Thời gian fit | 0,157 s |
| Latency predict p50 / p95 | 0,472 / 1,155 ms |

Latency đo trên 200 câu tuần tự sau warm-up, chỉ gồm pipeline predict local. Môi trường chạy ghi trong `metadata.json`.

| Intent | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| cancel_order | 1,000 | 0,906 | 0,951 | 64 |
| change_shipping_address | 0,993 | 1,000 | 0,997 | 144 |
| check_refund_policy | 1,000 | 0,959 | 0,979 | 146 |
| contact_human_agent | 0,993 | 1,000 | 0,997 | 146 |
| get_refund | 0,993 | 0,985 | 0,989 | 136 |
| payment_issue | 1,000 | 1,000 | 1,000 | 149 |
| track_order | 0,950 | 1,000 | 0,974 | 114 |
| track_refund | 0,954 | 1,000 | 0,976 | 103 |

## Phân tích 14 lỗi

| Số lỗi | Nhầm | Đặc điểm |
|---:|---|---|
| 6 | `cancel_order` → `track_order` | Từ khóa hủy bị viết sai hoặc dính từ: *cance, cancellkng, cancelong, cncel, withcanceling, cancelinv*. Khi mất token "cancel", chỉ còn "order/purchase", vốn phổ biến ở `track_order`. |
| 6 | `check_refund_policy` → lớp khác | Câu hỏi có hoàn phí dịch vụ hay không; train có ít cách hỏi tương tự. |
| 1 | `get_refund` → `contact_human_agent` | Từ dính *requestreimbursements*. |
| 1 | `get_refund` → `track_refund` | "when can I expect a refund": câu mơ hồ giữa hai lớp. Vẫn chấm theo nhãn nguồn. |

Lỗi tập trung ở chỗ token từ khóa bị phá vỡ. Đặc trưng ở mức từ không chịu được typo.

## Bước tiếp theo

Thử character n-gram, giữ nguyên split và classifier, để kiểm tra giả thuyết về typo: [ablation_char_v1](../ablation_char_v1/REVIEW.md).

Kiểm tra tái lập:
- Hash train và validation khớp manifest; nhóm và ID không giao nhau giữa hai split.
- Solver hội tụ sau 31 vòng lặp.
- Model được lưu rồi nạp lại, cho cùng nhãn và score.
