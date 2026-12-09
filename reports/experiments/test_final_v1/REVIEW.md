# Đánh giá cuối trên test: augmentation v2

## Thiết lập

- Model: `bert_base_aug_v2`, được chọn trên challenge set trước khi mở test.
- Model, max length (96) và batch size được cố định trong `configs/test_final_v1.json`, kèm SHA-256 trọng số.
- Trước inference, `scripts/evaluate_test.py` kiểm:
  - hash trọng số;
  - hash split;
  - group không giao nhau giữa test và train/validation.
- Test chạy một lần. Không có thay đổi model hay ngưỡng nào sau khi xem kết quả.

## Kết quả

| Metric | Giá trị |
|---|---:|
| Đúng / tổng | 999 / 1.001 |
| Accuracy | 99,80% |
| Macro-F1 | 0,99694 |
| Recall `track_order` | 112/114 (98,25%) |
| Precision `cancel_order` | 63/65 (96,92%) |
| Câu bị cắt | 0 |

Classification report và confusion matrix đầy đủ: `metrics.json`.

## Hai lỗi

| Câu | Nhãn | Dự đoán | Score |
|---|---|---|---:|
| `how can i tfack purchase {{Order Number}}` | track_order | cancel_order | 0,9829 |
| `can uhelp melocate order {{Order Number}}` | track_order | cancel_order | 0,9818 |

Cả hai đều có từ khóa chính bị viết sai hoặc dính từ ("tfack", "melocate"), và đều sai với score trên 0,98. Đây cùng kiểu lỗi đã thấy ở baseline và bộ hành vi. Giả thuyết là model nhạy với biến thể chính tả của từ khóa; muốn xác nhận cần một thí nghiệm có/không sửa chính tả đối chứng.

## Diễn giải

Model gần như hoàn hảo trên dữ liệu cùng phân bố với train. Trên challenge set (cách diễn đạt mới), cùng model chỉ đạt 40/48 (83,33%), phủ định 11/16. Hai con số được báo cáo riêng, không gộp. Vì vậy model được dùng làm công cụ gợi ý có người xác nhận, không tự thực hiện thao tác.

Thời gian inference batch trên CPU: 64,89 giây cho 1.001 câu. Latency API đo riêng trong [demo_v1](../demo_v1/REVIEW.md).
