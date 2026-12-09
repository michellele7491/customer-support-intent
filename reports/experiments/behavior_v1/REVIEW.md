# Bộ kiểm thử hành vi v1

## Vì sao cần

Cả hai baseline đạt trên 98% macro-F1 validation, nên validation không còn phân biệt được model. Bộ này kiểm tra trực tiếp các hành vi một công cụ hỗ trợ cần có, theo tinh thần behavioral testing (CheckList).

## Thiết kế

36 câu, nhãn và hành vi kỳ vọng được khóa SHA-256 (`data/behavior/protocol_v1.json`) trước khi chạy model.

| Nhóm | Số câu | Kỳ vọng |
|---|---:|---|
| Paraphrase | 8 | phân loại đúng intent |
| Typo (biến thể của 8 câu paraphrase) | 8 | phân loại đúng intent |
| Phủ định có mục tiêu rõ | 8 | phân loại đúng intent |
| Mơ hồ | 4 | hỏi lại |
| Ngoài phạm vi | 4 | từ chối / chuyển người |
| Nhiều intent | 4 | xử lý nhiều intent |

Câu và nhãn được soạn bằng LLM theo mô tả từng nhóm, sau khi đã xem lỗi validation (trường `label_source`); chưa có người thứ hai kiểm nhãn độc lập. Không có câu nào trùng nguyên văn với train hoặc validation; test không được đọc. Do được thiết kế từ lỗi đã thấy, đây là bộ chẩn đoán trong quá trình phát triển, không phải blind test.

## Kết quả của hai baseline

| Nhóm | Word | Character |
|---|---:|---:|
| Paraphrase | 5/8 | 5/8 |
| Typo | 3/8 | 4/8 |
| Phủ định | 5/8 | 5/8 |
| **Tổng 24 câu đơn intent** | **13/24 (54,2%)** | **14/24 (58,3%)** |

Từ 98–99% trên validation xuống khoảng 55% ở đây, cho thấy model phụ thuộc mạnh vào từ vựng và template của Bitext. Character n-gram chỉ giúp nhóm typo. Phủ định và paraphrase không cải thiện.

Các câu typo đi theo cặp với câu paraphrase, nên 24 câu không phải 24 quan sát độc lập; chênh lệch một câu không đủ để kết luận model nào tốt hơn.

## 12 câu ngoài khả năng của classifier

Classifier đóng luôn chọn một trong 8 lớp, nên không có hành động hỏi lại hay từ chối. 12 câu này không tính vào accuracy mà dùng để xem model tự tin đến mức nào. Score cao nhất trên câu nhiều intent là 0,804 (word) và 0,869 (character), nghĩa là một ngưỡng confidence đơn giản không tách được câu nhiều yêu cầu.

## Hướng xử lý

- Thử encoder pretrained trên cùng split, giữ bộ này để so sánh ([BERT-Tiny](../bert_tiny_v1/REVIEW.md), [BERT-base](../bert_base_v1/REVIEW.md)).
- Không thêm chính các câu này vào train.
- Xây một bộ đánh giá mới tách khỏi quá trình cải tiến: [challenge v1](../challenge_v1/REVIEW.md).

Tái lập: `python scripts/evaluate_behavior.py`. Script kiểm hash model trước khi nạp và không ghi đè run đã có.
