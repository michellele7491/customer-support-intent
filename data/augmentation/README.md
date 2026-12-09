# Dữ liệu train bổ sung v1

`train_additions_v1.jsonl`: 40 câu tiếng Anh, 5 câu mỗi intent, chỉ dùng cho train trong thí nghiệm đối chứng v2.

## Vì sao bổ sung có mục tiêu

Phân tích lỗi của baseline và BERT-base v1 cho thấy ba nhóm lỗi lặp lại:
- paraphrase xa template của Bitext,
- câu phủ định ("do not cancel, just …"),
- nhầm giữa ba intent hoàn tiền.

Bitext đã chứa nhiều biến thể typo và khẩu ngữ, nên augmentation ngẫu nhiên (thay từ đồng nghĩa, chèn typo) ít có tác dụng. Vì vậy 40 câu được viết để nhắm đúng ba nhóm lỗi trên.

## Cách tạo và kiểm tra

- Câu và nhãn được sinh bằng LLM theo mô tả từng intent và từng nhóm lỗi. Trường `source` và `human_review` của mỗi dòng ghi lại điều này.
- Không trùng nguyên văn (sau lowercase và chuẩn hóa khoảng trắng) với train, validation và bộ kiểm thử hành vi. Test không được đọc.
- Mỗi câu thêm một lần, không nhân bản để tăng trọng số.
- `manifest_v1.json` khóa SHA-256 của tệp. Tệp không được sửa sau khi run bắt đầu.

## Thí nghiệm

| | Control v2 | Augmentation v2 |
|---|---|---|
| Dữ liệu train | 4.656 câu gốc | 4.656 + 40 câu |
| Khởi tạo | cùng pretrained revision | cùng pretrained revision |
| Seed / batch / LR / FP16 | giống nhau | giống nhau |
| Optimizer steps | 873 | 873 |
| Số epoch thực tế | 3,00 | 2,97 |

Giữ cùng số bước để hai run có cùng ngân sách cập nhật. Thứ tự batch thay đổi theo dữ liệu được coi là một phần của can thiệp. Kết quả: [bert_base_aug_v2/REVIEW.md](../../reports/experiments/bert_base_aug_v2/REVIEW.md).

**Giới hạn.** Nhãn chưa được người thứ hai kiểm tra độc lập. Bộ kiểm thử hành vi đã định hướng việc thiết kế các câu này, nên kết quả trên bộ đó chỉ mang tính chẩn đoán. Đánh giá chính dùng challenge set xây sau.
