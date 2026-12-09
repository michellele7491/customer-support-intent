# Thí nghiệm đối chứng: bổ sung 40 câu train (v2)

## Thiết kế

Hai run BERT-base, chỉ khác nhau ở dữ liệu train:

| | Control v2 | Augmentation v2 |
|---|---|---|
| Train | 4.656 câu | 4.656 + 40 câu (5/lớp, mỗi câu một lần) |
| Khởi tạo | pretrained revision `86b5e093…` | như control |
| Seed / batch / LR / FP16 | 20261123 / 16 / 2e-5 / có | như control |
| Optimizer steps | 873 | 873 |
| Epoch tương ứng | 3,00 | 2,97 |
| Đánh giá và lưu | mỗi 291 steps | như control |

Hai run có cùng ngân sách cập nhật. Control được chạy lại trong cùng môi trường thay vì dùng lại run v1, để loại khác biệt do phiên bản thư viện hoặc phần cứng. Nội dung 40 câu: [data/augmentation](../../../data/augmentation/README.md).

## Kết quả

| Chỉ số | Control | + 40 câu |
|---|---:|---:|
| Accuracy validation | 99,90% | 99,90% |
| Macro-F1 validation | 99,92% | 99,85% |
| Đúng validation | 1.001/1.002 | 1.001/1.002 |
| Paraphrase | 5/8 | 7/8 |
| Typo | 5/8 | 6/8 |
| Phủ định | 5/8 | 5/8 |
| **Bộ hành vi, 24 câu đơn intent** | **15/24** | **18/24** |
| Train + validation | 108,87 s | 118,08 s |
| Peak CUDA allocated | 1,66 GiB | 1,66 GiB |

Trên bộ hành vi, ba câu được sửa (paraphrase theo dõi đơn, paraphrase yêu cầu hoàn tiền và biến thể typo của nó) và không câu nào từ đúng thành sai. Phủ định không đổi. Hai run cùng sai một câu validation, chỉ khác lớp nên macro-F1 lệch 0,07 điểm.

## Đọc kết quả

Bộ hành vi đã định hướng việc viết 40 câu bổ sung, nên mức tăng 15 → 18 có thể một phần do "dạy đúng đề". Vì vậy, quyết định chọn model dựa trên challenge set xây sau đó: [challenge_v1](../challenge_v1/REVIEW.md). Trên challenge, augmentation tăng từ 36/48 lên 40/48.

Thời gian train trong bảng thuộc lượt chạy đầu. Run được khôi phục sau đó có thời gian riêng trong `metrics.json`, xem [data_ablation_v2_recovery](../data_ablation_v2_recovery.md).

Giới hạn: một seed, nhãn bổ sung chưa được người thứ hai kiểm độc lập, cặp typo phụ thuộc câu gốc.

Kiểm tra tái lập:
- Hash code, dữ liệu gốc và tệp augmentation khớp manifest.
- Đủ 1.002 ID, câu và nhãn validation, cùng 36 ca hành vi.
- Macro-F1 tính lại từ `validation_predictions` khớp `metrics.json`.
