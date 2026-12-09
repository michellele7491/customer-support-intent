# challenge_v1

Kết quả chạy hai classifier v2 trên challenge set (`data/evaluation_v1`).

| Tệp | Nội dung |
|---|---|
| `results.json` | Metric từng model, theo nhóm, hash script và môi trường |
| `paired.json` | So từng câu giữa control và augmentation |
| `REVIEW.md` | Phân tích và quyết định |

Chỉ 48 câu đơn intent được tính accuracy và macro-F1. 32 tình huống còn lại dùng để phân tích hành vi, vì classifier không có hành động hỏi lại hay từ chối.
