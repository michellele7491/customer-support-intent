# Khôi phục artifact của thí nghiệm v2

Artifact của hai run v2 trên Drive được tạo lại trong một lượt khôi phục, với cùng run specification, mã nguồn, cấu hình và dữ liệu như lượt đầu.

Đối chiếu với lượt đầu:
- `validation_predictions.jsonl` và `behavior_predictions.jsonl` giống hệt từng byte.
- Toàn bộ tệp phục vụ inference (trọng số, tokenizer, config) có SHA-256 trùng với manifest cũ.
- Chỉ khác `training_args.bin`, một tệp tuần tự hóa nhị phân các tham số train. Tệp này không được nạp để so, nên chưa xác định nguyên nhân; nó không ảnh hưởng đến inference.

Các bước đánh giá sau (challenge, test, API) dùng `COMPLETE.json` của lượt khôi phục và kiểm SHA-256 từng tệp model trước khi nạp. Thời gian train trong `metrics.json` của hai run là của lượt khôi phục.
