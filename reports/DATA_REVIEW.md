# Kiểm định dữ liệu Bitext

Ngày kiểm định: 23/11/2026. Số liệu lấy từ `data_audit.json` và có thể tái lập bằng `scripts/prepare_data.py`.

## Tổng quan nguồn

- 26.872 dòng, 27 intent, không thiếu giá trị ở 5 cột.
- Trùng lặp:

  | Cách đếm | Số dòng dư |
  |---|---:|
  | `instruction` trùng nguyên văn | 2.237 |
  | Trùng sau chuẩn hóa | 3.046 |

  Đây là hai cách đếm trên cùng nguồn, không cộng dồn.
- Không có instruction chuẩn hóa nào mang hai nhãn khác nhau.
- Phạm vi 8 intent: 7.956 dòng trước lọc, 6.659 dòng sau loại trùng.

| Intent | Ý nghĩa | Train | Validation | Test |
|---|---|---:|---:|---:|
| cancel_order | Hủy đơn | 294 | 64 | 63 |
| change_shipping_address | Đổi địa chỉ giao hàng | 671 | 144 | 144 |
| track_order | Theo dõi đơn | 531 | 114 | 114 |
| check_refund_policy | Hỏi điều kiện hoàn tiền | 678 | 146 | 146 |
| get_refund | Yêu cầu hoàn tiền | 633 | 136 | 136 |
| track_refund | Theo dõi hoàn tiền | 478 | 103 | 103 |
| payment_issue | Sự cố thanh toán | 694 | 149 | 149 |
| contact_human_agent | Gặp nhân viên | 677 | 146 | 146 |
| **Tổng** | | **4.656** | **1.002** | **1.001** |

## Chuẩn hóa và chia tập

**Khóa chuẩn hóa để phát hiện trùng:** NFKC, lowercase, thay placeholder (`{{Order Number}}`…) bằng token entity, chuẩn hóa khoảng trắng và dấu câu. Text gốc được giữ làm input; không sửa chính tả. ID dòng nguồn được giữ để truy vết.

**Nhóm gần trùng:** connected components của các cặp có cosine TF-IDF ký tự 3–5 gram ≥ 0,90, xét trên toàn bộ 8 intent.

| Đại lượng | Giá trị |
|---|---:|
| Cặp vượt ngưỡng | 4.332 |
| Số nhóm | 4.137 |
| Nhóm lớn nhất | 39 câu |
| Nhóm lẫn nhãn | 0 |

Chia theo nhóm, phân tầng theo lớp, khoảng 70/15/15, seed 20261123. Không cặp vượt ngưỡng nào nằm ở hai split khác nhau.

TF-IDF ở bước này chỉ phục vụ chia tập. Bitext không công bố ID họ template, nên các paraphrase khác nhiều về từ vựng vẫn có thể rơi vào các split khác nhau. Đây là split tự xây cho dự án, không phải benchmark chính thức.

## Mất cân bằng và ranh giới nhãn

Sau loại trùng, `cancel_order` còn 421 câu, `payment_issue` 992 câu. Mức lệch khoảng 2,4 lần, nên dùng macro-F1 và F1 từng lớp thay vì accuracy, và không oversample.

Đọc thủ công 24 câu train (3 câu mỗi lớp):
- Hai câu `change_shipping_address` chỉ nói "update my address" hoặc "change the address", thiếu ngữ cảnh giao hàng. Nhãn nguồn vẫn được giữ.
- Câu sai chính tả và khẩu ngữ được giữ lại để đo độ bền.

Quy ước phân biệt dùng xuyên suốt dự án:
- `check_refund_policy`: hỏi điều kiện.
- `get_refund`: muốn mở yêu cầu.
- `track_refund`: hỏi tiến độ yêu cầu đã có.
- `contact_human_agent`: chủ động xin gặp người, không phải nhãn gom câu khó.

19 intent còn lại của Bitext không được gộp vào 8 lớp. Hệ thống hiện không nhận diện được chúng là ngoài phạm vi.

## Nguồn và giấy phép

Bitext mô tả dữ liệu là hybrid: seed từ văn bản tự nhiên, mở rộng bằng NLP/NLG, có curator duyệt. Vì vậy 26.872 dòng không tương đương 26.872 ticket độc lập. Dataset card khai báo CDLA-Sharing-1.0; repository chỉ phân phối metadata, script và thống kê, không phân phối dữ liệu phái sinh. Cột `response` mẫu của Bitext không được dùng.
