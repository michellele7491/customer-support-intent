# Kiến trúc và luồng xử lý

## Luồng end-to-end

```mermaid
flowchart LR
  subgraph Data["Dữ liệu"]
    A[Bitext, revision cố định] --> B[Loại trùng + chia theo nhóm gần trùng]
    B --> TR[Train 4.656]
    B --> VA[Validation 1.002]
    B --> TE[Test 1.001]
    AUG[40 câu bổ sung theo nhóm lỗi] --> TR
  end
  subgraph Train["Huấn luyện · Colab T4"]
    TR --> M[Fine-tune BERT-base]
    VA --> M
    M --> CK[Checkpoint tốt nhất + manifest SHA-256]
  end
  subgraph Eval["Đánh giá"]
    CK --> CH[Challenge set 80 tình huống]
    CK --> T[Test, chạy một lần]
    TE --> T
  end
  subgraph Serve["Triển khai"]
    CK --> API[FastAPI]
    U[Nhân viên] --> W[Web]
    W -->|POST /predict| API
    API -->|top-3 intent| W
    W --> H[Xác nhận hoặc sửa intent]
  end
```

## Model

```mermaid
flowchart LR
  X[Tin nhắn] --> TK[WordPiece tokenizer, max 96 token]
  TK --> E[BERT-base encoder, 12 tầng, hidden 768]
  E --> CLS[Pooler: token CLS + dense tanh]
  CLS --> HD[Linear 768 → 8]
  HD --> SM[Softmax]
  SM --> R[Top-3 intent + score]
```

Classification head được khởi tạo mới và fine-tune cùng toàn bộ encoder. Score là softmax chưa hiệu chỉnh, nên chỉ dùng để xếp hạng gợi ý, không dùng làm xác suất đúng.

## Xử lý request

1. **Khởi động:** đọc `COMPLETE.json` của run, kiểm SHA-256 từng tệp trong `model/`, so với `configs/test_final_v1.json`, rồi nạp tokenizer và model một lần.
2. **`POST /predict`:** Pydantic kiểm `text` là chuỗi không rỗng, tối đa 2.000 ký tự (vi phạm trả 422) → đếm token và tokenize, cắt ở 96 → forward pass dưới `threading.Lock` → sắp xếp 8 score, trả top-3.
3. **Response:** `intent`, `score`, `top_intents`, `model_version` (12 ký tự đầu SHA-256), `truncated`, `token_count`, `server_ms`, `requires_human_confirmation=true`, `action_executed=false`.
4. **`GET /health`:** trả trạng thái, phiên bản model và thiết bị.

## Help desk mô phỏng

```mermaid
flowchart LR
    K[Khách gửi tin] -->|POST /tickets| A[FastAPI: BERT-base → top-3 intent]
    A --> R[Gộp xác suất theo bộ phận, routing_v1]
    R --> Q1[Đơn hàng và vận chuyển]
    R --> Q2[Hoàn tiền]
    R --> Q3[Thanh toán]
    R --> Q4[Chăm sóc khách hàng chung]
    Q1 & Q2 & Q3 & Q4 -->|xác nhận intent| C[Nhân viên xử lý]
    Q1 & Q2 & Q3 & Q4 -->|chuyển sang bộ phận khác + lý do| T[Báo lỗi misroute]
    C -->|sửa intent| F[Báo lỗi intent_correction]
    T & F --> J[feedback.jsonl: rà soát nhãn, bổ sung dữ liệu train]
```

Prediction không được nối với thao tác nghiệp vụ: model chỉ quyết định tin nhắn vào hộp thư nào, nhân viên mới xác nhận intent. `/predict` không lưu tin nhắn; hàng chờ và báo lỗi của help desk nằm trong bộ nhớ một process, mất khi tắt server (`FEEDBACK_LOG` để ghi báo lỗi ra đĩa).
