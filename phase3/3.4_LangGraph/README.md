# Assignment 3.4 — ReAct bằng LangGraph

Bản này rebuild agent 3.3 bằng `StateGraph`, tái sử dụng `call_llm`, `search_web`, `calculate`, `get_current_time` từ `../3.3_ReAct/react_agent.py`. Thêm `write_file` để thực hành human-in-the-loop; không cần cấu hình gửi email.

## Chạy từ gốc repo

```bash
source .venv/bin/activate
python -m pip install -r phase3/3.4_LangGraph/requirements.txt

# Offline, không cần API key; nhập y để ghi hoặc n để từ chối:
python phase3/3.4_LangGraph/langgraph_agent.py demo

# Model thật, dùng chung .env của bài 3.3:
python phase3/3.4_LangGraph/langgraph_agent.py ask \
  "Tính 12*8 rồi ghi kết quả vào ket_qua.txt"
```

`demo` dùng model có kịch bản: calculate → write_file → final. Tool và graph chạy thật. Chỉ `ask` gọi LLM thật; không coi demo là đánh giá chất lượng model. File được tạo trong `outputs/`, không ghi đè file có sẵn. Muốn chạy lại câu hỏi thật, chọn tên file mới.

## Luồng graph

```mermaid
flowchart TD
    START --> agent
    agent -->|final hoặc hết ngân sách| END
    agent -->|JSON lỗi: observation để sửa| agent
    agent -->|tool chỉ đọc| execute
    agent -->|write_file| approval
    approval -->|interrupt, chờ Command resume| approval
    approval -->|True| execute
    approval -->|từ chối| rejected
    execute -->|Observation| agent
    rejected -->|Observation denied| agent
```

Vòng tự quay ở approval trong hình diễn tả pause/resume, không phải edge được thêm trong code.

Đọc code theo thứ tự:

1. `AgentState`: messages, pending action, approved, số bước, số tool, trace, kết quả.
2. `agent`: gọi LLM, parse JSON, xác thực action và chọn nhánh bằng conditional edges.
3. `approval`: gọi `interrupt()` với **đúng action và toàn bộ input sắp thực hiện**. Không có thao tác ghi trong node này.
4. CLI nhận `__interrupt__`, hiển thị input, đọc quyết định người dùng rồi gọi `graph.invoke(Command(resume=approved), config)` với cùng `thread_id`.
5. Chỉ literal `True` mới tới `execute`; từ chối tạo Observation để LLM biết action chưa xảy ra.
6. `execute` chạy tool, lưu Observation rồi quay lại `agent`. Tối đa 5 yêu cầu tool (kể cả lỗi/từ chối); giới hạn riêng số lượt model tránh vòng lặp JSON lỗi.

## Tại sao StateGraph thay vì chain đơn giản?

Chain tuyến tính hợp với luồng cố định A → B → C. Agent này cần quyết định động: gọi tool nhiều lần, sửa input lỗi, dừng khi đủ dữ kiện, hoặc chờ người dùng. Nếu dùng chain tuyến tính, mình phải tự viết thêm vòng lặp, nhánh và cơ chế lưu trạng thái như bài 3.3.

`StateGraph` khai báo rõ **state + nodes + edges**:

| Thành phần | Trong bài này |
|---|---|
| State | History cho model, action đang chờ, quyết định duyệt và ngân sách |
| Node | agent, approval, execute, rejected |
| Conditional edge | Chọn tool thường, duyệt action nguy hiểm hoặc kết thúc |
| Checkpointer | Lưu trạng thái theo thread để pause/resume |

State ở đây dùng cơ chế cập nhật mặc định: field được node trả về sẽ thay thế field cũ; field không trả về giữ nguyên. Vì thế code nối đầy đủ danh sách messages/trace trước khi trả update, không dùng reducer cộng dồn.

Không bắt buộc mọi workflow đều dùng StateGraph: LangGraph còn có Functional API. StateGraph phù hợp bài này vì làm rõ vòng lặp và nhánh duyệt, điều chain tuần tự đơn giản không diễn tả trực tiếp.

## Những điểm phải hiểu về interrupt

- `InMemorySaver()` và `thread_id` là bắt buộc trong ví dụ này để nhớ nơi tạm dừng. Dùng thread khác sẽ không resume lần chạy cũ.
- Khi resume, **node chứa interrupt chạy lại từ đầu**. Vì vậy approval không ghi file, không gọi LLM, và không bọc interrupt trong `try/except` chung.
- `InMemorySaver` chỉ giữ checkpoint trong tiến trình đang chạy. Tắt CLI sẽ mất checkpoint; muốn resume sau khi khởi động lại cần SQLite/Postgres checkpointer.
- Checkpoint không đảm bảo mọi side effect chạy đúng một lần khi tiến trình lỗi. Tool thật cần chiến lược idempotency riêng. Bản bài tập dùng tạo file mới (`open("x")`), lần ghi trùng sẽ báo lỗi.
- `write_file` giới hạn trong outputs, không phải sandbox chống người dùng cục bộ cố tình thay symlink đồng thời.
- Nếu thêm `send_email`, thêm vào tập `DANGEROUS`, xác thực recipient/subject/body trong agent và triển khai executor. Nhánh approval được tái sử dụng; không để LLM tự đặt approved.

Tài liệu chính thức: [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts), [Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api).
