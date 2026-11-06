# Assignment 3.3 — ReAct Agent from Scratch

Tự viết agent bằng Python, dùng `requests` để gọi LLM API và tìm kiếm. Không dùng LangChain, LangGraph hay agent framework.

## Cách hoạt động

```text
Câu hỏi → LLM chọn action → Python chạy tool → Observation → LLM
                ↑                                         │
                └──────── tiếp tục nếu chưa đủ dữ kiện ─────┘
                                   ↓
                              Final answer
```

Trong [react_agent.py](./react_agent.py), `run_agent()` quản lý vòng lặp này bằng một danh sách `messages` và vòng `for`, tối đa 5 lần gọi tool mặc định, có giới hạn lượt phản hồi riêng để xử lý JSON lỗi. Mỗi lượt model chọn **một** tool hoặc trả lời cuối cùng. Chỉ dẫn yêu cầu `thought` là một câu ngắn mô tả mục đích của action.

Ví dụ minh họa giao thức (số liệu giả để giải thích, không phải log API thật):

```text
Question: Một con bạch tuộc có mấy trái tim? Bảy con có tổng bao nhiêu?

LLM: {"thought":"Tra cứu số trái tim.","action":"search_web","action_input":"octopus hearts"}
Observation: [{"title":"...","url":"...","snippet":"An octopus has three hearts."}]

LLM: {"thought":"Tính tổng cho bảy con.","action":"calculate","action_input":"3*7"}
Observation: {"expression":"3*7","value":21}

LLM: {"final_answer":"Bảy con có tổng 21 trái tim. Nguồn: ...","result":21}
```

| Tool | Triển khai |
|---|---|
| `search_web(query)` | HTTP GET tới Bing RSS, parse XML bằng thư viện chuẩn, trả tối đa 5 kết quả gồm title, URL và snippet. Không cần key tìm kiếm. |
| `calculate(expr)` | Đọc cây cú pháp bằng `ast`, tự xử lý `+ - * / // % **`, dấu âm/dương và ngoặc. Không dùng `eval()`. |
| `get_current_time()` | Đọc đồng hồ máy bằng `datetime`, trả giờ UTC dạng ISO 8601. |

Tool lỗi hoặc model xuất JSON sai → gửi lỗi về dưới dạng Observation để model sửa ở lượt sau. Tối đa 5 lần gọi tool mỗi câu, kể cả tool lỗi; JSON sai không tính là gọi tool. Sau lần gọi thứ 5, model vẫn được trả đáp án cuối; yêu cầu gọi lần thứ 6 bị chặn với trạng thái `max_tool_calls`. Có giới hạn lượt phản hồi riêng để tránh vòng lặp JSON lỗi (`max_steps`). Lỗi gọi LLM API được báo riêng vì lúc đó không có phản hồi từ model để tiếp tục.

## Chạy bài

Từ gốc repo, dùng `.venv` hiện có:

```bash
source .venv/bin/activate
# Cài dependency nếu môi trường chưa có:
python -m pip install -r phase3/3.3_ReAct/requirements.txt

# Chỉ cần khi gốc repo chưa có .env:
cp .env.example .env
```

Điền `LLM_MODEL` và `LLM_API_KEY` trong `.env` ở gốc repo. Endpoint mẫu là Gemini Chat Completions-compatible như bài 3.2; có thể thay bằng endpoint tương thích của dịch vụ khác. Model phải hỗ trợ chat và xuất JSON theo prompt. Script tự nạp `.env` ở gốc repo; chạy:

```bash
python phase3/3.3_ReAct/react_agent.py ask \
  "Một con bạch tuộc có mấy trái tim? Bảy con có tổng bao nhiêu?"

python phase3/3.3_ReAct/react_agent.py evaluate
```

Script tự đọc `.env` ở gốc repo bằng `python-dotenv`; biến môi trường đã đặt sẵn được ưu tiên. File `.env` dùng chung cho tất cả phase và được Git ignore. Local server không yêu cầu key thì có thể bỏ `LLM_API_KEY`.

`ask` in action, observation và đáp án. `evaluate` chạy lần lượt cả 10 câu với **LLM và web thật**, lưu đáp án, trace và điểm vào `results.json`. Có thể đổi giới hạn tool hoặc đường dẫn báo cáo:

```bash
python phase3/3.3_ReAct/react_agent.py evaluate --max-tool-calls 5 --output /tmp/react_results.json
```

Mỗi câu thường cần 3–4 lượt API, tính cả lượt trả lời cuối. Nếu search không đủ dữ kiện, agent có thể cần thêm lượt.

## 10 câu multi-step

[questions.json](./questions.json) chứa câu hỏi, kết quả số mong đợi và ngân sách tool tối đa cho mỗi câu.

| ID | Nội dung | Ví dụ cách giải (không bắt buộc) | Kết quả chuẩn |
|---|---|---|---|
| Q01 | Chiều cao Eiffel sau anten 2022, cộng 25 m | search → calculate | 355 m |
| Q02 | Chiều cao Everest công bố 2020, nhân đôi | search → calculate | 17 697,72 m |
| Q03 | Tốc độ ánh sáng từ m/s sang km/s | search → calculate | 299 792,458 km/s |
| Q04 | Năm Apollo 11, cộng 50 năm | search → calculate | 2019 |
| Q05 | Số hành tinh × 3 mô hình, cộng 2 | search → calculate | 26 |
| Q06 | Số trái tim bạch tuộc × 7 | search → calculate | 21 |
| Q07 | Năm phát hành Java trừ Python | 2 search → calculate | 4 năm |
| Q08 | Chiều cao Kilimanjaro trừ Phú Sĩ | 2 search → calculate | 2119 m |
| Q09 | Năm hiện tại trừ năm đề xuất WWW | search + time → calculate | năm UTC − 1989 |
| Q10 | Giờ UTC cộng 90 phút, tính phút từ 00:00 | time → calculate | `(giờ × 60 + phút + 90) % 1440` |

Chấm đạt khi có đáp án cuối, kết quả số đúng (sai số tuyệt đối tối đa 0,01) và không vượt `max_tool_calls` (mặc định 5). Không ép số lần gọi tối thiểu. Q09/Q10 lấy mốc thời gian từ Observation của chính lần chạy để tránh lệch khi đổi phút/ngày/năm. Cách chấm này chưa kiểm tra chất lượng giải thích, nguồn trích dẫn hoặc model có thật sự dùng đúng dữ kiện từ web; cần đọc thêm trace khi đánh giá model thật.

## Kết quả chạy thật

Lần chạy với system prompt mới đạt **10/10** theo bộ chấm đáp án số và ngân sách tool; không gặp lỗi thiếu content hay HTTP 429. Xem [results.json](./results.json) để đọc trace. Q07 và Q09 tự tính thay vì gọi calculator; bộ chấm chưa kiểm tra yêu cầu này hoặc chất lượng nguồn dẫn.

Bing RSS chỉ trả snippet, không đọc toàn văn trang; kết quả có thể thiếu số liệu, không liên quan hoặc nguồn bị giới hạn truy cập. Agent được yêu cầu đổi query khi thiếu thông tin. Đây là bản bài tập cơ bản, chưa có cache hay cơ chế kiểm chứng nguồn tự động; retry HTTP 429 của LLM được mô tả bên dưới.


## Giãn request Gemini

`LLM_MIN_INTERVAL_SECONDS=15` mặc định: các request LLM trong cùng process cách nhau ít nhất 15 giây (khoảng 4 request/phút). Đây là cấu hình thận trọng, chưa phải quota đã xác minh của project. Quota thực tế xem trong Google AI Studio: https://aistudio.google.com/usage?tab=rate-limit . Quota áp dụng theo project; process/chương trình khác vẫn dùng chung quota.

HTTP 429 được retry tối đa 3 lần với thời gian chờ tối thiểu 60/120/240 giây, tôn trọng Retry-After và retryDelay nếu lâu hơn. Lỗi ghi rõ quota ngày sẽ dừng retry. Giãn request không đảm bảo tránh giới hạn token/phút hoặc request/ngày. Phản hồi thiếu content sẽ báo finish_reason và tên trường trong message, không in API key.
