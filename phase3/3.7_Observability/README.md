# Assignment 3.7 — Observability cho RAG và Agent

Đề nhắc “Section 2/4”; repo hiện có RAG ở **3.2**, ReAct ở **3.3** và LangGraph agent ở **3.4**, nên bài này instrument các phần đó qua entry point mới, không sửa script gốc.

`telemetry.py` ghi đồng thời JSONL và Langfuse khi bật `--langfuse`. RAG có root span → retrieval span → generation; agent có root span → từng generation của vòng lặp và trace tool trong kết quả.

## Chạy local

```bash
source .venv/bin/activate
python -m pip install -r phase3/3.7_Observability/requirements.txt

# Kiểm tra logging với dữ liệu giả, không cần model/API:
python phase3/3.7_Observability/observed_pipeline.py demo
python phase3/3.7_Observability/dashboard.py
open phase3/3.7_Observability/outputs/dashboard.html

# Pipeline thật, chung .env của repo:
python phase3/3.7_Observability/observed_pipeline.py rag \
  "How many attention heads does the base Transformer use?"
python phase3/3.7_Observability/observed_pipeline.py agent \
  "Tính 25*4 bằng calculate"
python phase3/3.7_Observability/observed_pipeline.py graph-agent \
  "Tính 25*4 bằng calculate"
```

Gọi script 3.2/3.3/3.4 gốc trực tiếp sẽ không đi qua instrumentation này. RAG dùng Recursive + exact cosine top-5 của 3.2 để giảm lựa chọn cấu hình. `graph-agent` giữ nguyên interrupt của 3.4; latency tổng của run có tính cả thời gian chờ người duyệt, latency từng LLM call không tính thời gian đó.

## Log có gì?

| Event | Các trường chính |
|---|---|
| LLM | SHA-256 của messages JSON chuẩn hóa, model, prompt/completion tokens từ API usage, latency, cost estimate, trạng thái |
| Retrieval | Query, top-k thực trả về, ID/text/offset và cosine score của từng chunk, latency |
| Run | Run ID, query, pipeline, latency tổng, ok/error |

Prompt hash giúp nhận biết prompt trùng nhau; không phải hash của API key. Langfuse generation lưu đầy đủ prompt/answer, local JSONL lưu hash và metadata LLM. Không ghi header hoặc API key.

Giá cấu hình bằng `LLM_INPUT_USD_PER_MILLION` và `LLM_OUTPUT_USD_PER_MILLION` trong `.env` gốc:

```text
estimated USD = (input_tokens * input_rate + output_tokens * output_rate) / 1,000,000
```

Tự điền giá đúng với model/provider/quota đang dùng. Nếu thiếu usage hoặc giá, cost là `null`, dashboard hiện số call thiếu giá thay vì coi bằng 0. Đây là ước tính token input/output đơn giản, chưa tính cached tokens, reasoning tokens hoặc tier giá riêng. Demo token usage là fixture.

Dashboard HTML có latency LLM/run trung bình, tổng chi phí đã biết, số call thiếu chi phí và top failed queries tính theo **failed run**, tránh đếm một query lỗi nhiều lần qua các spans. Chạy lại `dashboard.py` để cập nhật snapshot. Có thể dùng Langfuse UI để lọc trace/model và xem chi tiết.

## Bật Langfuse, có thể self-host

Theo [hướng dẫn Docker Compose chính thức](https://langfuse.com/self-hosting/deployment/docker-compose):

```bash
# Chạy ở thư mục ngoài repo bài tập:
git clone https://github.com/langfuse/langfuse.git
cd langfuse
# Sửa các secret CHANGEME trong docker-compose.yml theo hướng dẫn
# rồi khởi động:
docker compose up -d
```

Mở `http://localhost:3000`, đăng ký tài khoản, tạo project và API keys. Thêm các biến trong `.env.example` của folder này vào `.env` **gốc repo**, giữ các biến LLM hiện có. SDK pin v4 để dùng được với self-host Langfuse v3; cũng tham khảo [SDK compatibility](https://langfuse.com/docs/observability/sdk/overview) nếu dùng server mới hơn.

```bash
python phase3/3.7_Observability/observed_pipeline.py demo --langfuse
python phase3/3.7_Observability/observed_pipeline.py rag \
  "How many encoder layers are there?" --langfuse
```

`--langfuse` cần keys; không bật thì chỉ log local. SDK flush khi kết thúc run. Thành công ở local JSONL không tự chứng minh trace đã tới server: kiểm tra trace trong UI, log SDK sẽ báo lỗi export nếu endpoint không tới được. Chưa triển khai Langfuse server trên máy này vì chưa có Docker.

Nguồn SDK: [Langfuse Python](https://github.com/langfuse/langfuse-python), [Token & cost tracking](https://langfuse.com/docs/observability/features/token-and-cost-tracking).
