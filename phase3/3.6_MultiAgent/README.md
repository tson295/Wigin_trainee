# Assignment 3.6 — 3 agents bằng LangGraph

Giữ đơn giản: 4 node trong một process, không tạo microservice hoặc framework A2A riêng.

```text
START → orchestrator → researcher → orchestrator
                    → writer     → orchestrator
                    → reviewer   → orchestrator → END
                         ↑               │
                         └ writer sửa ←──┘  (tối đa 1 lần)
```

- **Researcher:** web search bằng tool Bing RSS của 3.3 rồi LLM tổng hợp evidence và nguồn.
- **Writer:** LLM viết báo cáo từ research, sửa theo feedback nếu có.
- **Reviewer:** LLM đánh giá report so với research, trả JSON `approved` và `feedback`.
- **Orchestrator:** điều phối bằng code, đọc result rồi gửi request cho agent tiếp theo. Không để model tự điều khiển graph.

## Chạy

Từ gốc repo:

```bash
source .venv/bin/activate
python -m pip install -r phase3/3.6_MultiAgent/requirements.txt
python phase3/3.6_MultiAgent/multi_agent.py --demo

# Thật: web + LLM, dùng chung .env
python phase3/3.6_MultiAgent/multi_agent.py \
  --topic "What is the Transformer architecture in Attention Is All You Need?"
```

Kết quả lưu `outputs/run.md` và `outputs/run.json`. JSON chứa toàn bộ message trace. Demo cố tình thiếu nguồn ở bản đầu, reviewer yêu cầu bổ sung, writer sửa một lần rồi reviewer duyệt. Demo dùng dữ liệu/kịch bản cố định, không đánh giá chất lượng LLM hay web.

## Message passing

Mỗi message có:

```json
{"task_id":"...","sender":"orchestrator","recipient":"writer","kind":"request","content":{"topic":"...","research":{}}}
```

Agent chỉ nhận request mới nhất gửi tới mình qua `inbox`, rồi gửi `result` về orchestrator. Task ID giữ liên hệ giữa các message. State dùng list messages được thay bằng danh sách đầy đủ sau mỗi node.

Đây là **A2A-style**, chưa triển khai giao thức A2A chính thức: không Agent Card, discovery, HTTP endpoint hoặc remote task lifecycle. Mục tiêu là hiểu tách vai trò và trao đổi request/result, sau này có thể thay từng node bằng remote agent.

Một lần sửa là giới hạn cứng. Nếu reviewer vẫn từ chối sau lần sửa, status là `needs_review`, không giả vờ đã đạt. Web chỉ có snippet; reviewer chưa đọc/kiểm chứng nội dung URL độc lập. Lỗi search/API dừng run và báo lỗi, không tạo research giả để chạy tiếp.
