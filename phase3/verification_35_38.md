# Kiểm chứng bài 3.5–3.8

Ngày chạy: 2026-10-25. Dependency đã cài vào `.venv` hiện có. Chi tiết cá nhân ở các folder `outputs/` được Git ignore.

| Phần | Kết quả thực chạy |
|---|---|
| MCP stdio | SDK client initialize/list/call đủ 3 tools thành công; raw wire demo trả kết quả `2+3=5` |
| MCP Streamable HTTP | Khởi động server local, initialize/list_tools/read_file thành công qua HTTP client SDK |
| MCP custom agent + LLM thật | Đọc hello.txt qua MCP rồi trả lời đúng nội dung |
| 3-agent demo | Researcher → Writer → Reviewer → Writer sửa → Reviewer, kết thúc approved sau 1 lần sửa |
| 3-agent live | Web search và các lượt LLM chạy xong; reviewer vẫn yêu cầu sửa sau giới hạn 1 lần, kết thúc needs_review đúng thiết kế |
| Observed LangGraph agent live | Gọi calculate cho 25*4, trả kết quả 100; log 2 LLM calls và root run |
| Langfuse SDK | SDK thật tạo root/retrieval/generation spans đúng quan hệ cha-con, export vào InMemorySpanExporter trong test |
| Dashboard | Sinh HTML từ JSONL, có latency trung bình, cost đã biết/số call thiếu giá và top failed queries |
| Eval demo | 20/20 câu chạy xong với retrieval/BGE thật; answer và judge là fixture, không phải kết quả chất lượng model |
| Eval live smoke | Q01 chạy đủ generation + 2 judges: faithfulness 1.0, relevance khoảng 0.8332, precision 0.2 |
| Regression checks | 5/5 tests qua: MCP/path/timeout, orchestrator revision cap, logging/cost/failure aggregation, Langfuse spans, golden/judge schema |

Các lần gọi API ban đầu gặp HTTP 429; các lần smoke sau đã chạy được. Chưa chạy full 20 câu bằng LLM thật. Không suy rộng kết quả một câu thành chất lượng toàn bộ RAG.

Chưa triển khai hoặc kiểm chứng ingestion/UI trên Langfuse server thật: máy chưa có Docker và chưa cấu hình project keys. README 3.7 có cách self-host và bật `--langfuse`. Test SDK với exporter trong RAM chứng minh instrumentation/spans, không chứng minh kết nối server.

