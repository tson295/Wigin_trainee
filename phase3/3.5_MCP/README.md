# Assignment 3.5 — MCP server

Ba tool: `read_file`, `list_directory`, `execute_python`. Dùng MCP Python SDK nhánh 1.x được pin trong requirements để giữ API ví dụ ổn định. Đây là MCP server thật, không phải HTTP endpoint tự đặt tên MCP.

## Chạy từ gốc repo

```bash
source .venv/bin/activate
python -m pip install -r phase3/3.5_MCP/requirements.txt

# Custom client: initialize → tools/list → gọi cả 3 tools, không cần LLM:
python phase3/3.5_MCP/client.py

# Xem request/response JSON-RPC thô qua subprocess stdin/stdout:
python phase3/3.5_MCP/wire_demo.py

# Custom agent dùng LLM trong .env chung, tự khám phá schemas từ server:
python phase3/3.5_MCP/client.py --ask "Liệt kê thư mục rồi đọc hello.txt"
```

Không cần Phase 5 để chạy: custom agent tối giản trong `client.py` đã kết nối server qua MCP. Khi sang Phase 5 có thể tái sử dụng đoạn `ClientSession` và `session.call_tool`. Không tự sửa cấu hình Claude Desktop trên máy.

## Wire protocol cần hiểu

```text
Client → initialize (id=1, capabilities và protocolVersion)
Server → result (id=1, phiên bản đã thương lượng và capabilities)
Client → notifications/initialized (không id, không có response)
Client → tools/list (id=2)
Server → result.tools (tên, description, JSON Schema input)
Client → tools/call (id=3, name và arguments)
Server → result (content, isError)
```

Một request cụ thể:

```json
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"execute_python","arguments":{"code":"print(2+3)"}}}
```

Response cùng `id=3`, kết quả có `stdout: "5\n"`. JSON-RPC phân biệt request/response qua `id`, notification không có id. Lỗi protocol dùng trường `error`; lỗi thực thi tool thường nằm trong `result.isError`. Schema chỉ mô tả input, không tự khiến tool an toàn.

**stdio:** client khởi động server thành subprocess, ghi JSON mỗi dòng vào stdin, đọc stdout. Không in debug ra stdout trong server; logging SDK đi stderr.

**Streamable HTTP:** cùng method JSON-RPC, đóng gói trong HTTP POST tới `/mcp`; response có thể là JSON hoặc SSE. Client HTTP cần xử lý phiên bản và session headers theo giao thức; không chỉ thay stdin bằng một request HTTP tùy ý. Bản này chọn JSON response cho đơn giản.

Chạy HTTP nếu muốn xem bằng MCP Inspector:

```bash
python phase3/3.5_MCP/server.py --transport streamable-http
# Terminal khác:
npx @modelcontextprotocol/inspector
```

Chọn Streamable HTTP, URL `http://127.0.0.1:8000/mcp`. Server chỉ bind localhost.

## Giới hạn thực hành

`read_file`/`list_directory` chỉ truy cập `workspace/`, có thể đổi bằng `MCP_WORKSPACE`. `execute_python` chạy subprocess Python với timeout 5 giây, output trả về tối đa 10000 ký tự mỗi stream và thư mục tạm. **Đây không phải sandbox**: Python vẫn có quyền filesystem/network của user, timeout không quản lý toàn bộ process con hoặc dung lượng output trên đĩa. Chỉ chạy code tin cậy trên máy học tập. Custom agent hỏi duyệt trước tool này; demo chỉ chạy phép tính cố định.

Nguồn: [MCP Python SDK 1.x](https://github.com/modelcontextprotocol/python-sdk/tree/v1.x), [MCP specification](https://modelcontextprotocol.io/specification/latest).
