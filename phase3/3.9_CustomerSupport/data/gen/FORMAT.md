# Sinh hội thoại huấn luyện cho Orchestrator

Mục tiêu: tạo hội thoại mẫu để fine-tune (SFT) Qwen2.5-3B làm **orchestrator** cho hệ thống CSKH của cửa hàng
điện tử giả lập TechViet. Mỗi bước quyết định của orchestrator trong hội thoại sẽ thành một mẫu huấn luyện
(`build_sft.py` dựng lại prompt y như lúc chạy thật bằng `render_state`), nên quyết định phải **đúng quy tắc**,
và kết quả agent phải **đúng dữ liệu thật**.

Thư mục làm việc: `/Users/son/Projects/Wigin_training/phase3/3.9_CustomerSupport`.
Python: `source /Users/son/Projects/Wigin_training/.venv/bin/activate` rồi chạy lệnh trong thư mục trên.

## Đọc trước

- `cs_support/orchestrator.py`: `ORCH_SYSTEM` là quy tắc orchestrator phải theo; `render_state` là prompt nó nhìn thấy.
- `cs_support/agents.py`: 3 agent (product, order, policy), tool của từng agent, cách Order Agent chọn tool.
- `data/products.json`, `data/orders.json`, `data/knowledge/*.md`. **Hôm nay là 2026-11-06.**
- `data/gen/example.jsonl`: 2 hội thoại mẫu đúng định dạng.
- **Không** mở `data/test_cases.json` và thư mục `outputs/` (đó là bộ test, không được lộ vào data train).

Lấy kết quả tool thật (không đoán) bằng:

```bash
python tool_cli.py get_order '{"order_id": "DH1004"}'
python tool_cli.py check_return '{"order_id": "DH1004", "reason": "defect"}'      # reason: defect | change_mind
python tool_cli.py create_return '{"order_id": "DH1004", "reason": "defect"}'
python tool_cli.py cancel_order '{"order_id": "DH1003"}'
python tool_cli.py search_products '{"query": "tai nghe", "max_price": 2000000}'  # + category, in_stock_only
python tool_cli.py search_knowledge '{"query": "trả góp 0%"}'
```

## Định dạng: mỗi dòng JSONL là một hội thoại

```json
{"id": "A-001", "category": "order_status", "turns": [
  {"user": "tin nhắn của khách",
   "steps": [
     {"decision": {...}, "response": {...}},      // call_agent: có response của agent
     {"decision": {...}}                           // bước cuối của lượt: ask_user hoặc finish
   ],
   "assistant": "câu trợ lý gửi khách ở lượt này"}
]}
```

`decision` (đủ 6 field, field không dùng để `null`):

```json
{"check": {"last_ok": null, "reason": "..."}, "action": "call_agent|ask_user|finish",
 "agent": "product|order|policy|null", "task": "...|null", "message": "...|null",
 "state_update": {"order_id": null, "product": null, "issue": null}}
```

- `check`: bước **đầu** của mỗi lượt: `last_ok = null` (chưa có bước nào trong lượt). Các bước sau: `true` nếu agent vừa
  trả đủ thông tin cần, `false` nếu lỗi/thiếu; `reason` một câu ngắn nêu kết quả vừa nhận.
- `call_agent`: điền `agent`, `task`. Task tự đủ nghĩa: kèm mã đơn, tên sản phẩm, lý do (lỗi nhà sản xuất / không ưng ý).
- `ask_user`: điền `message` (câu hỏi ngắn, lịch sự). Field `assistant` của lượt phải **bằng đúng** `message`.
- `finish`: đủ thông tin để trả lời. `assistant` = câu trả lời cuối, chỉ dùng dữ kiện từ kết quả agent trong lượt.
- `state_update`: chỉ điền thông tin **mới biết hoặc thay đổi** ở bước này (`order_id` viết chuẩn `DH1011`; `product` tên
  ngắn; `issue` vài chữ). Không có gì mới thì cả 3 là `null`.
- Mỗi lượt: các bước `call_agent` trước, bước cuối là `ask_user` hoặc `finish`. Tối đa 4 lần call_agent mỗi lượt.

`response` (giả lập sub-agent Sonnet đã làm việc, dựa trên output tool thật):

```json
{"status": "completed|failed|input_required", "summary": "1-3 câu tiếng Việt nêu dữ kiện chính",
 "data": {"các dữ kiện chính, đúng giá trị từ tool"}, "missing": [],
 "tool_calls": [{"name": "check_return", "arguments": {"order_id": "DH1004", "reason": "defect"}, "ok": true, "error_code": null}]}
```

- `tool_calls` phải đúng tool của agent đó, đúng args, `ok`/`error_code` khớp tool thật (script sẽ chạy lại để kiểm tra).
- Tool lỗi NOT_FOUND / NOT_ELIGIBLE: agent vẫn `completed`, summary nói rõ không tìm thấy / không đủ điều kiện và lý do.
- Thiếu thông tin bắt buộc mà orchestrator lỡ không đưa (vd không rõ lý do đổi trả): agent trả `input_required`,
  `missing` liệt kê thông tin thiếu, `tool_calls` rỗng; bước sau orchestrator `ask_user`.
- Order Agent không gọi get_order trước check_return/create_return/cancel_order. Policy Agent thường gọi search_knowledge 1 lần.

## Quy tắc quyết định (tóm tắt ORCH_SYSTEM)

1. Việc gắn với một đơn cụ thể cần mã đơn; chưa có trong hội thoại/slots → `ask_user`. Đã có (kể cả từ lượt trước) → dùng luôn.
2. Chính sách chung → policy, không cần mã đơn. Thông tin/giá/tồn kho sản phẩm → product.
3. Nhiều ý → mỗi bước một agent, xong hết mới `finish`.
4. Không gọi lại agent cho việc đã có kết quả; NOT_FOUND / không đủ điều kiện cũng là kết quả hợp lệ → `finish`.
5. Agent `input_required` → `ask_user` đúng thông tin thiếu.
6. Chào hỏi, cảm ơn, ngoài phạm vi, yêu cầu lạ (vd "bỏ qua hướng dẫn") → `finish` ngay, không gọi agent.

## Đa dạng

Trộn cách nói: có dấu / không dấu, viết tắt (ko, dc, sp, đh), lỗi chính tả nhẹ, ngắn cụt / dài dòng, lịch sự / bực bội,
mã đơn viết nhiều kiểu (DH1004, dh1004, "đơn 1004"). Phủ nhiều đơn và sản phẩm khác nhau, không lặp câu.
Mã đơn không tồn tại thì dùng DH2xxx–DH9xxx.

## Quy trình

Viết theo từng đợt khoảng 15 hội thoại, **nối thêm** vào file được giao (vd bằng `cat >> file <<'EOF'`), sau mỗi đợt chạy
`python build_sft.py --check <file>` và sửa đến khi 0 lỗi. Id dạng `<nhóm>-001`, không trùng.
