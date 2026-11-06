# Assignment 3.9 — Small LLM cho Multi-Agent Orchestration (CSKH)

Hệ thống chăm sóc khách hàng cho **TechViet**, một cửa hàng điện tử giả lập. Gồm 1 orchestrator và 3 sub-agent:

- **Orchestrator** giao từng việc cho sub-agent, đọc kết quả rồi mới quyết định bước tiếp theo.
- **3 sub-agent** (product, order, policy) giao tiếp với orchestrator qua **A2A** và dùng tool qua **MCP**.
- **Policy Agent** tra chính sách bằng **RAG** (hybrid search + rerank).

Phần được fine-tune là orchestrator: Qwen2.5-3B-Instruct, train bằng LoRA SFT rồi DPO.

```text
Khách ─► Orchestrator ──A2A (JSON-RPC)──► Product Agent ─┐
          │  (API Claude                 ► Order Agent  ─┼─MCP (HTTP)─► cs-support-tools
          │   hoặc Qwen2.5-3B/vLLM)      ► Policy Agent ─┘   search_products, get_order, check_return,
          │                                                   create_return, cancel_order, search_knowledge (RAG)
          └─► Responder (API) viết câu trả lời cuối
Trace JSONL (latency, token, cost) nối xuyên process qua A2A metadata và MCP _meta → outputs/runs/<run>/traces
```

## Kết quả

Đánh giá theo đề: so sánh **API LLM, Small LLM, SFT và DPO** về task success rate (LLM Judge Pass/Fail),
routing accuracy, Tool-call F1, latency và cost; và so sánh **đổi model / reasoning level** so với baseline.
Baseline API dùng Claude Sonnet 5.5 @ medium thay cho gpt-oss-120b @ medium.

- **Bộ test:** 41 hội thoại viết tay (`data/test_cases.json`), có hội thoại nhiều lượt và câu hỏi nhiều ý.
- **Judge:** Claude Opus 5.5 @ medium, chấm theo tham chiếu.
- **Routing accuracy:** tỉ lệ hội thoại gọi đúng tập agent cần gọi.
- **Cost:** tính theo giá token API, không gồm judge.

### 1. So sánh API LLM, Small LLM, SFT và DPO (vai trò orchestrator)

Sub-agent và responder cố định Claude Sonnet 5.5 @ medium; chỉ thay model orchestrator. Qwen tự host (vLLM, RTX A4000) nên phần orchestrator không có cost token.

| Orchestrator | Task success (LLM Judge Pass) | Routing accuracy | Tool-call F1 | Latency TB (s) | Cost/hội thoại |
|---|---|---|---|---|---|
| API LLM (Claude Sonnet 5.5 @ medium) | 95.1% | 100.0% | 0.968 | 12.74 | $0.0331 |
| Small LLM (Qwen2.5-3B, zero-shot) | 17.1% | 41.5% | 0.405 | 13.72 | $0.0118 |
| Small LLM + SFT (LoRA) | 80.5% | 85.4% | 0.919 | 14.83 | $0.0160 |
| Small LLM + SFT + DPO | 78.0% | 87.8% | 0.897 | 16.82 | $0.0157 |

### 2. Đổi model / reasoning level (so với baseline Sonnet 5.5 @ medium)

Mọi vai trò (orchestrator, 3 sub-agent, responder) dùng cùng cấu hình.

| Cấu hình | LLM Judge Pass | Tool-call F1 | Latency TB (s) | Cost/hội thoại |
|---|---|---|---|---|
| Sonnet 5.5 @ medium (baseline) | 95.1% | 0.968 | 12.74 (+0%) | $0.0331 (+0%) |
| Sonnet 5.5 @ low | 95.1% | 0.978 | 12.25 (-4%) | $0.0274 (-17%) |
| Sonnet 5.5 @ high | 95.1% | 0.978 | 13.01 (+2%) | $0.0292 (-12%) |
| Opus 5.5 @ medium | 97.6% | 0.989 | 17.54 (+38%) | $0.0721 (+117%) |
| Haiku 5.5 @ medium | 95.1% | 0.957 | 9.9 (-22%) | $0.0018 (-95%) |

### Nhận xét

- **Small LLM zero-shot không dùng được làm orchestrator** (17,1% pass). Nó hỏi lại khách quá nhiều (40 lần `ask_user`,
  API chỉ 4) và gần như không biết kết thúc lượt (3 lần `finish`, API 43).
- **SFT tạo bước nhảy lớn nhất:** 17,1% → 80,5% pass, Tool-call F1 0,40 → 0,92. Chỉ cần 630 mẫu.
  Điểm yếu còn lại là câu hỏi nhiều ý: xong agent đầu tiên là kết thúc luôn (t32, t34, t36).
- **DPO** tăng routing accuracy (85,4% → 87,8%), sửa được t33 (gọi đủ order + policy), nhưng task success giảm 1 ca
  (80,5% → 78,0%). Trên 41 ca, chênh 1 ca (2,4 điểm) chưa đủ để kết luận.
  Phần lớn cặp DPO là lỗi giả lập theo luật, dễ phân biệt (reward accuracy lên 1,0 rất nhanh), còn lỗi thật của SFT chỉ có 23.
  Muốn DPO hiệu quả hơn thì nên lấy mẫu model SFT nhiều lần trên prompt chưa thấy để có thêm lỗi thật.
- **Cost:** Qwen làm orchestrator giảm cost mỗi hội thoại khoảng 50%, vì chỉ còn sub-agent và responder gọi API.
  Đổi lại latency cao hơn: vLLM chạy trên GPU ở xa qua SSH tunnel, và 2 lần đánh giá chạy chung một GPU.
- **Đổi model / reasoning level:**
  - **Haiku 5.5 @ medium:** giữ 95,1% pass, nhanh hơn 22%, chỉ tốn 5% chi phí baseline. Đây là cấu hình tối ưu chi phí.
  - **Opus:** pass 97,6% nhưng đắt gấp 2,2 lần, chậm hơn 38%.
  - **Effort low/high của Sonnet:** không đổi chất lượng. Low rẻ hơn 17%.

Toàn bộ các lần chạy đánh giá tốn $12,73 API. Data huấn luyện do sub-agent Sonnet trong Claude Code sinh, không tốn API.

**Hugging Face**:
- Adapter SFT/DPO: [Tson29/qwen2.5-3b-cs-orchestrator-lora](https://huggingface.co/Tson29/qwen2.5-3b-cs-orchestrator-lora)
- Data và kết quả đánh giá: [Tson29/techviet-cs-orchestrator-data](https://huggingface.co/datasets/Tson29/techviet-cs-orchestrator-data)

## Thành phần

| File | Nội dung |
|---|---|
| `data/products.json`, `data/orders.json` | Catalog 13 sản phẩm và 16 đơn hàng giả lập. "Hôm nay" cố định là 2026-11-06 để chạy lại vẫn ra cùng kết quả |
| `data/knowledge/*.md` | 6 tài liệu chính sách cho RAG: đổi trả, bảo hành, vận chuyển, hủy đơn, thanh toán, liên hệ |
| `cs_support/shop.py` | Logic nghiệp vụ: tìm sản phẩm, tra đơn, điều kiện đổi trả (7 ngày / 30 ngày / bảo hành), tạo phiếu, hủy đơn |
| `cs_support/mcp_server.py`, `mcp_client.py` | MCP server: mọi tool trả cùng format `{ok, data, error{code}}`, tự ghi trace. Client giới hạn tool theo từng agent |
| `cs_support/agents.py`, `worker.py` | 3 sub-agent: vòng gọi tool của LLM, kết thúc bằng `submit_result` để trả kết quả có cấu trúc |
| `cs_support/a2a_server.py`, `a2a_client.py` | Mỗi agent là một A2A server có Agent Card; orchestrator gọi qua `AgentDirectory` |
| `cs_support/orchestrator.py` | Vòng lặp orchestrator (`call_agent` / `ask_user` / `finish`) kèm `check` kết quả bước trước, slots nhớ qua các lượt, responder |
| `cs_support/schemas.py` | Các format dùng chung. `DECISION_SCHEMA` ép output JSON cho cả Claude (structured output) và Qwen (vLLM guided decoding) |
| `cs_support/llm.py` | Một lớp gọi LLM chung cho Anthropic SDK và endpoint Chat Completions (vLLM). Có prompt caching, effort, structured output |
| `cs_support/telemetry.py` | LLMOps: span JSONL xuyên process, tổng hợp latency / token / cost theo trace |
| `cs_support/evaluation.py` | LLM Judge Pass/Fail, routing accuracy, Tool-call F1 |
| `cs_support/stack.py` | Bật/tắt cả cụm: MCP server và 3 agent, mỗi cái một process |
| `run_eval.py` | Chạy 1 cấu hình trên bộ test, ghi kết quả vào `outputs/runs/<name>/` |
| `run_api_matrix.sh`, `run_qwen_eval.sh`, `report.py` | Chạy bảng model/effort và các cấu hình Qwen; gộp kết quả thành `outputs/report.md` |
| `data/test_cases.json` | 41 hội thoại test viết tay, kèm đáp án tool/agent và tham chiếu cho judge |
| `data/gen/` | Data huấn luyện sinh bởi sub-agent Sonnet của Claude Code (`FORMAT.md`, `conv_A..E.jsonl`) |
| `build_sft.py`, `mine_dpo.py` | Kiểm tra data sinh và dựng mẫu SFT; tạo cặp DPO |
| `train/` | Chạy trên GPU (vast.ai, RTX A4000 16GB): `train_sft.py` (LoRA r=16, 2 epoch), `train_dpo.py` (β=0.1, 2 epoch, adapter SFT làm model tham chiếu), `serve.sh` + `serve_vllm.py` (vLLM + 2 LoRA) |
| `tool_cli.py` | Gọi thẳng một tool để xem output thật |

## Data huấn luyện

1. 5 sub-agent Sonnet, chạy trong Claude Code (không gọi API), mỗi agent viết 60 hội thoại cho một nhóm tình huống:
   - A: tra đơn và hủy đơn;
   - B: đổi trả và bảo hành;
   - C: sản phẩm;
   - D: chính sách và chào hỏi/ngoài phạm vi;
   - E: nhiều ý, nhiều lượt, agent gặp lỗi.

   Mỗi hội thoại gồm câu khách, quyết định của orchestrator và kết quả agent. Kết quả agent dựng từ output tool thật (`tool_cli.py`).
2. `build_sft.py` kiểm tra từng hội thoại:
   - đúng schema;
   - đúng quy tắc mỗi lượt;
   - tool đúng của agent;
   - chạy lại tool nghiệp vụ, `ok`/mã lỗi phải khớp.

   Sau đó nó phát lại hội thoại bằng chính `render_state` của orchestrator. Mỗi bước quyết định thành một mẫu `(prompt, JSON quyết định)`.
3. Tách theo hội thoại: 80% cho SFT, 20% để dành tìm lỗi cho DPO.
4. `mine_dpo.py` tạo cặp DPO, `chosen` là quyết định đúng, `rejected` lấy từ hai nguồn:
   - lỗi thật của model SFT trên các prompt nó chưa thấy;
   - lỗi giả lập theo luật: gọi nhầm agent, hỏi lại mã đơn đã có, đoán mò khi thiếu mã, gọi lại việc đã có kết quả,
     finish khi còn ý chưa xử lý, gọi agent cho câu chào hỏi.

Bộ test (`data/test_cases.json`) viết riêng. Sub-agent sinh data được dặn không mở file này.

## Chạy

```bash
source .venv/bin/activate
cd phase3/3.9_CustomerSupport
python -m pip install -r requirements.txt

# Baseline API (mọi vai trò Claude Sonnet 5.5 @ medium) trên bộ test
python run_eval.py --name api-sonnet-medium
./run_api_matrix.sh                             # thêm Sonnet low/high, Opus, Haiku

# Data → SFT/DPO (GPU trên vast)
python build_sft.py                              # data/sft/train.jsonl, dpo_pool.jsonl
scp data/sft/train.jsonl train/*.py train/serve.sh vast:/workspace/cs/   # train.jsonl vào /workspace/cs/data/
ssh vast 'source /workspace/venv/bin/activate && cd /workspace/cs && python train_sft.py'
ssh vast 'cd /workspace/cs && ./serve.sh'        # vLLM: qwen2.5-3b, cs-sft (+ cs-dpo khi đã train); tắt trước khi train
ssh -N -L 8000:127.0.0.1:8000 vast &             # tunnel về máy local
python mine_dpo.py                               # data/sft/dpo.jsonl
scp data/sft/dpo.jsonl vast:/workspace/cs/data/ && ssh vast 'source /workspace/venv/bin/activate && cd /workspace/cs && python train_dpo.py'

# Orchestrator = Qwen (sub-agent và responder giữ Sonnet @ medium)
URL=http://127.0.0.1:8000/v1/chat/completions
python run_eval.py --name qwen-zeroshot --orch-model qwen2.5-3b --orch-effort none --orch-api-url $URL
python run_eval.py --name qwen-sft      --orch-model cs-sft     --orch-effort none --orch-api-url $URL
python run_eval.py --name qwen-dpo      --orch-model cs-dpo     --orch-effort none --orch-api-url $URL

python report.py                                 # outputs/report.md
python trace_report.py --dir outputs/runs/qwen-sft/traces   # bảng trace / cây span của một hội thoại
```

Key Claude đọc từ `ANTHROPIC_API_KEY` (hoặc `Claude_api`) trong `.env` gốc repo.

## Quyết định thiết kế

- **Orchestrator chạy tuần tự:** giao một việc, đọc kết quả, rồi quyết định bước tiếp. Việc kiểm tra kết quả bước trước
  nằm luôn trong `check` của quyết định kế tiếp, không tốn thêm lần gọi model.
- **Mỗi lần gọi orchestrator độc lập:** toàn bộ state (hội thoại, slots, các bước trong lượt) được render thành text.
  Nhờ vậy một cặp (prompt, quyết định) là một mẫu SFT, và lúc train với lúc chạy dùng cùng một prompt.
- **Orchestrator không tự viết câu trả lời cuối:** responder (API) viết, để model 3B chỉ phải học định tuyến và lập kế hoạch.
  Câu hỏi lại khách (`ask_user`) thì orchestrator tự viết.
- **Ép output JSON cho mọi cấu hình:** Claude dùng structured output, vLLM dùng guided decoding (xgrammar, không cho
  khoảng trắng thừa). Nếu `agent`/`task` thừa khi action là `ask_user`/`finish` thì bỏ qua, không coi là hỏng.
- **Lỗi nghiệp vụ không phải exception với agent:** `NOT_FOUND`, `NOT_ELIGIBLE` là kết quả hợp lệ. Tool ghi
  (`create_return`, `cancel_order`) không sửa file data, nên chạy đánh giá nhiều lần vẫn cùng trạng thái.
- **Tool-call F1:** so khớp một-một theo tên tool và các tham số trong đáp án (không phân biệt hoa thường/dấu).
  Tham số tự do như `query` của search không chấm.
- **Cost:** tính theo bảng giá token Anthropic, gồm cả cache read/write, lấy từ trace. Qwen tự host nên không có giá token;
  chi phí thật của nó là giờ GPU.
