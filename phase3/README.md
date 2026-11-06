# Phase 3 — Các bài agent cơ bản

Chạy từ gốc repo, dùng chung `.venv` và `.env`. Không commit `.env` hoặc API keys.

| Bài | Nội dung | Chạy nhanh |
|---|---|---|
| [3.4](./3.4_LangGraph/README.md) | ReAct StateGraph + interrupt trước write_file | `python phase3/3.4_LangGraph/langgraph_agent.py demo` |
| [3.5](./3.5_MCP/README.md) | MCP tools + custom agent + JSON-RPC stdio | `python phase3/3.5_MCP/wire_demo.py` |
| [3.6](./3.6_MultiAgent/README.md) | Researcher → Writer → Reviewer, orchestrator message passing | `python phase3/3.6_MultiAgent/multi_agent.py --demo` |
| [3.7](./3.7_Observability/README.md) | Logging, Langfuse và dashboard | `python phase3/3.7_Observability/observed_pipeline.py demo` |
| [3.8](./3.8_RAG_Evals/README.md) | 20 golden questions + 3 eval metrics | `python phase3/3.8_RAG_Evals/evaluate.py --demo` |

Cài đủ dependency cho 3.5–3.8:

```bash
source .venv/bin/activate
python -m pip install -r phase3/3.5_MCP/requirements.txt \
  -r phase3/3.6_MultiAgent/requirements.txt \
  -r phase3/3.7_Observability/requirements.txt \
  -r phase3/3.8_RAG_Evals/requirements.txt
```

Các thư mục `outputs/` được ignore vì chứa trace/kết quả chạy cá nhân. Demo và kết quả model thật được phân biệt trong từng README. `assignment_common.py` chỉ giúp import lại code bài trước; không phải framework agent riêng.
