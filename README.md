# Wigin Trainee

- `phase1/`: Phase 1 assignments.
- `phase2/`: Phase 2 assignments (VAE, diffusion, DDIM, CFG, LoRA, flow matching, Flux/Qwen ComfyUI workflows).
- `phase3/3.1_DPO/`: Assignment 3.1, manual DPO loss and a small preference training run.
- `phase3/3.2_RAG/`: Assignment 3.2, a small RAG pipeline with three chunking strategies and Recall@5 evaluation.
- `phase3/3.3_ReAct/`: Assignment 3.3, a manual ReAct agent with web search, calculator, current time, and 10 multi-step questions.
- `phase3/3.9_CustomerSupport/`: Assignment 3.9, multi-agent customer support (A2A, MCP, RAG, LLMOps) with a Qwen2.5-3B orchestrator fine-tuned by LoRA SFT + DPO, compared against API LLMs.

## Cấu hình LLM dùng chung

Tất cả phase dùng cấu hình LLM tại `.env` ở gốc repo. Khi cài mới:

```bash
cp .env.example .env
```

Điền `LLM_API_KEY`, `LLM_API_URL` và `LLM_MODEL`. Endpoint phải tương thích Chat Completions.
3.2 RAG và 3.3 ReAct tự nạp file này bằng `python-dotenv`, kể cả khi chạy từ thư mục khác;
biến môi trường đã đặt sẵn được ưu tiên. Cài dependency bằng `requirements.txt` của bài tương ứng.
Phase 1, 2 và 3.1 hiện không gọi LLM API nên không cần key. Các bài dùng API mới cũng dùng cấu hình gốc này.
`.env` chứa key thật và được Git ignore; `.env.example` chỉ chứa cấu hình mẫu.
