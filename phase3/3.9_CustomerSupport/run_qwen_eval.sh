#!/bin/bash
# Orchestrator = Qwen2.5-3B qua vLLM (tunnel ssh -L 8000), sub-agent + responder giữ Sonnet 5.5 @ medium.
# Dùng: ./run_qwen_eval.sh <run-name> <vllm-model> [port-offset]
set -u
cd "$(dirname "$0")"
source ../../.venv/bin/activate
python run_eval.py --name "$1" --orch-model "$2" --orch-effort none \
  --orch-api-url http://127.0.0.1:8000/v1/chat/completions --port-offset "${3:-100}" --resume
