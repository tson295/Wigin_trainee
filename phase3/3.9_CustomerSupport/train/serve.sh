#!/bin/bash
# Serve Qwen2.5-3B + 2 LoRA bằng vLLM (OpenAI-compatible) trên 127.0.0.1:8000, chỉ truy cập qua SSH tunnel:
#   ssh -N -L 8000:127.0.0.1:8000 vast
# Model name: qwen2.5-3b (zero-shot), cs-sft, cs-dpo.
source /workspace/venv/bin/activate
cd /workspace/cs
LORAS=""
[ -f /workspace/cs/out/sft/adapter_config.json ] && LORAS="$LORAS cs-sft=/workspace/cs/out/sft"
[ -f /workspace/cs/out/dpo/policy/adapter_config.json ] && LORAS="$LORAS cs-dpo=/workspace/cs/out/dpo/policy"
exec python serve_vllm.py --model /workspace/models/qwen2.5-3b --served-model-name qwen2.5-3b \
  ${LORAS:+--enable-lora --max-lora-rank 16 --lora-modules $LORAS} \
  --max-model-len 8192 --gpu-memory-utilization 0.85 --host 127.0.0.1 --port 8000
