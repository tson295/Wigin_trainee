#!/bin/bash
# Bảng so sánh model / effort: mọi vai trò (orchestrator, sub-agent, responder) cùng một cấu hình; judge cố định.
set -u
cd "$(dirname "$0")"
source ../../.venv/bin/activate
run() {  # name model effort
  python run_eval.py --name "$1" --orch-model "$2" --orch-effort "$3" --agent-model "$2" --agent-effort "$3" --resume
}
run api-sonnet-medium claude-sonnet-5-5 medium   # baseline
run api-sonnet-low    claude-sonnet-5-5 low
run api-sonnet-high   claude-sonnet-5-5 high
run api-opus-medium   claude-opus-5-5   medium
run api-haiku-medium  claude-haiku-5-5  medium
