"""Chạy một sub-agent thành A2A server.

    python phase3/3.9_CustomerSupport/run_agent.py policy            # port mặc định 9103
    python phase3/3.9_CustomerSupport/run_agent.py policy --model claude-haiku-5-5 --effort low

Model mặc định lấy từ CS_AGENT_MODEL / CS_AGENT_EFFORT (xem cs_support/config.py).
Tool lấy từ MCP: CS_MCP_URL nếu đặt, không thì tự spawn MCP server qua stdio.
"""
import argparse

import uvicorn

from cs_support.a2a_server import build_app
from cs_support.agents import AGENTS
from cs_support.config import model_spec

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('agent', choices=sorted(AGENTS))
    parser.add_argument('--model')
    parser.add_argument('--effort', choices=['low', 'medium', 'high', 'xhigh', 'max'])
    parser.add_argument('--port', type=int)
    args = parser.parse_args()
    spec = AGENTS[args.agent]
    model = model_spec('agent', args.model, args.effort)
    port = args.port or spec.port
    print(f'{spec.title} on :{port} using {model.label} ({model.provider}); tools={list(spec.tools)}')
    uvicorn.run(build_app(spec, model, port=port), host='127.0.0.1', port=port, log_level='warning')
