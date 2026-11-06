"""Chạy MCP server. stdout dành cho JSON-RPC khi dùng stdio.

    python phase3/3.9_CustomerSupport/run_mcp_server.py                         # stdio (agent tự spawn)
    python phase3/3.9_CustomerSupport/run_mcp_server.py --transport streamable-http  # :8100/mcp, dùng chung
"""
import argparse
import sys

from cs_support.mcp_server import retriever, server
from cs_support.schemas import ToolFailure

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--transport', choices=['stdio', 'streamable-http'], default='stdio')
    parser.add_argument('--lazy', action='store_true', help='Không nạp sẵn RAG index/model lúc khởi động')
    args = parser.parse_args()
    if not args.lazy:
        # Nạp embedding + reranker trước khi nhận request, để lần gọi đầu không gánh vài chục giây load model.
        try:
            retriever()
        except ToolFailure as error:
            print(f'RAG chưa sẵn sàng: {error.message}', file=sys.stderr)  # stderr: stdout là của JSON-RPC
    server.run(transport=args.transport)
