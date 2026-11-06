"""Gọi thẳng một tool nghiệp vụ (không qua MCP/LLM) và in envelope JSON, để xem tool trả gì.

    python tool_cli.py get_order '{"order_id": "DH1002"}'
    python tool_cli.py check_return '{"order_id": "DH1004", "reason": "defect"}'
    python tool_cli.py search_products '{"query": "tai nghe", "max_price": 2000000}'
    python tool_cli.py search_knowledge '{"query": "trả góp 0%"}'     # BM25, không nạp model
"""
import json
import os
import sys

from cs_support import shop
from cs_support.schemas import ToolError, ToolFailure, ToolResult

TOOLS = {'search_products': shop.search_products, 'get_order': shop.get_order, 'check_return': shop.check_return,
         'create_return': shop.create_return, 'cancel_order': shop.cancel_order}


def search_knowledge(query: str, top_k: int = 3, doc_type: str | None = None) -> list[dict]:
    os.environ.setdefault('CS_RAG_DENSE', '0')
    os.environ.setdefault('CS_RAG_RERANK', '0')
    from cs_support.mcp_server import retriever
    filters = {'doc_type': doc_type} if doc_type else None
    return [h.to_dict(max_chars=600) for h in retriever().search(query, top_k=top_k, filters=filters)]


TOOLS['search_knowledge'] = search_knowledge


def call(name: str, args: dict) -> ToolResult:
    try:
        return ToolResult(ok=True, data=TOOLS[name](**args))
    except ToolFailure as error:
        return ToolResult(ok=False, error=ToolError(code=error.code, message=error.message))
    except (TypeError, ValueError, KeyError) as error:
        return ToolResult(ok=False, error=ToolError(code='INVALID_ARGUMENT', message=str(error)))


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] not in TOOLS:
        raise SystemExit(f'Dùng: python tool_cli.py <{"|".join(TOOLS)}> \'<json args>\'')
    print(call(sys.argv[1], json.loads(sys.argv[2])).model_dump_json(indent=1))
