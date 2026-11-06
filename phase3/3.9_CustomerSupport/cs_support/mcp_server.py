"""MCP server expose tools cho các sub-agent.

Mọi tool đi qua `TracedMCP.call_tool`, nên tự động:
- nối trace từ client (request `_meta`) và ghi span `tool` (args, ok, error_code, latency);
- trả envelope `ToolResult` {ok, data, error} dạng JSON + structuredContent, `isError` khớp `ok`;
- đổi exception thành mã lỗi: ToolFailure → mã nghiệp vụ, sai args → INVALID_ARGUMENT, bug → INTERNAL.

Tool viết như hàm Python bình thường, trả `data`; lỗi nghiệp vụ thì `raise ToolFailure(...)`:

    @server.cs_tool()
    def get_order(order_id: str) -> dict:
        '''Tra cứu đơn hàng theo mã.'''
        ...

Tools: `search_knowledge` (RAG trên data/knowledge) và tool nghiệp vụ của cửa hàng giả lập
(`search_products`, `get_order`, `check_return`, `create_return`, `cancel_order`, logic ở shop.py).
"""
from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
from typing import Any

from mcp import types
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError as MCPToolError
from pydantic import ValidationError

from . import shop
from .config import ASSIGNMENT_DIR
from .schemas import ToolError, ToolFailure, ToolResult
from .telemetry import Tracer

tracer = Tracer('mcp-tools')


class TracedMCP(FastMCP):
    # thay dổi cách mà mcp server tạo tool schema vì mục đích ta muốn trace
    def cs_tool(self, name: str | None = None, description: str | None = None):
        # structured_output=False: envelope do call_tool tự dựng, không để FastMCP sinh outputSchema.
        return self.tool(name=name, description=description, structured_output=False)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> types.CallToolResult:
        context = self.get_context()
        request = context.request_context
        meta = request.meta.model_dump() if request is not None and request.meta is not None else {}
        with Tracer.continue_from(meta), tracer.span(name, kind='tool', arguments=arguments) as span:
            try:
                data = await self._tool_manager.call_tool(name, arguments, context=context, convert_result=False)
                result = ToolResult(ok=True, data=data)
            except MCPToolError as error:
                result = ToolResult(ok=False, error=_to_error(error))
            span.set(ok=result.ok, error_code=result.error.code if result.error else None)
            if result.error:
                span.set(error_message=result.error.message)
            payload = result.model_dump(mode='json')
            return types.CallToolResult(
                content=[types.TextContent(type='text', text=result.model_dump_json())],
                structuredContent=payload, isError=not result.ok)


def _to_error(error: MCPToolError) -> ToolError:
    cause = error.__cause__
    if isinstance(cause, ToolFailure):
        return ToolError(code=cause.code, message=cause.message)
    if isinstance(cause, (ValidationError, ValueError, TypeError)) or str(error).startswith('Unknown tool'):
        return ToolError(code='INVALID_ARGUMENT', message=str(cause or error)[:500])
    return ToolError(code='INTERNAL', message=f'{type(cause).__name__}: {cause}'[:500] if cause else str(error))


server = TracedMCP('cs-support-tools', host=os.getenv('CS_MCP_HOST', '127.0.0.1'),
                   port=int(os.getenv('CS_MCP_PORT', '8100')), json_response=True,
                   log_level=os.getenv('CS_MCP_LOG_LEVEL', 'WARNING'))


# ---------------------------------------------------------------- RAG tool


@lru_cache(maxsize=1)
def retriever():
    from .rag import HybridRetriever
    kb_dir = Path(os.getenv('CS_KB_DIR') or ASSIGNMENT_DIR / 'data' / 'knowledge')
    if not kb_dir.exists():
        raise ToolFailure('UNAVAILABLE', f'Chưa có knowledge base tại {kb_dir} (đặt CS_KB_DIR)')
    return HybridRetriever.from_directory(
        kb_dir, dense=os.getenv('CS_RAG_DENSE', '1') != '0', rerank=os.getenv('CS_RAG_RERANK', '1') != '0')


@server.cs_tool()
def search_knowledge(query: str, top_k: int = 5, doc_type: str | None = None) -> list[dict]:
    """Tìm trong tài liệu sản phẩm và chính sách (hybrid BM25 + vector, có rerank).

    Args:
        query: câu hỏi hoặc từ khóa, tiếng Việt có hoặc không dấu.
        top_k: số đoạn trả về (1-10).
        doc_type: lọc theo loại tài liệu trong front matter, ví dụ "policy" hoặc "product".
    """
    if not 1 <= top_k <= 10:
        raise ToolFailure('INVALID_ARGUMENT', 'top_k phải trong khoảng 1-10')
    filters = {'doc_type': doc_type} if doc_type else None
    with tracer.span('hybrid_search', kind='retrieval', query=query, top_k=top_k, filters=filters) as span:
        hits = retriever().search(query, top_k=top_k, filters=filters)
        span.set(hits=[{'chunk_id': h.chunk.chunk_id, **{k: round(v, 4) for k, v in h.scores.items()}}
                       for h in hits])
    return [h.to_dict(max_chars=1500) for h in hits]


# ---------------------------------------------------------------- Tool nghiệp vụ (logic ở shop.py)


@server.cs_tool()
def search_products(query: str | None = None, category: str | None = None,
                    max_price: int | None = None, in_stock_only: bool = False) -> list[dict]:
    """Tìm sản phẩm trong catalog, trả tối đa 5 sản phẩm (giá VND, tồn kho, bảo hành, thông số).

    Args:
        query: từ khóa tên/tính năng, vd "tai nghe chống ồn", "VietBook Air".
        category: lọc loại: tai nghe, loa, chuột, bàn phím, laptop, điện thoại, đồng hồ, phụ kiện, màn hình.
        max_price: giá tối đa (VND), vd 2000000 cho "dưới 2 triệu".
        in_stock_only: chỉ lấy sản phẩm còn hàng.
    """
    return shop.search_products(query, category, max_price, in_stock_only)


@server.cs_tool()
def get_order(order_id: str) -> dict:
    """Tra cứu đơn hàng: trạng thái (processing/shipping/delivered/cancelled), ngày giao, đơn vị vận chuyển, sản phẩm.

    Args:
        order_id: mã đơn dạng DH + 4 chữ số, vd DH1001.
    """
    return shop.get_order(order_id)


@server.cs_tool()
def check_return(order_id: str, reason: str) -> dict:
    """Kiểm tra đơn có được đổi trả / đổi mới / bảo hành không (chỉ kiểm tra, không tạo phiếu).

    Args:
        order_id: mã đơn, vd DH1001.
        reason: "defect" (lỗi do nhà sản xuất) hoặc "change_mind" (không ưng ý, muốn trả).
    """
    return shop.check_return(order_id, reason)


@server.cs_tool()
def create_return(order_id: str, reason: str, note: str | None = None) -> dict:
    """Tạo phiếu đổi trả / bảo hành. Tool tự kiểm tra điều kiện; không đủ điều kiện → lỗi NOT_ELIGIBLE.

    Args:
        order_id: mã đơn, vd DH1001.
        reason: "defect" hoặc "change_mind".
        note: mô tả ngắn tình trạng sản phẩm.
    """
    return shop.create_return(order_id, reason, note)


@server.cs_tool()
def cancel_order(order_id: str) -> dict:
    """Hủy đơn hàng. Chỉ hủy được đơn đang xử lý (processing); trường hợp khác → lỗi NOT_ELIGIBLE.

    Args:
        order_id: mã đơn, vd DH1003.
    """
    return shop.cancel_order(order_id)
