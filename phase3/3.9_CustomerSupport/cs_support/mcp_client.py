"""MCP client cho sub-agent: kết nối server (stdio hoặc streamable HTTP), lấy tool schema,
gọi tool kèm trace context và parse envelope ToolResult.

    async with MCPToolbox.from_env(allowed={'search_knowledge'}) as box:
        specs = box.specs                       # list[ToolSpec] đưa cho LLM
        result, record = await box.call('search_knowledge', {'query': '...'})
"""
from __future__ import annotations

from contextlib import AsyncExitStack
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

from .config import ASSIGNMENT_DIR
from .llm import ToolSpec
from .schemas import ToolCallRecord, ToolError, ToolResult
from .telemetry import Tracer


class MCPToolbox:
    def __init__(self, *, url: str | None = None, command: list[str] | None = None,
                 env: dict[str, str] | None = None, allowed: set[str] | None = None):
        if bool(url) == bool(command):
            raise ValueError('Cần đúng một trong url (streamable HTTP) hoặc command (stdio)')
        self.url, self.command, self.env, self.allowed = url, command, env, allowed
        self.specs: list[ToolSpec] = []
        self._stack = AsyncExitStack()
        self._session: ClientSession | None = None

    @classmethod
    def from_env(cls, allowed: set[str] | None = None) -> 'MCPToolbox':
        """CS_MCP_URL (vd http://127.0.0.1:8100/mcp) nếu có, không thì tự spawn server qua stdio."""
        url = os.getenv('CS_MCP_URL')
        if url:
            return cls(url=url, allowed=allowed)
        script = Path(ASSIGNMENT_DIR / 'run_mcp_server.py')
        return cls(command=[sys.executable, str(script)], env=dict(os.environ), allowed=allowed)

    async def __aenter__(self) -> 'MCPToolbox':
        if self.url:
            read, write, _ = await self._stack.enter_async_context(streamable_http_client(self.url))
        else:
            params = StdioServerParameters(command=self.command[0], args=self.command[1:], env=self.env)
            read, write = await self._stack.enter_async_context(stdio_client(params))
        self._session = await self._stack.enter_async_context(ClientSession(read, write))
        await self._session.initialize()
        tools = (await self._session.list_tools()).tools
        missing = (self.allowed or set()) - {t.name for t in tools}
        if missing:
            raise RuntimeError(f'MCP server thiếu tool: {sorted(missing)}')
        self.specs = [ToolSpec(t.name, t.description or '', t.inputSchema) for t in tools
                      if self.allowed is None or t.name in self.allowed]
        return self

    async def __aexit__(self, *exc) -> None:
        await self._stack.aclose()

    async def call(self, name: str, arguments: dict[str, Any]) -> tuple[ToolResult, ToolCallRecord]:
        if self._session is None:
            raise RuntimeError('Dùng trong `async with`')
        started = time.perf_counter()
        if self.allowed is not None and name not in self.allowed:
            result = ToolResult(ok=False, error=ToolError(code='INVALID_ARGUMENT',
                                                          message=f'Agent không được phép dùng tool {name}'))
        elif '__invalid_json__' in arguments:
            result = ToolResult(ok=False, error=ToolError(code='INVALID_ARGUMENT',
                                                          message='Arguments không phải JSON hợp lệ'))
        else:
            raw = await self._session.call_tool(name, arguments, meta=Tracer.inject() or None)
            result = parse_result(raw)
        record = ToolCallRecord(name=name, arguments=arguments, ok=result.ok,
                                error_code=result.error.code if result.error else None,
                                latency_ms=round((time.perf_counter() - started) * 1000, 2))
        return result, record


def parse_result(raw: Any) -> ToolResult:
    """Ưu tiên structuredContent; fallback text JSON; server lạ không theo envelope → bọc lại."""
    payload = getattr(raw, 'structuredContent', None)
    if payload is None:
        text = ''.join(getattr(c, 'text', '') for c in raw.content)
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            payload = None
        if not isinstance(payload, dict) or 'ok' not in payload:
            if raw.isError:
                return ToolResult(ok=False, error=ToolError(code='INTERNAL', message=text[:500]))
            return ToolResult(ok=True, data=payload if payload is not None else text)
    return ToolResult.model_validate(payload)
