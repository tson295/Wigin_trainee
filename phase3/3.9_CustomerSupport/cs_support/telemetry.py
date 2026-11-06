"""Tracing nhẹ, xuyên process: orchestrator → (A2A) → sub-agent → (MCP) → tool.

Mỗi span ghi 1 dòng JSONL vào `outputs/traces/<service>.jsonl` khi kết thúc:
    trace_id, span_id, parent_id, service, name, kind, start, latency_ms, status, error, attrs

`kind`: conversation | orchestrator | agent | a2a | llm | tool | retrieval.
Span `llm` có attrs model/effort/tokens/cost_usd → cộng lại ra cost và latency theo trace.
Ngữ cảnh trace được truyền qua A2A message.metadata và MCP `_meta` (key TRACE_META_KEY).
JSONL là nguồn sự thật; dashboard/Langfuse đọc lại từ đây.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Iterator
from uuid import uuid4

from .config import TRACE_DIR
from .schemas import TRACE_META_KEY


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: str | None
    name: str
    kind: str
    attrs: dict[str, Any] = field(default_factory=dict)
    status: str = 'ok'
    error: str | None = None

    def set(self, **attrs: Any) -> None:
        self.attrs.update(attrs)

    def fail(self, error: str) -> None:
        self.status, self.error = 'error', error
# span là một đơn vị đo lường trong trace, có thể là cuộc gọi LLM, tool, hoặc bất kỳ thao tác nào cần theo dõi. 

@dataclass(frozen=True)
class _Ctx:
    trace_id: str
    span_id: str | None


_current: ContextVar[_Ctx | None] = ContextVar('cs_trace_ctx', default=None)


def new_id() -> str:
    return uuid4().hex[:16]
# id hash cho trace_id, span_id, parent_id; đủ dài để tránh trùng lặp trong 1 trace.


class Tracer:
    def __init__(self, service: str, trace_dir: Path | str | None = None):
        self.service = service
        # dịch vụ đang chạy tracer, ví dụ orchestrator, product, order, policy, tool_search_knowledge...
        self._trace_dir = Path(trace_dir) if trace_dir else None
        # path để ghi trace; nếu None thì đọc từ env CS_TRACE_DIR hoặc mặc định TRACE_DIR.
        self._lock = threading.Lock()


    @property
    def trace_dir(self) -> Path:
        # trả về thư mục trace, ưu tiên self._trace_dir, nếu None thì lấy từ env CS_TRACE_DIR, nếu env cũng None thì dùng TRACE_DIR mặc định.
        return self._trace_dir or Path(os.getenv('CS_TRACE_DIR') or TRACE_DIR)

    @property
    def path(self) -> Path:
        return self.trace_dir / f'{self.service}.jsonl'

    def _write(self, record: dict) -> None:
        with self._lock:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            with self.path.open('a', encoding='utf-8') as file:
                file.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')

    @contextmanager
    def span(self, name: str, kind: str = 'span', **attrs: Any) -> Iterator[Span]:
        parent = _current.get()
        trace_id = parent.trace_id if parent else new_id() + new_id()
        span = Span(trace_id, new_id(), parent.span_id if parent else None, name, kind, dict(attrs))
        token = _current.set(_Ctx(trace_id, span.span_id))
        started_wall, started = datetime.now(timezone.utc), time.perf_counter()
        try:
            yield span
        except BaseException as error:
            span.fail(f'{type(error).__name__}: {error}'[:500])
            raise
        finally:
            _current.reset(token)
            self._write({
                'trace_id': span.trace_id, 'span_id': span.span_id, 'parent_id': span.parent_id,
                'service': self.service, 'name': span.name, 'kind': span.kind,
                'start': started_wall.isoformat(),
                'latency_ms': round((time.perf_counter() - started) * 1000, 2),
                'status': span.status, 'error': span.error, 'attrs': span.attrs,
            })

    @staticmethod
    def inject() -> dict[str, Any]:
        """Metadata để gắn vào A2A message / MCP request."""
        ctx = _current.get()
        if not ctx:
            return {}
        return {TRACE_META_KEY: {'trace_id': ctx.trace_id, 'parent_span_id': ctx.span_id}}

    @staticmethod
    @contextmanager
    def continue_from(meta: dict[str, Any] | None) -> Iterator[None]:
        """Ở phía server: span tạo trong block này là con của span phía client."""
        info = (meta or {}).get(TRACE_META_KEY) or {}
        if not info.get('trace_id'):
            yield
            return
        token = _current.set(_Ctx(str(info['trace_id']), info.get('parent_span_id')))
        try:
            yield
        finally:
            _current.reset(token)

    @staticmethod
    def current_trace_id() -> str | None:
        ctx = _current.get()
        return ctx.trace_id if ctx else None


# ---------------------------------------------------------------- đọc lại trace


def load_spans(trace_dir: Path | str | None = None) -> list[dict]:
    trace_dir = Path(trace_dir or os.getenv('CS_TRACE_DIR') or TRACE_DIR)
    spans = []
    for path in sorted(trace_dir.glob('*.jsonl')):
        with path.open(encoding='utf-8') as file:
            spans.extend(json.loads(line) for line in file if line.strip())
    return spans


def summarize_trace(spans: list[dict]) -> dict[str, Any]:
    """Tổng hợp 1 trace: latency của root, cost/token LLM, số tool call, theo service."""
    if not spans:
        raise ValueError('Trace rỗng')
    ids = {s['span_id'] for s in spans}
    roots = [s for s in spans if s['parent_id'] not in ids]
    llm = [s for s in spans if s['kind'] == 'llm']
    costs = [s['attrs'].get('cost_usd') for s in llm]
    by_service: dict[str, dict[str, float]] = defaultdict(lambda: {'llm_calls': 0, 'cost_usd': 0.0})
    for s in llm:
        by_service[s['service']]['llm_calls'] += 1
        by_service[s['service']]['cost_usd'] += s['attrs'].get('cost_usd') or 0.0
    return {
        'trace_id': spans[0]['trace_id'],
        'root': roots[0]['name'] if len(roots) == 1 else [r['name'] for r in roots],
        'latency_ms': max(r['latency_ms'] for r in roots),
        'llm_calls': len(llm),
        # input_tokens = token chưa cache; tổng input thật = input + cache_read + cache_write.
        'input_tokens': sum(s['attrs'].get('input_tokens') or 0 for s in llm),
        'cache_read_tokens': sum(s['attrs'].get('cache_read_tokens') or 0 for s in llm),
        'cache_write_tokens': sum(s['attrs'].get('cache_write_tokens') or 0 for s in llm),
        'output_tokens': sum(s['attrs'].get('output_tokens') or 0 for s in llm),
        # Có call không biết giá → tổng cost None thay vì báo thiếu.
        'cost_usd': None if any(c is None for c in costs) else round(sum(costs), 6),
        'tool_calls': sum(1 for s in spans if s['kind'] == 'tool'),
        'errors': sum(1 for s in spans if s['status'] != 'ok'),
        'by_service': dict(by_service),
    }


def render_tree(spans: list[dict]) -> str:
    children: dict[str | None, list[dict]] = defaultdict(list)
    ids = {s['span_id'] for s in spans}
    for s in sorted(spans, key=lambda s: s['start']):
        children[s['parent_id'] if s['parent_id'] in ids else None].append(s)
    lines: list[str] = []

    def walk(parent: str | None, depth: int) -> None:
        for s in children.get(parent, []):
            extra = ''
            if s['kind'] == 'llm':
                a = s['attrs']
                extra = (f" {a.get('model')} in={a.get('input_tokens')} cache_r={a.get('cache_read_tokens')}"
                         f" cache_w={a.get('cache_write_tokens')} out={a.get('output_tokens')} {'n/a' if a.get('cost_usd') is None else f"{a['cost_usd']:.6f}"}")
            elif s['kind'] == 'tool':
                extra = f" ok={s['attrs'].get('ok')}"
            flag = '' if s['status'] == 'ok' else f"  ✗ {s['error']}"
            lines.append(f"{'  ' * depth}- [{s['service']}] {s['kind']}:{s['name']} {s['latency_ms']:.0f}ms{extra}{flag}")
            walk(s['span_id'], depth + 1)

    walk(None, 0)
    return '\n'.join(lines)
