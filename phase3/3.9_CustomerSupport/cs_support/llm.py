"""Lớp gọi LLM trung lập provider, có tool use, ghi span `llm` (token, cost, latency).

Mỗi `Chat` giữ lịch sử ở dạng gốc của provider (Anthropic content blocks / OpenAI messages),
nên block thinking và tool_use được trả lại nguyên vẹn qua các vòng tool.

    chat = make_chat(model_spec('agent'), system='...', tools=[ToolSpec(...)])
    chat.add_user('...')
    resp = await chat.step()
    chat.add_tool_results([ToolOutput(call.id, '{"ok": true}')])

Provider:
- anthropic: SDK chính thức `anthropic` (AsyncAnthropic).
- openai_compat: endpoint Chat Completions (Qwen2.5-3B tự host bằng vLLM, có LoRA SFT/DPO).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
from dataclasses import dataclass, field
import json
import os
import time
from typing import Any

from .config import ModelSpec, anthropic_api_key, openai_compat_api_key
from .pricing import cost_usd
from .telemetry import Tracer


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolOutput:
    call_id: str
    content: str
    is_error: bool = False


@dataclass
class Usage:
    input_tokens: int | None = None        # token input chưa cache
    output_tokens: int | None = None       # gồm cả token reasoning
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: str  # end | tool_use | max_tokens | refusal | <khác của provider>
    model: str
    usage: Usage = field(default_factory=Usage)
    latency_ms: float = 0.0
    request_id: str | None = None

    @property
    def cost_usd(self) -> float | None:
        u = self.usage
        return cost_usd(self.model, u.input_tokens, u.output_tokens, u.cache_read_tokens, u.cache_write_tokens)


class Chat(ABC):
    def __init__(self, spec: ModelSpec, system: str, tools: list[ToolSpec] | None = None,
                 tracer: Tracer | None = None, max_tokens: int = 16000, name: str = 'llm'):
        self.spec, self.system, self.tools = spec, system, list(tools or [])
        self.tracer, self.max_tokens, self.name = tracer, max_tokens, name
        self.messages: list[Any] = []

    @abstractmethod
    def add_user(self, text: str) -> None: ...

    @abstractmethod
    def add_tool_results(self, outputs: list[ToolOutput]) -> None: ...

    @abstractmethod
    async def _call(self, output_schema: dict | None) -> LLMResponse: ...

    async def step(self, output_schema: dict | None = None) -> LLMResponse:
        """Một lần gọi model. `output_schema`: JSON schema để ép output có cấu trúc."""
        if not self.tracer:
            return await self._call(output_schema)
        with self.tracer.span(self.name, kind='llm', model=self.spec.model, effort=self.spec.effort,
                              provider=self.spec.provider) as span:
            response = await self._call(output_schema)
            u = response.usage
            span.set(served_model=response.model, stop_reason=response.stop_reason,
                     input_tokens=u.input_tokens, output_tokens=u.output_tokens,
                     cache_read_tokens=u.cache_read_tokens, cache_write_tokens=u.cache_write_tokens,
                     cost_usd=response.cost_usd, tool_calls=[c.name for c in response.tool_calls],
                     request_id=response.request_id)
            return response


# ---------------------------------------------------------------- Anthropic

_anthropic_clients: dict[int, Any] = {}


def _anthropic():
    # Một client cho mỗi event loop: httpx async client không dùng chung được giữa các loop
    # (vd nhiều lần asyncio.run, hoặc uvicorn chạy ở thread riêng).
    loop_id = id(asyncio.get_running_loop())
    if loop_id not in _anthropic_clients:
        import anthropic
        key = anthropic_api_key()
        if not key:
            raise RuntimeError('Thiếu ANTHROPIC_API_KEY (hoặc Claude_api) trong .env')
        _anthropic_clients[loop_id] = anthropic.AsyncAnthropic(api_key=key, max_retries=4)
    return _anthropic_clients[loop_id]


_ANTHROPIC_STOP = {'end_turn': 'end', 'tool_use': 'tool_use', 'max_tokens': 'max_tokens', 'refusal': 'refusal'}


class AnthropicChat(Chat):
    def add_user(self, text: str) -> None:
        self.messages.append({'role': 'user', 'content': text})

    def add_tool_results(self, outputs: list[ToolOutput]) -> None:
        # Mọi tool_result của một lượt phải nằm trong MỘT user message.
        self.messages.append({'role': 'user', 'content': [
            {'type': 'tool_result', 'tool_use_id': o.call_id, 'content': o.content, 'is_error': o.is_error}
            for o in outputs]})

    async def _call(self, output_schema: dict | None) -> LLMResponse:
        params: dict[str, Any] = {
            'model': self.spec.model, 'max_tokens': self.max_tokens, 'system': self.system,
            'messages': self.messages,
            # System + tools cố định → auto-cache phần prefix, giảm cost các vòng sau.
            'cache_control': {'type': 'ephemeral'},
        }
        if self.tools:
            params['tools'] = [{'name': t.name, 'description': t.description, 'input_schema': t.input_schema}
                               for t in self.tools]
        output_config: dict[str, Any] = {}
        if self.spec.effort:
            output_config['effort'] = self.spec.effort
        if output_schema:
            output_config['format'] = {'type': 'json_schema', 'schema': output_schema}
        if output_config:
            params['output_config'] = output_config

        client = _anthropic()
        started = time.perf_counter()
        response = await client.messages.create(**params)
        latency = (time.perf_counter() - started) * 1000

        self.messages.append({'role': 'assistant', 'content': response.content})
        u = response.usage
        return LLMResponse(
            text=''.join(b.text for b in response.content if b.type == 'text'),
            tool_calls=[ToolCall(b.id, b.name, dict(b.input)) for b in response.content if b.type == 'tool_use'],
            stop_reason=_ANTHROPIC_STOP.get(response.stop_reason, str(response.stop_reason)),
            model=response.model,
            usage=Usage(u.input_tokens, u.output_tokens, u.cache_read_input_tokens or 0,
                        u.cache_creation_input_tokens or 0),
            latency_ms=latency, request_id=getattr(response, '_request_id', None))


# ---------------------------------------------------------------- OpenAI-compatible (small LLM qua vLLM)

class OpenAICompatChat(Chat):
    def add_user(self, text: str) -> None:
        self.messages.append({'role': 'user', 'content': text})

    def add_tool_results(self, outputs: list[ToolOutput]) -> None:
        for o in outputs:
            content = o.content if not o.is_error else f'ERROR: {o.content}'
            self.messages.append({'role': 'tool', 'tool_call_id': o.call_id, 'content': content})

    async def _call(self, output_schema: dict | None) -> LLMResponse:
        import httpx

        if not self.spec.api_url:
            raise RuntimeError('Thiếu LLM_API_URL (hoặc CS_<ROLE>_API_URL) cho model ' + self.spec.model)
        body: dict[str, Any] = {
            'model': self.spec.model, 'max_tokens': self.max_tokens,
            'messages': [{'role': 'system', 'content': self.system}, *self.messages],
            'temperature': float(os.getenv('CS_TEMPERATURE', '0')),  # greedy: kết quả đánh giá lặp lại được
        }
        if self.tools:
            body['tools'] = [{'type': 'function', 'function': {
                'name': t.name, 'description': t.description, 'parameters': t.input_schema}} for t in self.tools]
        if self.spec.effort:
            body['reasoning_effort'] = self.spec.effort
        if output_schema:
            body['response_format'] = {'type': 'json_schema',
                                       'json_schema': {'name': 'output', 'schema': output_schema}}
        headers = {'Content-Type': 'application/json'}
        key = openai_compat_api_key()
        if key:
            headers['Authorization'] = f'Bearer {key}'

        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=120) as client:
            for attempt in range(4):
                http = await client.post(self.spec.api_url, headers=headers, json=body)
                if http.status_code not in (429, 500, 502, 503, 504) or attempt == 3:
                    break
                await asyncio.sleep(2 ** attempt)
            http.raise_for_status()
            payload = http.json()
        latency = (time.perf_counter() - started) * 1000

        choice = payload['choices'][0]
        message = {k: v for k, v in choice['message'].items() if v is not None}
        self.messages.append(message)
        calls = []
        for call in message.get('tool_calls') or []:
            raw = call['function'].get('arguments') or '{}'
            try:
                args = json.loads(raw) if isinstance(raw, str) else dict(raw)
            except json.JSONDecodeError:
                args = {'__invalid_json__': raw}  # để worker trả lỗi INVALID_ARGUMENT cho model
            calls.append(ToolCall(call['id'], call['function']['name'], args))
        usage = payload.get('usage') or {}
        cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens') or 0
        prompt = usage.get('prompt_tokens')
        finish = choice.get('finish_reason')
        stop = 'tool_use' if calls else {'stop': 'end', 'length': 'max_tokens',
                                         'content_filter': 'refusal'}.get(finish, str(finish))
        return LLMResponse(
            text=message.get('content') or '', tool_calls=calls, stop_reason=stop,
            model=payload.get('model') or self.spec.model,
            usage=Usage(None if prompt is None else prompt - cached, usage.get('completion_tokens'), cached, 0),
            latency_ms=latency, request_id=payload.get('id'))


def make_chat(spec: ModelSpec, system: str, tools: list[ToolSpec] | None = None, *,
              tracer: Tracer | None = None, max_tokens: int = 16000, name: str = 'llm') -> Chat:
    cls = {'anthropic': AnthropicChat, 'openai_compat': OpenAICompatChat}[spec.provider]
    return cls(spec, system, tools, tracer, max_tokens, name)
