"""Vòng tool-use của một sub-agent: LLM ↔ MCP tools → AgentResponse.

Agent kết thúc bằng tool ảo `submit_result` (không đi qua MCP) để output luôn có cấu trúc.
Model trả text thuần thay vì gọi submit_result → vẫn nhận, coi text là summary (status completed).
"""
from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from .agents import AgentSpec, system_prompt
from .config import ModelSpec
from .llm import ToolOutput, ToolSpec, make_chat
from .schemas import AgentRequest, AgentResponse, ToolCallRecord
from .telemetry import Tracer

SUBMIT = ToolSpec(
    name='submit_result',
    description='Gửi kết quả cuối cùng cho orchestrator. Gọi đúng một lần khi xong việc.',
    input_schema={
        'type': 'object',
        'properties': {
            'status': {'type': 'string', 'enum': ['completed', 'failed', 'input_required']},
            'summary': {'type': 'string', 'description': 'Tóm tắt kết quả, tiếng Việt'},
            'data': {'type': 'object', 'description': 'Dữ kiện có cấu trúc lấy từ tool'},
            'missing': {'type': 'array', 'items': {'type': 'string'},
                        'description': 'Thông tin còn thiếu, khi status=input_required'},
        },
        'required': ['status', 'summary'],
    },
)


def render_request(request: AgentRequest) -> str:
    context = json.dumps(request.context, ensure_ascii=False) if request.context else '{}'
    return f'Việc cần làm: {request.task}\nThông tin đã biết: {context}'


class Worker:
    def __init__(self, spec: AgentSpec, model: ModelSpec, toolbox, tracer: Tracer, *,
                 max_rounds: int = 6):
        self.spec, self.model, self.toolbox, self.tracer = spec, model, toolbox, tracer
        self.max_rounds = max_rounds

    async def run(self, request: AgentRequest) -> AgentResponse:
        with self.tracer.span(self.spec.name, kind='agent', task=request.task, context=request.context) as span:
            response = await self._loop(request)
            span.set(status=response.status, tools=[c.name for c in response.tool_calls])
            return response

    async def _loop(self, request: AgentRequest) -> AgentResponse:
        chat = make_chat(self.model, system_prompt(self.spec), [*self.toolbox.specs, SUBMIT],
                         tracer=self.tracer, name=f'{self.spec.name}-llm')
        chat.add_user(render_request(request))
        records: list[ToolCallRecord] = []
        for _ in range(self.max_rounds):
            reply = await chat.step()
            if reply.stop_reason == 'refusal':
                return AgentResponse(status='failed', summary='Model từ chối xử lý yêu cầu', tool_calls=records)
            if not reply.tool_calls:
                return AgentResponse(status='completed', summary=reply.text.strip() or '(rỗng)', tool_calls=records)

            outputs: list[ToolOutput] = []
            final: AgentResponse | None = None
            for call in reply.tool_calls:
                if call.name == SUBMIT.name:
                    try:
                        final = AgentResponse.model_validate({**call.arguments, 'tool_calls': records})
                        outputs.append(ToolOutput(call.id, 'ok'))
                    except ValidationError as error:
                        outputs.append(ToolOutput(call.id, f'submit_result không hợp lệ: {error}', is_error=True))
                    continue
                result, record = await self.toolbox.call(call.name, call.arguments)
                records.append(record)
                outputs.append(ToolOutput(call.id, result.model_dump_json(), is_error=not result.ok))
            if final is not None:
                final.tool_calls = records
                return final
            chat.add_tool_results(outputs)
        return AgentResponse(status='failed', summary=f'Quá {self.max_rounds} vòng tool mà chưa xong',
                             tool_calls=records)


class NoTools:
    """Toolbox rỗng cho agent chưa có tool (vd Order Agent khi chưa có data)."""
    specs: list[ToolSpec] = []

    async def call(self, name: str, arguments: dict[str, Any]):
        from .schemas import ToolError, ToolResult
        result = ToolResult(ok=False, error=ToolError(code='INVALID_ARGUMENT', message=f'Không có tool {name}'))
        return result, ToolCallRecord(name=name, arguments=arguments, ok=False, error_code='INVALID_ARGUMENT')
