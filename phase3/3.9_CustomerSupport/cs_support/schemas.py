"""Hợp đồng dữ liệu dùng chung giữa MCP tools, sub-agents (A2A), orchestrator và evaluation.

Không phụ thuộc domain: tên tool và nội dung `data` do domain quyết định sau, còn
khung (envelope, mã lỗi, request/response giữa agent, quyết định của orchestrator) cố định ở đây.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# ---------------------------------------------------------------- MCP tool result

ErrorCode = Literal[
    'INVALID_ARGUMENT',  # input sai format/thiếu
    'NOT_FOUND',         # không có bản ghi (đơn, sản phẩm...)
    'NOT_ELIGIBLE',      # có bản ghi nhưng không đủ điều kiện (hết hạn bảo hành...)
    'UNAVAILABLE',       # backend/dependency tạm lỗi, có thể thử lại
    'INTERNAL',          # lỗi không lường trước
]


class ToolError(BaseModel):
    code: ErrorCode
    message: str

#schema của tools/call, tools/list tự động được tạo qua registry. 

class ToolResult(BaseModel):
    """Mọi MCP tool đều trả envelope này (serialize thành JSON trong CallToolResult)."""
    ok: bool
    data: Any = None
    error: ToolError | None = None

    @model_validator(mode='after')
    def _check(self):
        # nếu ok=true thì không có error; nếu ok=false thì phải có error
        if self.ok == (self.error is not None):
            raise ValueError('ok=True thì không có error; ok=False thì phải có error')
        return self


# lỗi do user (không phải bug) → trả ToolFailure → MCP trả ToolResult với ok=false + error.code
class ToolFailure(Exception):
    """Tool raise lỗi này để trả lỗi nghiệp vụ có mã (khác với bug → INTERNAL)."""

    def __init__(self, code: ErrorCode, message: str):
        super().__init__(message)
        self.code, self.message = code, message


class ToolCallRecord(BaseModel):
    """Một lần gọi tool, dùng cho trace và Tool-call F1."""
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool
    error_code: ErrorCode | None = None
    latency_ms: float | None = None


# ---------------------------------------------------------------- A2A: orchestrator ↔ sub-agent

AgentName = Literal['product', 'order', 'policy']
AGENT_NAMES: tuple[str, ...] = ('product', 'order', 'policy')


class AgentRequest(BaseModel):
    """Payload orchestrator gửi cho sub-agent (một A2A message, part JSON)."""
    model_config = ConfigDict(extra='forbid')
    task: str = Field(min_length=1, description='Việc cần làm, viết bằng ngôn ngữ tự nhiên')
    context: dict[str, Any] = Field(default_factory=dict, description='Slot đã biết: order_id, product_id...')
    # context này là biến đã biết, không phải context window
    # mục đích là phân biệt giữa task (làm gì) và context (dùng gì để làm)
    conversation_id: str | None = None
    step: int = 0


AgentStatus = Literal['completed', 'failed', 'input_required']


class AgentResponse(BaseModel):
    """Sub-agent trả về cho orchestrator (artifact JSON của A2A task)."""
    status: AgentStatus
    summary: str = Field(description='Tóm tắt kết quả để orchestrator đọc và kiểm tra')
    data: dict[str, Any] = Field(default_factory=dict, description='Dữ kiện có cấu trúc lấy từ tool')
    missing: list[str] = Field(default_factory=list, description='Thông tin còn thiếu khi input_required')
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)


# ---------------------------------------------------------------- Orchestrator

Action = Literal['call_agent', 'ask_user', 'finish']

# Mỗi khi có AgentResponse, orchestrator tạo stepcheck để kiểm tra.
class StepCheck(BaseModel):
    """Orchestrator tự kiểm tra kết quả bước trước trước khi quyết định bước tiếp."""
    model_config = ConfigDict(extra='forbid')
    last_ok: bool | None = Field(None, description='None ở bước đầu tiên (chưa có kết quả)')
    reason: str | None = None


class Slots(BaseModel):
    """Thông tin orchestrator nhớ qua các lượt. Khóa cố định để SFT có nhãn rõ và chấm được."""
    model_config = ConfigDict(extra='forbid')
    order_id: str | None = Field(None, description='Mã đơn khách đã cung cấp, vd DH1001')
    product: str | None = Field(None, description='Sản phẩm đang được nói tới')
    issue: str | None = Field(None, description='Vấn đề/yêu cầu của khách, vd "tai nghe bị rè"')


class OrchestratorDecision(BaseModel):
    """Output của orchestrator ở mỗi bước. Small LLM được SFT/DPO để sinh đúng JSON này."""
    model_config = ConfigDict(extra='forbid')
    check: StepCheck = Field(default_factory=StepCheck)
    action: Action
    agent: AgentName | None = None
    task: str | None = None
    message: str | None = Field(None, description='Câu hỏi cho khách khi ask_user')
    state_update: Slots = Field(default_factory=Slots)

    @model_validator(mode='after')
    def _check(self):
        if self.action == 'call_agent' and not (self.agent and self.task):
            raise ValueError('call_agent cần agent và task')
        if self.action != 'call_agent' and (self.agent or self.task):
            raise ValueError('agent/task chỉ dùng với call_agent')
        if self.action == 'ask_user' and not self.message:
            raise ValueError('ask_user cần message')
        return self


def _nullable(schema: dict) -> dict:
    return {'anyOf': [schema, {'type': 'null'}]}


# JSON schema viết tay cho structured output (Claude output_config.format, vLLM response_format):
# mọi object additionalProperties=false, mọi field required (giá trị có thể null), thứ tự field cố định.
DECISION_SCHEMA: dict[str, Any] = {
    'type': 'object', 'additionalProperties': False,
    'required': ['check', 'action', 'agent', 'task', 'message', 'state_update'],
    'properties': {
        'check': {'type': 'object', 'additionalProperties': False, 'required': ['last_ok', 'reason'],
                  'properties': {'last_ok': _nullable({'type': 'boolean'}), 'reason': _nullable({'type': 'string'})}},
        'action': {'type': 'string', 'enum': ['call_agent', 'ask_user', 'finish']},
        'agent': _nullable({'type': 'string', 'enum': list(AGENT_NAMES)}),
        'task': _nullable({'type': 'string'}),
        'message': _nullable({'type': 'string'}),
        'state_update': {'type': 'object', 'additionalProperties': False,
                         'required': ['order_id', 'product', 'issue'],
                         'properties': {k: _nullable({'type': 'string'}) for k in ('order_id', 'product', 'issue')}},
    },
}


def decision_json(decision: OrchestratorDecision) -> str:
    """Dạng chuẩn của một quyết định (đủ field, đúng thứ tự) = target khi SFT."""
    return decision.model_dump_json()


#  trạng thái của orchestrator qua các lượt hội thoại, lưu trong ConversationState.
class StepRecord(BaseModel):
    decision: OrchestratorDecision
    response: AgentResponse | None = None


class ConversationState(BaseModel):
    """State orchestrator mang qua các lượt hội thoại (state-aware orchestration)."""
    conversation_id: str
    history: list[dict[str, str]] = Field(default_factory=list, description='[{role: user|assistant, text}]')
    slots: Slots = Field(default_factory=Slots)
    steps: list[StepRecord] = Field(default_factory=list, description='Mọi bước của cả hội thoại')


# ---------------------------------------------------------------- Trace propagation

# Key trong A2A message.metadata và MCP request _meta để nối trace giữa các process.
TRACE_META_KEY = 'cs_trace'
