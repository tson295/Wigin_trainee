"""Orchestrator: giao từng việc cho sub-agent (A2A), kiểm tra kết quả, rồi quyết định bước tiếp.

Mỗi bước, model orchestrator nhận toàn bộ state dưới dạng text (hội thoại, slots, các bước đã làm
trong lượt) và trả một JSON `OrchestratorDecision`. Mỗi lần gọi là độc lập (không giữ chat history),
nên một cặp (prompt, decision) chính là một mẫu SFT.

    call_agent → gửi AgentRequest cho agent, lưu kết quả, quay lại bước quyết định
    ask_user   → trả `message` cho khách, chờ lượt sau
    finish     → responder (API LLM) viết câu trả lời cuối từ kết quả các bước

Orchestrator là phần được thay bằng small LLM (Qwen2.5-3B zero-shot / SFT / DPO) khi đánh giá;
sub-agent và responder giữ cố định.
"""
from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from .agents import AGENTS
from .config import ModelSpec
from .llm import make_chat
from .schemas import (DECISION_SCHEMA, AgentRequest, AgentResponse, ConversationState, OrchestratorDecision,
                      StepRecord, decision_json)
from .telemetry import Tracer

MAX_AGENT_CALLS = 4  # mỗi lượt khách

ORCH_SYSTEM = f"""Bạn là Orchestrator của hệ thống chăm sóc khách hàng TechViet (cửa hàng điện tử).
Bạn không trả lời khách trực tiếp. Bạn điều phối 3 agent, MỖI LẦN MỘT VIỆC: giao việc, đọc kết quả, rồi mới quyết định bước tiếp.

Agents:
- product: {AGENTS['product'].description}
- order: {AGENTS['order'].description}
- policy: {AGENTS['policy'].description}

Mỗi bước trả về đúng một JSON gồm:
- check: kiểm tra kết quả bước NGAY TRƯỚC trong lượt này. last_ok=null nếu chưa có bước nào;
  true nếu agent đã trả đủ thông tin cần; false nếu lỗi hoặc thiếu. reason: một câu ngắn.
- action:
  - "call_agent": giao một việc cho một agent (điền agent và task). task viết rõ, tự đủ nghĩa, kèm mã đơn/tên sản phẩm nếu có.
  - "ask_user": hỏi lại khách khi thiếu thông tin bắt buộc (message: câu hỏi ngắn, lịch sự, tiếng Việt).
  - "finish": đã đủ thông tin để trả lời khách (bộ phận khác sẽ viết câu trả lời từ kết quả các bước).
- state_update: thông tin MỚI biết trong lượt này (order_id, product, issue); không có thì để null.

Quy tắc:
1. Việc gắn với một đơn cụ thể (trạng thái đơn, đổi trả/bảo hành của đơn, hủy đơn) cần mã đơn. Chưa có mã đơn trong
   hội thoại hoặc slots thì ask_user xin mã đơn. Đã có thì dùng luôn, không hỏi lại.
2. Câu hỏi chính sách chung (không gắn đơn cụ thể) → policy, không cần mã đơn.
3. Khách hỏi nhiều ý → gọi lần lượt từng agent, mỗi bước một agent; xong hết các ý mới finish.
4. Không gọi lại agent cho việc đã có kết quả. Không tìm thấy / không đủ điều kiện cũng là kết quả hợp lệ.
5. Agent trả input_required → ask_user đúng thông tin còn thiếu.
6. Chào hỏi, cảm ơn, câu ngoài phạm vi cửa hàng → finish ngay, không gọi agent.
7. Tối đa {MAX_AGENT_CALLS} lần gọi agent trong một lượt.
"""

RESPONDER_SYSTEM = """Bạn là nhân viên chăm sóc khách hàng của TechViet (cửa hàng điện tử). Viết câu trả lời cho tin nhắn
mới nhất của khách, bằng tiếng Việt, thân thiện, ngắn gọn.
- Chỉ dùng dữ kiện trong phần "Kết quả tra cứu". Không bịa giá, ngày, mã phiếu, điều khoản.
- Không có kết quả tra cứu: chào hỏi/cảm ơn thì đáp lịch sự; câu ngoài phạm vi thì từ chối nhẹ nhàng và nói bạn hỗ trợ được
  sản phẩm, đơn hàng, chính sách.
- Kết quả lỗi, không tìm thấy hoặc không đủ điều kiện: nói rõ lý do và gợi ý bước tiếp theo.
- Không nhắc tới agent, tool hay hệ thống nội bộ."""

_HISTORY_MESSAGES = 8
_DATA_CHARS = 700


def _history(state: ConversationState) -> list[str]:
    return [f"{'Khách' if m['role'] == 'user' else 'Trợ lý'}: {m['text']}" for m in state.history[-_HISTORY_MESSAGES:]]


def _step_lines(steps: list[StepRecord]) -> list[str]:
    lines = []
    for i, step in enumerate(steps, 1):
        d, r = step.decision, step.response
        lines.append(f'{i}. {d.agent} ← "{d.task}"')
        if r is None:
            continue
        lines.append(f'   status={r.status}; {r.summary}')
        if r.data:
            data = json.dumps(r.data, ensure_ascii=False)
            lines.append(f"   data: {data[:_DATA_CHARS]}{'…' if len(data) > _DATA_CHARS else ''}")
        if r.missing:
            lines.append(f"   thiếu: {', '.join(r.missing)}")
        errors = [f'{c.name}:{c.error_code}' for c in r.tool_calls if not c.ok]
        if errors:
            lines.append(f"   lỗi tool: {', '.join(errors)}")
    return lines


def render_state(state: ConversationState, turn_steps: list[StepRecord]) -> str:
    """Input của orchestrator ở mỗi bước (cũng là prompt của mẫu SFT)."""
    return '\n'.join([
        '## Hội thoại', *_history(state), '',
        '## Slots đã biết', state.slots.model_dump_json(), '',
        '## Các bước đã làm trong lượt này', *(_step_lines(turn_steps) or ['(chưa có)']), '',
        'Trả về JSON quyết định bước tiếp theo.',
    ])


def render_for_responder(state: ConversationState, turn_steps: list[StepRecord]) -> str:
    return '\n'.join([
        '## Hội thoại', *_history(state), '',
        '## Kết quả tra cứu', *(_step_lines(turn_steps) or ['(không có)']),
    ])


def parse_decision(text: str) -> OrchestratorDecision:
    start, end = text.find('{'), text.rfind('}')
    if start < 0 or end < start:
        raise ValueError('Không có JSON trong output')
    raw = json.loads(text[start:end + 1])
    if isinstance(raw, dict) and raw.get('action') != 'call_agent':
        # agent/task thừa khi ask_user/finish không đổi ý nghĩa quyết định → bỏ qua thay vì coi là hỏng.
        raw['agent'] = raw['task'] = None
    return OrchestratorDecision.model_validate(raw)


class Orchestrator:
    """Một instance dùng cho nhiều hội thoại; `calls` ghi lại mọi lần gọi model (dùng làm data SFT)."""

    def __init__(self, spec: ModelSpec, agents: Any, responder_spec: ModelSpec, tracer: Tracer):
        self.spec, self.agents, self.responder_spec, self.tracer = spec, agents, responder_spec, tracer
        self.calls: list[dict[str, Any]] = []

    async def decide(self, state: ConversationState, turn_steps: list[StepRecord]) -> OrchestratorDecision | None:
        prompt = render_state(state, turn_steps)
        # Small LLM chỉ cần ~200 token cho JSON; Claude cần chỗ cho adaptive thinking.
        max_tokens = 1024 if self.spec.provider == 'openai_compat' else 8000
        chat = make_chat(self.spec, ORCH_SYSTEM, tracer=self.tracer, max_tokens=max_tokens,
                         name='orchestrator-llm')
        chat.add_user(prompt)
        record = {'conversation_id': state.conversation_id, 'prompt': prompt, 'output': None,
                  'decision': None, 'error': None}
        self.calls.append(record)
        try:
            reply = await chat.step(output_schema=DECISION_SCHEMA)
            record['output'] = reply.text
            decision = parse_decision(reply.text)
        except (ValidationError, ValueError) as error:
            record['error'] = str(error)[:300]
            return None
        record['decision'] = decision_json(decision)
        return decision

    async def respond(self, state: ConversationState, turn_steps: list[StepRecord]) -> str:
        chat = make_chat(self.responder_spec, RESPONDER_SYSTEM, tracer=self.tracer, max_tokens=8000,
                         name='responder-llm')
        chat.add_user(render_for_responder(state, turn_steps))
        reply = await chat.step()
        return reply.text.strip() or 'Xin lỗi, mình chưa trả lời được câu này.'

    async def _call_agent(self, state: ConversationState, decision: OrchestratorDecision, step: int) -> AgentResponse:
        context = state.slots.model_dump(exclude_none=True)
        request = AgentRequest(task=decision.task, context=context, conversation_id=state.conversation_id, step=step)
        try:
            return await self.agents.send(decision.agent, request)
        except Exception as error:  # agent sập/timeout: orchestrator vẫn đi tiếp với kết quả failed
            return AgentResponse(status='failed', summary=f'Không gọi được agent: {type(error).__name__}: {error}'[:300])

    async def handle_turn(self, state: ConversationState, user_text: str) -> str:
        state.history.append({'role': 'user', 'text': user_text})
        turn_steps: list[StepRecord] = []
        reply: str | None = None
        with self.tracer.span('turn', kind='orchestrator', user=user_text) as span:
            for step in range(MAX_AGENT_CALLS + 1):
                decision = await self.decide(state, turn_steps)
                if decision is None:
                    span.set(invalid_decision=True)
                    break  # output hỏng → để responder trả lời với những gì đã có
                for key, value in decision.state_update.model_dump(exclude_none=True).items():
                    setattr(state.slots, key, value)
                if decision.action == 'call_agent':
                    if len(turn_steps) >= MAX_AGENT_CALLS:
                        break
                    record = StepRecord(decision=decision,
                                        response=await self._call_agent(state, decision, step))
                    turn_steps.append(record)
                    state.steps.append(record)
                    continue
                state.steps.append(StepRecord(decision=decision))
                if decision.action == 'ask_user':
                    reply = decision.message
                break
            if reply is None:
                reply = await self.respond(state, turn_steps)
            span.set(agents=[s.decision.agent for s in turn_steps], reply=reply)
        state.history.append({'role': 'assistant', 'text': reply})
        return reply
