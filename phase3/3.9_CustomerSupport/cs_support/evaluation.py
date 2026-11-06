"""Chấm một hội thoại theo đề: LLM Judge Pass/Fail, routing accuracy, Tool-call F1 (cost, latency lấy từ trace).

Test case (data/test_cases.json, data/train_scenarios.json):
    {"id": "t01", "turns": ["tin nhắn khách lượt 1", "lượt 2"...],
     "gold_agents": ["order"], "gold_tools": [{"name": "get_order", "args": {"order_id": "DH1002"}}],
     "reference": "Điều câu trả lời đúng phải nêu / phải làm"}

Tool-call F1: so khớp một-một giữa tool thực gọi và gold; khớp khi cùng tên và các args trong gold bằng nhau
(không phân biệt hoa thường/dấu). Args không có trong gold (vd query tự do của search) không chấm.
"""
from __future__ import annotations

from collections import Counter
import json
from typing import Any

from .config import ModelSpec
from .llm import make_chat
from .rag import normalize
from .schemas import ConversationState, ToolCallRecord


def _same(gold: Any, pred: Any) -> bool:
    return normalize(str(gold)).strip() == normalize(str(pred)).strip()


def match_tool(gold: dict, call: ToolCallRecord) -> bool:
    return gold['name'] == call.name and all(_same(v, call.arguments.get(k)) for k, v in gold.get('args', {}).items())


def count_matches(gold: list, pred: list, match) -> int:
    """Số cặp khớp một-một (tham lam theo thứ tự gold)."""
    used, tp = set(), 0
    for g in gold:
        for i, p in enumerate(pred):
            if i not in used and match(g, p):
                used.add(i)
                tp += 1
                break
    return tp


def f1(tp: int, n_pred: int, n_gold: int) -> float:
    if n_pred == 0 and n_gold == 0:
        return 1.0
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def conversation_facts(state: ConversationState) -> dict[str, Any]:
    tools = [c for s in state.steps if s.response for c in s.response.tool_calls]
    return {
        'agents': [s.decision.agent for s in state.steps if s.decision.action == 'call_agent'],
        'tool_calls': [c.model_dump() for c in tools],
        'asks': sum(1 for s in state.steps if s.decision.action == 'ask_user'),
    }


def score_case(case: dict, state: ConversationState) -> dict[str, Any]:
    facts = conversation_facts(state)
    tools = [ToolCallRecord.model_validate(c) for c in facts['tool_calls']]
    return {
        **facts,
        'tool_tp': count_matches(case['gold_tools'], tools, match_tool),
        'tool_pred': len(tools), 'tool_gold': len(case['gold_tools']),
        # Routing đúng khi tập agent được gọi trùng đúng tập agent cần gọi (gọi lại cùng agent vẫn tính một).
        'routing_ok': set(facts['agents']) == set(case['gold_agents']),
    }


# ---------------------------------------------------------------- LLM Judge

JUDGE_SYSTEM = """Bạn là giám khảo chấm hệ thống chăm sóc khách hàng của cửa hàng điện tử TechViet.
Bạn nhận: đoạn hội thoại giữa khách và trợ lý, và "Tham chiếu" mô tả điều một câu trả lời đúng phải nêu hoặc phải làm.
PASS khi đồng thời:
1. Các câu trả lời của trợ lý đúng với Tham chiếu (dữ kiện chính: trạng thái, ngày, giá, điều kiện, con số...).
2. Không có thông tin sai hoặc bịa mâu thuẫn với Tham chiếu.
3. Hành vi đúng: hỏi lại khi thiếu thông tin nếu Tham chiếu yêu cầu, không hỏi lại thông tin khách đã cho.
Khác biệt về cách diễn đạt, độ dài hay thông tin bổ sung hợp lý không làm FAIL.
Viết reason ngắn gọn trước, rồi kết luận pass."""

JUDGE_SCHEMA = {
    'type': 'object', 'additionalProperties': False, 'required': ['reason', 'pass'],
    'properties': {'reason': {'type': 'string'}, 'pass': {'type': 'boolean'}},
}


def transcript(state: ConversationState) -> str:
    return '\n'.join(f"{'Khách' if m['role'] == 'user' else 'Trợ lý'}: {m['text']}" for m in state.history)


async def judge(case: dict, state: ConversationState, spec: ModelSpec, tracer=None) -> dict[str, Any]:
    chat = make_chat(spec, JUDGE_SYSTEM, tracer=tracer, max_tokens=8000, name='judge-llm')
    chat.add_user(f"## Hội thoại\n{transcript(state)}\n\n## Tham chiếu\n{case['reference']}")
    reply = await chat.step(output_schema=JUDGE_SCHEMA)
    try:
        verdict = json.loads(reply.text[reply.text.find('{'):reply.text.rfind('}') + 1])
        return {'pass': bool(verdict['pass']), 'reason': str(verdict['reason']), 'cost_usd': reply.cost_usd}
    except (ValueError, KeyError):
        return {'pass': False, 'reason': f'Judge trả output hỏng: {reply.text[:200]}', 'cost_usd': reply.cost_usd}


# ---------------------------------------------------------------- tổng hợp


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    total = lambda key: sum(r[key] or 0 for r in rows)  # noqa: E731
    judged = [r for r in rows if r.get('judge')]
    return {
        'n': n,
        'judge_pass_rate': round(sum(r['judge']['pass'] for r in judged) / len(judged), 4) if judged else None,
        'routing_accuracy': round(sum(r['routing_ok'] for r in rows) / n, 4),
        'tool_f1': round(f1(total('tool_tp'), total('tool_pred'), total('tool_gold')), 4),
        'latency_s_mean': round(total('latency_ms') / n / 1000, 2),
        'cost_usd_per_conv': round(total('api_cost_usd') / n, 5),
    }
