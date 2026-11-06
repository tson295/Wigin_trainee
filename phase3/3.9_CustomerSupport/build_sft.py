"""Kiểm tra hội thoại sinh bởi sub-agent và chuyển thành data SFT / DPO cho orchestrator.

Input: data/gen/conv_*.jsonl, mỗi dòng một hội thoại (định dạng trong data/gen/FORMAT.md).
Mỗi bước quyết định → một mẫu SFT: prompt = render_state(...) giống hệt lúc chạy thật, target = JSON quyết định.

    python build_sft.py --check data/gen/conv_A.jsonl     # chỉ kiểm tra, in lỗi từng hội thoại
    python build_sft.py                                    # gộp tất cả → data/sft/{train,dpo_pool}.jsonl

Kiểm tra: JSON đúng schema; mỗi lượt kết thúc bằng ask_user/finish; call_agent có response; tool thuộc đúng agent;
tool nghiệp vụ được chạy lại bằng shop.py và ok/mã lỗi phải khớp với điều hội thoại khai báo.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

from pydantic import ValidationError

from cs_support.agents import AGENTS
from cs_support.config import ASSIGNMENT_DIR
from cs_support.orchestrator import ORCH_SYSTEM, render_state
from cs_support.schemas import AgentResponse, ConversationState, OrchestratorDecision, StepRecord, decision_json
from tool_cli import call as call_tool

GEN_DIR = ASSIGNMENT_DIR / 'data' / 'gen'
OUT_DIR = ASSIGNMENT_DIR / 'data' / 'sft'
REPLAY = {'get_order', 'check_return', 'create_return', 'cancel_order', 'search_products'}


def to_samples(conv: dict) -> list[dict]:
    """Phát lại hội thoại như orchestrator thật; trả list mẫu {prompt, completion}. Sai → ValueError."""
    state = ConversationState(conversation_id=conv['id'])
    samples = []
    for t, turn in enumerate(conv['turns']):
        state.history.append({'role': 'user', 'text': turn['user']})
        turn_steps: list[StepRecord] = []
        steps = turn['steps']
        if not steps:
            raise ValueError(f'lượt {t}: không có bước nào')
        for s, step in enumerate(steps):
            where = f'lượt {t} bước {s}'
            try:
                decision = OrchestratorDecision.model_validate(step['decision'])
            except ValidationError as error:
                raise ValueError(f'{where}: decision sai: {error.errors()[0]["msg"]}') from None
            last = s == len(steps) - 1
            if (decision.action == 'call_agent') == last:
                raise ValueError(f'{where}: chỉ bước cuối của lượt được là ask_user/finish')
            if s == 0 and decision.check.last_ok is not None:
                raise ValueError(f'{where}: bước đầu của lượt phải có check.last_ok = null')
            if s > 0 and decision.check.last_ok is None:
                raise ValueError(f'{where}: sau một bước call_agent, check.last_ok phải là true/false')
            samples.append({'id': f"{conv['id']}:{t}:{s}", 'prompt': render_state(state, turn_steps),
                            'completion': decision_json(decision), 'action': decision.action,
                            'agent': decision.agent})
            for key, value in decision.state_update.model_dump(exclude_none=True).items():
                setattr(state.slots, key, value)
            if decision.action == 'call_agent':
                if 'response' not in step:
                    raise ValueError(f'{where}: call_agent thiếu response')
                response = AgentResponse.model_validate(step['response'])
                check_tools(decision.agent, response, where)
                record = StepRecord(decision=decision, response=response)
                turn_steps.append(record)
                state.steps.append(record)
            elif decision.action == 'ask_user' and turn.get('assistant') != decision.message:
                raise ValueError(f'{where}: assistant của lượt phải bằng message của ask_user')
        if not turn.get('assistant'):
            raise ValueError(f'lượt {t}: thiếu assistant')
        state.history.append({'role': 'assistant', 'text': turn['assistant']})
    return samples


def check_tools(agent: str, response: AgentResponse, where: str) -> None:
    for call in response.tool_calls:
        if call.name not in AGENTS[agent].tools:
            raise ValueError(f'{where}: agent {agent} không có tool {call.name}')
        if call.name in REPLAY:
            real = call_tool(call.name, call.arguments)
            real_code = real.error.code if real.error else None
            if real.ok != call.ok or real_code != call.error_code:
                raise ValueError(f'{where}: {call.name}({call.arguments}) thật trả ok={real.ok} {real_code}, '
                                 f'hội thoại ghi ok={call.ok} {call.error_code}')


def load(paths: list[Path]) -> tuple[list[dict], list[str]]:
    convs, errors = [], []
    for path in paths:
        for i, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            if not line.strip():
                continue
            conv = None
            try:
                conv = json.loads(line)
                conv['samples'] = to_samples(conv)
                convs.append(conv)
            except (json.JSONDecodeError, ValueError, KeyError, TypeError) as error:
                cid = conv.get('id', '?') if isinstance(conv, dict) else '?'
                errors.append(f'{path.name}:{i} [{cid}] {type(error).__name__}: {error}')
    return convs, errors


def chat_messages(sample: dict) -> list[dict]:
    return [{'role': 'system', 'content': ORCH_SYSTEM}, {'role': 'user', 'content': sample['prompt']}]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', nargs='*', help='Chỉ kiểm tra các file này')
    parser.add_argument('--dpo-frac', type=float, default=0.2, help='Tỉ lệ hội thoại để dành cho DPO')
    args = parser.parse_args()

    paths = [Path(p) for p in args.check] if args.check else sorted(GEN_DIR.glob('conv_*.jsonl'))
    convs, errors = load(paths)
    for e in errors:
        print('LỖI', e)
    n_samples = sum(len(c['samples']) for c in convs)
    print(f'{len(convs)} hội thoại hợp lệ, {len(errors)} lỗi, {n_samples} bước quyết định')
    if args.check is not None:
        return

    # Trùng lặp câu khách đầu tiên → bỏ bớt.
    seen, unique = set(), []
    for c in convs:
        key = hashlib.md5(c['turns'][0]['user'].strip().lower().encode()).hexdigest()
        if key not in seen:
            seen.add(key)
            unique.append(c)
    # Chia theo hội thoại (không theo bước) để DPO pool là prompt model SFT chưa thấy.
    random.Random(0).shuffle(unique)
    n_dpo = int(len(unique) * args.dpo_frac)
    splits = {'dpo_pool': unique[:n_dpo], 'train': unique[n_dpo:]}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, group in splits.items():
        rows = [{'id': s['id'], 'messages': chat_messages(s), 'completion': s['completion'],
                 'action': s['action'], 'agent': s['agent']} for c in group for s in c['samples']]
        with (OUT_DIR / f'{name}.jsonl').open('w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        actions = {}
        for r in rows:
            key = r['action'] if r['action'] != 'call_agent' else f"call_{r['agent']}"
            actions[key] = actions.get(key, 0) + 1
        print(f'{name}: {len(group)} hội thoại, {len(rows)} mẫu, {actions}')


if __name__ == '__main__':
    main()
