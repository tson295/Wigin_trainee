"""Tạo cặp DPO cho orchestrator: chosen = quyết định đúng (data sinh), rejected = quyết định sai.

Hai nguồn rejected:
1. Lỗi thật của model SFT: chạy cs-sft (vLLM) trên prompt của dpo_pool (hội thoại không dùng khi SFT);
   output hỏng JSON hoặc khác action/agent so với đáp án → một cặp.
2. Lỗi giả lập theo luật, đúng các lỗi orchestrator hay mắc:
   - gọi nhầm agent;                       - hỏi lại mã đơn khách đã đưa;
   - đoán mò khi thiếu mã đơn;             - gọi lại việc đã có kết quả thay vì finish;
   - gọi agent cho câu chào hỏi;           - finish khi còn ý chưa xử lý (lỗi chính của SFT ở câu nhiều ý);
   - finish không gọi agent cho câu cần tra cứu.

    python mine_dpo.py --api-url http://127.0.0.1:8000/v1/chat/completions
"""
import argparse
import asyncio
import json
from pathlib import Path
import random
import re

from cs_support.config import ASSIGNMENT_DIR, ModelSpec
from cs_support.llm import make_chat
from cs_support.orchestrator import ORCH_SYSTEM, parse_decision
from cs_support.schemas import DECISION_SCHEMA, OrchestratorDecision, decision_json

SFT_DIR = ASSIGNMENT_DIR / 'data' / 'sft'
STEP_RE = re.compile(r'^\d+\. (\w+) ← "(.*)"$', re.M)
OTHER_AGENT = {'order': 'policy', 'policy': 'product', 'product': 'policy'}


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def slots_in(prompt: str) -> dict:
    return json.loads(prompt.split('## Slots đã biết\n', 1)[1].split('\n', 1)[0])


def last_user(prompt: str) -> str:
    return [line for line in prompt.split('## Slots')[0].splitlines() if line.startswith('Khách: ')][-1][7:]


def perturb(row: dict) -> list[tuple[str, str]]:
    """Sinh các quyết định sai cho mẫu này. Trả list (kiểu lỗi, JSON rejected)."""
    gold = OrchestratorDecision.model_validate_json(row['completion'])
    prompt = row['messages'][1]['content']
    steps = STEP_RE.findall(prompt)
    known_order = slots_in(prompt).get('order_id') or re.search(r'DH\d{4}', gold.task or '')
    keep = {'check': gold.check, 'state_update': gold.state_update}
    finish = decision_json(OrchestratorDecision(action='finish', **keep))
    if gold.action == 'call_agent':
        out = []
        if steps:  # còn ý chưa xử lý mà đã finish
            out.append(('premature_finish', finish))
        elif gold.agent in ('product', 'policy'):  # câu cần tra cứu mà không gọi agent
            out.append(('finish_without_agent', finish))
        if gold.agent == 'order' and known_order and not steps:
            bad = OrchestratorDecision(action='ask_user', message='Bạn cho mình xin mã đơn hàng để kiểm tra nhé?', **keep)
            out.append(('ask_known_info', decision_json(bad)))
        else:
            bad = OrchestratorDecision(action='call_agent', agent=OTHER_AGENT[gold.agent], task=gold.task, **keep)
            out.append(('wrong_agent', decision_json(bad)))
        return out
    if gold.action == 'ask_user':
        bad = OrchestratorDecision(action='call_agent', agent='order', task='Tra cứu đơn hàng gần nhất của khách', **keep)
        return [('guess_missing_info', decision_json(bad))]
    if steps:  # finish sau khi đã có kết quả → rejected: gọi lại đúng việc vừa làm
        agent, task = steps[-1]
        bad = OrchestratorDecision(action='call_agent', agent=agent, task=task, **keep)
        return [('repeat_call', decision_json(bad))]
    bad = OrchestratorDecision(action='call_agent', agent='policy', task=last_user(prompt), **keep)
    return [('call_for_chitchat', decision_json(bad))]


async def sft_errors(rows: list[dict], spec: ModelSpec, concurrency: int = 8) -> list[dict]:
    sem = asyncio.Semaphore(concurrency)

    async def one(row: dict) -> dict | None:
        async with sem:
            chat = make_chat(spec, ORCH_SYSTEM, max_tokens=1024)
            chat.add_user(row['messages'][1]['content'])
            reply = await chat.step(output_schema=DECISION_SCHEMA)
        gold = OrchestratorDecision.model_validate_json(row['completion'])
        try:
            pred = parse_decision(reply.text)
        except ValueError:
            return {'kind': 'sft_invalid', 'rejected': reply.text}
        if (pred.action, pred.agent) != (gold.action, gold.agent):
            return {'kind': f'sft_{gold.action}->{pred.action}', 'rejected': decision_json(pred)}
        return None

    results = await asyncio.gather(*(one(r) for r in rows))
    return [{**row, **res} for row, res in zip(rows, results) if res]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--api-url', default='http://127.0.0.1:8000/v1/chat/completions')
    parser.add_argument('--model', default='cs-sft')
    parser.add_argument('--n-train-perturb', type=int, default=200, help='Số mẫu train lấy thêm để giả lập lỗi')
    parser.add_argument('--reuse-errors', action='store_true', help='Lấy lại lỗi SFT đã đào trong dpo.jsonl cũ')
    args = parser.parse_args()

    pool, train = read(SFT_DIR / 'dpo_pool.jsonl'), read(SFT_DIR / 'train.jsonl')
    if args.reuse_errors:
        pairs = [p for p in read(SFT_DIR / 'dpo.jsonl') if p['source'].startswith('sft_')]
    else:
        errors = asyncio.run(sft_errors(pool, ModelSpec(args.model, 'openai_compat', None, args.api_url)))
        pairs = [{'id': e['id'], 'messages': e['messages'], 'chosen': e['completion'], 'rejected': e['rejected'],
                  'source': e['kind']} for e in errors]
    print(f'Lỗi thật của {args.model} trên {len(pool)} prompt chưa thấy: {len(pairs)}')
    rng = random.Random(0)
    for row in pool + rng.sample(train, min(args.n_train_perturb, len(train))):
        for kind, rejected in perturb(row):
            pairs.append({'id': row['id'], 'messages': row['messages'], 'chosen': row['completion'],
                          'rejected': rejected, 'source': kind})
    # Lỗi chính của SFT trên bộ test là finish sớm ở câu nhiều ý → thêm cặp này từ mọi mẫu train phù hợp.
    sampled = {p['id'] for p in pairs}
    for row in train:
        if row['id'] in sampled:
            continue
        for kind, rejected in perturb(row):
            if kind == 'premature_finish':
                pairs.append({'id': row['id'], 'messages': row['messages'], 'chosen': row['completion'],
                              'rejected': rejected, 'source': kind})
    rng.shuffle(pairs)
    with (SFT_DIR / 'dpo.jsonl').open('w', encoding='utf-8') as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')
    counts = {}
    for p in pairs:
        counts[p['source']] = counts.get(p['source'], 0) + 1
    print(f'{len(pairs)} cặp DPO → data/sft/dpo.jsonl', counts)


if __name__ == '__main__':
    main()
