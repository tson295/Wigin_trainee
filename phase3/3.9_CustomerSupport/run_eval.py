"""Chạy hệ thống trên một bộ hội thoại và chấm điểm. Mỗi lần chạy = một cấu hình (một dòng trong bảng so sánh).

    # Baseline: mọi vai trò dùng Claude Sonnet 5.5, effort medium
    python run_eval.py --name api-sonnet-medium

    # Orchestrator = Qwen2.5-3B qua vLLM (base / LoRA SFT / LoRA DPO), sub-agent + responder giữ nguyên
    python run_eval.py --name qwen-sft --orch-model cs-sft --orch-api-url http://127.0.0.1:8000/v1/chat/completions

    # Sinh data SFT: chạy teacher trên kịch bản train, không cần judge
    python run_eval.py --name teacher --cases data/train_scenarios.json --no-judge --concurrency 6

Kết quả ở outputs/runs/<name>/: results.jsonl (từng hội thoại), orchestrator_calls.jsonl (prompt → quyết định,
dùng làm data SFT), summary.json (chỉ số tổng), traces/ (span JSONL), logs/ (log các service).
Tốn tiền thật: mọi vai trò Claude đều gọi API.
"""
import argparse
import asyncio
from collections import defaultdict
import json
import os
from pathlib import Path
import time

from cs_support.a2a_client import AgentDirectory
from cs_support.config import ASSIGNMENT_DIR, OUTPUT_DIR, ModelSpec, model_spec
from cs_support.evaluation import judge, score_case, summarize
from cs_support.orchestrator import Orchestrator
from cs_support.schemas import ConversationState
from cs_support.stack import start_stack
from cs_support.telemetry import Tracer, load_spans

BASELINE = ('claude-sonnet-5-5', 'medium')


def spec_from(role: str, model: str, effort: str | None, api_url: str | None = None) -> ModelSpec:
    spec = model_spec(role, model, None if effort in (None, 'none') else effort)
    if spec.provider == 'openai_compat':
        spec = ModelSpec(spec.model, spec.provider, None, api_url or spec.api_url)  # Qwen không có effort
    return spec


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def trace_metrics(spans: list[dict]) -> dict:
    """Latency và cost API của một hội thoại (cộng mọi lần gọi LLM, trừ judge)."""
    root = next(s for s in spans if s['kind'] == 'conversation')
    llm = [s for s in spans if s['kind'] == 'llm']
    return {'latency_ms': root['latency_ms'], 'llm_calls': len(llm),
            'api_cost_usd': round(sum(s['attrs'].get('cost_usd') or 0 for s in llm), 6)}


async def run_all(args, cases: list[dict], run_dir: Path, urls: dict[str, str]) -> None:
    orch_spec = spec_from('orch', args.orch_model, args.orch_effort, args.orch_api_url)
    responder_spec = spec_from('responder', args.responder_model or args.agent_model,
                               args.responder_effort or args.agent_effort)
    judge_spec = spec_from('judge', args.judge_model, args.judge_effort)
    tracer = Tracer('orchestrator')
    sem = asyncio.Semaphore(args.concurrency)
    results_path, calls_path = run_dir / 'results.jsonl', run_dir / 'orchestrator_calls.jsonl'
    done = 0

    async with AgentDirectory(urls, tracer=tracer) as agents:
        orch = Orchestrator(orch_spec, agents, responder_spec, tracer)

        async def one(case: dict) -> None:
            nonlocal done
            async with sem:
                state = ConversationState(conversation_id=f"{args.name}:{case['id']}")
                with tracer.span('conversation', kind='conversation', case_id=case['id']) as root:
                    for turn in case['turns']:
                        await orch.handle_turn(state, turn)
                calls = [c for c in orch.calls if c['conversation_id'] == state.conversation_id]
                row = {'id': case['id'], 'trace_id': root.trace_id, 'history': state.history,
                       'slots': state.slots.model_dump(), **score_case(case, state)}
                if not args.no_judge:
                    row['judge'] = await judge(case, state, judge_spec)
                with results_path.open('a', encoding='utf-8') as f:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
                with calls_path.open('a', encoding='utf-8') as f:
                    for c in calls:
                        f.write(json.dumps({'case_id': case['id'], **c}, ensure_ascii=False) + '\n')
                done += 1
                verdict = '' if args.no_judge else ('PASS' if row['judge']['pass'] else 'FAIL')
                print(f"[{done}/{len(cases)}] {case['id']} agents={row['agents']} tools={row['tool_tp']}/"
                      f"{row['tool_gold']} {verdict}", flush=True)

        results = await asyncio.gather(*(one(c) for c in cases), return_exceptions=True)
        for case, result in zip(cases, results):
            if isinstance(result, Exception):
                print(f"LỖI {case['id']}: {type(result).__name__}: {result}", flush=True)


def finalize(args, run_dir: Path, started: float) -> dict:
    """Gắn cost/latency từ trace vào từng dòng, rồi tính summary."""
    by_trace = defaultdict(list)
    for span in load_spans(run_dir / 'traces'):
        by_trace[span['trace_id']].append(span)
    rows = read_jsonl(run_dir / 'results.jsonl')
    for row in rows:
        row.update(trace_metrics(by_trace[row['trace_id']]))
    (run_dir / 'results.jsonl').write_text(
        ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    summary = {
        'name': args.name, 'cases': args.cases,
        'config': {'orchestrator': f'{args.orch_model}@{args.orch_effort}',
                   'agents': f'{args.agent_model}@{args.agent_effort}',
                   'responder': f'{args.responder_model or args.agent_model}@{args.responder_effort or args.agent_effort}',
                   'judge': None if args.no_judge else f'{args.judge_model}@{args.judge_effort}'},
        **summarize(rows),
        'judge_cost_usd': round(sum((r.get('judge') or {}).get('cost_usd') or 0 for r in rows), 4),
        'wall_time_s': round(time.time() - started, 1),
    }
    (run_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--name', required=True)
    parser.add_argument('--cases', default='data/test_cases.json')
    parser.add_argument('--orch-model', default=BASELINE[0])
    parser.add_argument('--orch-effort', default=BASELINE[1], help='low|medium|high|none')
    parser.add_argument('--orch-api-url', help='Endpoint chat/completions cho small LLM')
    parser.add_argument('--agent-model', default=BASELINE[0])
    parser.add_argument('--agent-effort', default=BASELINE[1])
    parser.add_argument('--responder-model', help='Mặc định = agent-model')
    parser.add_argument('--responder-effort')
    parser.add_argument('--judge-model', default='claude-opus-5-5')
    parser.add_argument('--judge-effort', default='medium')
    parser.add_argument('--no-judge', action='store_true')
    parser.add_argument('--concurrency', type=int, default=4)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--ids', help='Chỉ chạy các case này, vd t01,t06')
    parser.add_argument('--resume', action='store_true', help='Bỏ qua case đã có trong results.jsonl')
    parser.add_argument('--port-offset', type=int, default=0, help='Lệch port để chạy song song')
    args = parser.parse_args()

    cases = json.loads((ASSIGNMENT_DIR / args.cases).read_text(encoding='utf-8'))[:args.limit]
    if args.ids:
        cases = [c for c in cases if c['id'] in args.ids.split(',')]
    run_dir = OUTPUT_DIR / 'runs' / args.name
    if run_dir.exists() and not args.resume:
        raise SystemExit(f'{run_dir} đã tồn tại; đổi --name hoặc thêm --resume')
    run_dir.mkdir(parents=True, exist_ok=True)
    done_ids = {r['id'] for r in read_jsonl(run_dir / 'results.jsonl')}
    todo = [c for c in cases if c['id'] not in done_ids]
    os.environ['CS_TRACE_DIR'] = str(run_dir / 'traces')
    print(f'{args.name}: {len(todo)} hội thoại (đã có {len(done_ids)})', flush=True)

    started = time.time()
    if todo:
        agent_spec = spec_from('agent', args.agent_model, args.agent_effort)
        with start_stack(agent_spec, run_dir, args.port_offset) as urls:
            asyncio.run(run_all(args, todo, run_dir, urls))
    summary = finalize(args, run_dir, started)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
