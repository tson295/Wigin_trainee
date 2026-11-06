"""Gộp summary.json của các lần chạy thành 2 bảng theo đề → outputs/report.md.

1. So sánh orchestrator: API LLM, Small LLM (zero-shot), SFT, DPO.
2. Đổi model / reasoning level so với baseline: chi phí, thời gian, LLM Judge, Tool-call F1.

    python report.py
"""
import json

from cs_support.config import OUTPUT_DIR

RUNS = OUTPUT_DIR / 'runs'
BASELINE = 'api-sonnet-medium'

ORCH_TABLE = [  # sub-agent + responder cố định Sonnet 5.5 @ medium, chỉ đổi orchestrator
    (BASELINE, 'API LLM (Claude Sonnet 5.5 @ medium)'),
    ('qwen-zeroshot', 'Small LLM (Qwen2.5-3B, zero-shot)'),
    ('qwen-sft', 'Small LLM + SFT (LoRA)'),
    ('qwen-dpo', 'Small LLM + SFT + DPO'),
]
COST_TABLE = [  # mọi vai trò cùng cấu hình
    (BASELINE, 'Sonnet 5.5 @ medium (baseline)'),
    ('api-sonnet-low', 'Sonnet 5.5 @ low'),
    ('api-sonnet-high', 'Sonnet 5.5 @ high'),
    ('api-opus-medium', 'Opus 5.5 @ medium'),
    ('api-haiku-medium', 'Haiku 5.5 @ medium'),
]


def load(name: str) -> dict | None:
    path = RUNS / name / 'summary.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def pct(x) -> str:
    return '–' if x is None else f'{x * 100:.1f}%'


def delta(value, base) -> str:
    return '' if not base else f' ({(value / base - 1) * 100:+.0f}%)'


def main():
    base = load(BASELINE)
    lines = ['## 1. So sánh API LLM, Small LLM, SFT và DPO (vai trò orchestrator)', '',
             'Sub-agent và responder cố định Claude Sonnet 5.5 @ medium; chỉ thay model orchestrator. '
             'Qwen tự host (vLLM, RTX A4000) nên phần orchestrator không có cost token.', '',
             '| Orchestrator | Task success (LLM Judge Pass) | Routing accuracy | Tool-call F1 | Latency TB (s) | Cost/hội thoại |',
             '|---|---|---|---|---|---|']
    for name, label in ORCH_TABLE:
        s = load(name)
        lines.append(f'| {label} | (chưa chạy) | | | | |' if not s else
                     f"| {label} | {pct(s['judge_pass_rate'])} | {pct(s['routing_accuracy'])} | {s['tool_f1']:.3f} | "
                     f"{s['latency_s_mean']} | ${s['cost_usd_per_conv']:.4f} |")
    lines += ['', '## 2. Đổi model / reasoning level (so với baseline Sonnet 5.5 @ medium)', '',
              'Mọi vai trò (orchestrator, 3 sub-agent, responder) dùng cùng cấu hình.', '',
              '| Cấu hình | LLM Judge Pass | Tool-call F1 | Latency TB (s) | Cost/hội thoại |',
              '|---|---|---|---|---|']
    for name, label in COST_TABLE:
        s = load(name)
        lines.append(f'| {label} | (chưa chạy) | | | |' if not s else
                     f"| {label} | {pct(s['judge_pass_rate'])} | {s['tool_f1']:.3f} | "
                     f"{s['latency_s_mean']}{delta(s['latency_s_mean'], base and base['latency_s_mean'])} | "
                     f"${s['cost_usd_per_conv']:.4f}{delta(s['cost_usd_per_conv'], base and base['cost_usd_per_conv'])} |")
    (OUTPUT_DIR / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
