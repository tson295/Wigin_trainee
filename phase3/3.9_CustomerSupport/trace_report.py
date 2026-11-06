"""Xem trace từ outputs/traces/*.jsonl: bảng tổng hợp mọi trace, hoặc cây span của một trace.

    python phase3/3.9_CustomerSupport/trace_report.py              # bảng: latency, LLM calls, token, cost
    python phase3/3.9_CustomerSupport/trace_report.py <trace_id>   # cây span (prefix trace_id là đủ)
"""
import argparse
from collections import defaultdict

from cs_support.telemetry import load_spans, render_tree, summarize_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace_id', nargs='?')
    parser.add_argument('--dir', help='Thư mục trace (mặc định outputs/traces hoặc CS_TRACE_DIR)')
    args = parser.parse_args()
    traces = defaultdict(list)
    for span in load_spans(args.dir):
        traces[span['trace_id']].append(span)
    if not traces:
        print('Chưa có trace.')
        return
    if args.trace_id:
        matches = [t for t in traces if t.startswith(args.trace_id)]
        if len(matches) != 1:
            raise SystemExit(f'trace_id khớp {len(matches)} trace')
        spans = traces[matches[0]]
        print(render_tree(spans))
        print(summarize_trace(spans))
        return
    print(f"{'trace_id':<34} {'root':<22} {'latency_ms':>10} {'llm':>4} {'in_tok':>7} {'cache_r':>7} "
          f"{'cache_w':>7} {'out_tok':>7} {'cost_usd':>10} {'tools':>5} {'err':>3}")
    for trace_id, spans in sorted(traces.items(), key=lambda kv: min(s['start'] for s in kv[1])):
        s = summarize_trace(spans)
        cost = 'n/a' if s['cost_usd'] is None else f"{s['cost_usd']:.6f}"
        print(f"{trace_id:<34} {str(s['root'])[:22]:<22} {s['latency_ms']:>10.0f} {s['llm_calls']:>4} "
              f"{s['input_tokens']:>7} {s['cache_read_tokens']:>7} {s['cache_write_tokens']:>7} "
              f"{s['output_tokens']:>7} {cost:>10} {s['tool_calls']:>5} {s['errors']:>3}")


if __name__ == '__main__':
    main()
