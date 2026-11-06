"""Dashboard HTML nhỏ từ JSONL; mở file trong browser, không cần web server."""
import argparse
from collections import Counter
import html
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def summarize(events):
    llms = [e for e in events if e['type'] == 'llm']
    runs = [e for e in events if e['type'] == 'run']
    failures = Counter(e['query'] for e in runs if e['status'] == 'error')
    known = [e['cost_usd'] for e in llms if e.get('cost_usd') is not None]
    return {'llm_calls': len(llms), 'runs': len(runs),
            'avg_llm_latency_ms': mean(e['latency_ms'] for e in llms) if llms else 0,
            'avg_run_latency_ms': mean(e['latency_ms'] for e in runs) if runs else 0,
            'known_cost_usd': sum(known), 'calls_missing_cost': len(llms) - len(known),
            'top_failed_queries': failures.most_common(10)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=HERE / 'outputs/events.jsonl')
    parser.add_argument('--output', type=Path, default=HERE / 'outputs/dashboard.html')
    args = parser.parse_args()
    events = [json.loads(line) for line in args.input.read_text(encoding='utf-8').splitlines() if line.strip()]
    stats = summarize(events)
    rows = ''.join(f'<tr><td>{html.escape(q)}</td><td>{count}</td></tr>' for q, count in stats['top_failed_queries'])
    content = f'''<!doctype html><html lang="vi"><meta charset="utf-8"><title>Assignment 3.7</title>
<style>body{{font:16px system-ui;max-width:950px;margin:50px auto;padding:20px;background:#f5f7fb;color:#20304a}}
section{{background:white;padding:24px;border-radius:12px;margin:16px 0}}td,th{{padding:12px;text-align:left}}</style>
<h1>LLM Observability</h1><section><h2>{stats['runs']} runs · {stats['llm_calls']} LLM calls</h2>
<p>Trung bình LLM: {stats['avg_llm_latency_ms']:.1f} ms · Trung bình run: {stats['avg_run_latency_ms']:.1f} ms</p>
<p>Tổng chi phí ước tính đã biết: ${stats['known_cost_usd']:.6f}</p>
<p>{stats['calls_missing_cost']} calls chưa đủ dữ liệu giá/token — không tính thành miễn phí.</p></section>
<section><h2>Top failed queries</h2><table><tr><th>Query</th><th>Failed runs</th></tr>{rows or '<tr><td>Chưa có lỗi</td><td>0</td></tr>'}</table></section>
<p>Snapshot từ JSONL. Chạy lại dashboard.py để cập nhật. Demo fixture có latency/token giả lập, không phải benchmark.</p></html>'''
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding='utf-8')
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print('Dashboard:', args.output)


if __name__ == '__main__':
    main()
