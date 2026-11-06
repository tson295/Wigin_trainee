"""Một chỗ ghi JSONL và Langfuse spans/generations cho HTTP LLM tự viết."""
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
from uuid import uuid4

import requests
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
load_dotenv(HERE.parents[1] / '.env', override=False)


class Telemetry:
    def __init__(self, path=HERE / 'outputs/events.jsonl', langfuse=False):
        self.path = Path(path)
        self.run_id = uuid4().hex
        self.query = ''
        self.client = None
        if langfuse:
            if not os.getenv('LANGFUSE_PUBLIC_KEY') or not os.getenv('LANGFUSE_SECRET_KEY'):
                raise ValueError('Cần LANGFUSE_PUBLIC_KEY và LANGFUSE_SECRET_KEY')
            from langfuse import get_client
            self.client = get_client()

    def log(self, event):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('a', encoding='utf-8') as file:
            file.write(json.dumps({'timestamp': datetime.now(timezone.utc).isoformat(),
                'run_id': self.run_id, 'query': self.query, **event}, ensure_ascii=False) + '\n')

    def span(self, name, kind='span', **kwargs):
        if self.client:
            return self.client.start_as_current_observation(name=name, as_type=kind, **kwargs)
        return nullcontext(None)

    @contextmanager
    def run(self, query, pipeline):
        self.run_id, self.query = uuid4().hex, query
        started, status = time.perf_counter(), 'ok'
        try:
            with self.span(pipeline, input={'query': query}) as span:
                try:
                    yield
                except Exception as error:
                    status = 'error'
                    if span:
                        span.update(level='ERROR', status_message=type(error).__name__)
                    raise
        finally:
            self.log({'type': 'run', 'pipeline': pipeline, 'status': status,
                      'latency_ms': (time.perf_counter() - started) * 1000})
            # Root span phải đóng trước flush, nếu không root chưa được export.
            if self.client:
                self.client.flush()

    def retrieve(self, query, retrieve_fn):
        started = time.perf_counter()
        with self.span('retrieval', kind='retriever', input={'query': query}) as span:
            try:
                chunks = retrieve_fn()
                event = {'type': 'retrieval', 'status': 'ok', 'top_k': len(chunks), 'chunks': chunks,
                         'latency_ms': (time.perf_counter() - started) * 1000}
                self.log(event)
                if span:
                    span.update(output=chunks, metadata={'top_k': len(chunks)})
                return chunks
            except Exception as error:
                self.log({'type': 'retrieval', 'status': 'error', 'error_type': type(error).__name__,
                          'latency_ms': (time.perf_counter() - started) * 1000})
                if span:
                    span.update(level='ERROR', status_message=type(error).__name__)
                raise

    def llm(self, messages, responder=None, model=None):
        model = model or os.getenv('LLM_MODEL', 'unconfigured')
        prompt_hash = hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False,
                                                separators=(',', ':')).encode()).hexdigest()
        started = time.perf_counter()
        event = {'type': 'llm', 'model': model, 'prompt_hash': prompt_hash,
                 'tokens_in': None, 'tokens_out': None, 'cost_usd': None, 'status': 'ok',
                 'mode': 'fixture' if responder else 'live'}
        with self.span('llm-call', kind='generation', model=model, input=messages,
                       metadata={'prompt_hash': prompt_hash, 'mode': event['mode']}) as span:
            try:
                if responder:
                    payload = responder(messages)
                else:
                    url = os.getenv('LLM_API_URL')
                    if not url or model == 'unconfigured':
                        raise ValueError('Cần LLM_API_URL và LLM_MODEL')
                    key = os.getenv('LLM_API_KEY') or os.getenv('OPENAI_API_KEY')
                    headers = {'Content-Type': 'application/json'}
                    if key:
                        headers['Authorization'] = f'Bearer {key}'
                    response = requests.post(url, headers=headers,
                        json={'model': model, 'messages': messages, 'temperature': 0}, timeout=60)
                    response.raise_for_status()
                    payload = response.json()
                answer = payload['choices'][0]['message']['content']
                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError('LLM trả nội dung rỗng/không phải text')
                usage = payload.get('usage') or {}
                event.update(tokens_in=usage.get('prompt_tokens'), tokens_out=usage.get('completion_tokens'))
                # Không đặt giá mặc định thành 0: không biết giá khác với miễn phí.
                rates = [os.getenv('LLM_INPUT_USD_PER_MILLION'), os.getenv('LLM_OUTPUT_USD_PER_MILLION')]
                if all(rate is not None for rate in rates) and all(event[k] is not None for k in ('tokens_in', 'tokens_out')):
                    price_in, price_out = map(float, rates)
                    if min(price_in, price_out) < 0:
                        raise ValueError('Giá token không được âm')
                    event['cost_usd'] = (event['tokens_in'] * price_in + event['tokens_out'] * price_out) / 1_000_000
                if span:
                    details = {k: v for k, v in {'input': event['tokens_in'], 'output': event['tokens_out']}.items() if v is not None}
                    update = {'output': answer, 'usage_details': details}
                    if event['cost_usd'] is not None:
                        update['cost_details'] = {'total': event['cost_usd']}
                    span.update(**update)
                return answer
            except Exception as error:
                event.update(status='error', error_type=type(error).__name__)
                if span:
                    span.update(level='ERROR', status_message=type(error).__name__)
                raise
            finally:
                event['latency_ms'] = (time.perf_counter() - started) * 1000
                self.log(event)


def fixture_response(answer):
    return {'choices': [{'message': {'content': answer}}],
            'usage': {'prompt_tokens': 100, 'completion_tokens': 20}}
