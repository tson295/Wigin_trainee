"""Bật/tắt cả cụm service cho một lần chạy: 1 MCP server (HTTP) + 3 sub-agent A2A, mỗi cái một process.

    with start_stack(agent_model=model_spec('agent', 'claude-sonnet-5-5', 'medium'), run_dir=...) as urls:
        ...  # urls = {'product': 'http://127.0.0.1:9101', ...}

Mọi process ghi trace vào cùng CS_TRACE_DIR, log stdout/stderr vào <run_dir>/logs/.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Iterator

import httpx

from .agents import AGENTS
from .config import ASSIGNMENT_DIR, ModelSpec


def _wait(url: str, timeout_s: float, proc: subprocess.Popen, ok_codes=(200,)) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f'Process thoát sớm (code {proc.returncode}) khi chờ {url}; xem log')
        try:
            if httpx.get(url, timeout=2).status_code in ok_codes:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise TimeoutError(f'Quá {timeout_s}s chờ {url}')


@contextmanager
def start_stack(agent_model: ModelSpec, run_dir: Path, port_offset: int = 0) -> Iterator[dict[str, str]]:
    """port_offset: cộng vào mọi port (MCP 8100, agent 9101-9103) để chạy song song nhiều lần đánh giá."""
    run_dir = Path(run_dir)
    mcp_port = 8100 + port_offset
    (run_dir / 'logs').mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'CS_TRACE_DIR': str(run_dir / 'traces'), 'CS_MCP_PORT': str(mcp_port),
           'CS_MCP_URL': f'http://127.0.0.1:{mcp_port}/mcp', 'PYTHONUNBUFFERED': '1'}
    procs: list[subprocess.Popen] = []

    def spawn(name: str, args: list[str]) -> subprocess.Popen:
        log = open(run_dir / 'logs' / f'{name}.log', 'a', encoding='utf-8')
        proc = subprocess.Popen([sys.executable, *args], env=env, cwd=ASSIGNMENT_DIR,
                                stdout=log, stderr=subprocess.STDOUT)
        procs.append(proc)
        return proc

    try:
        mcp = spawn('mcp', [str(ASSIGNMENT_DIR / 'run_mcp_server.py'), '--transport', 'streamable-http'])
        # MCP chỉ có POST /mcp; GET trả 4xx nghĩa là server đã lên. Lần đầu nạp model RAG mất vài chục giây.
        _wait(f'http://127.0.0.1:{mcp_port}/mcp', 300, mcp, ok_codes=(200, 400, 405, 406))
        for name in AGENTS:
            args = [str(ASSIGNMENT_DIR / 'run_agent.py'), name, '--model', agent_model.model,
                    '--port', str(AGENTS[name].port + port_offset)]
            if agent_model.effort:
                args += ['--effort', agent_model.effort]
            spawn(f'agent-{name}', args)
        urls = {name: f'http://127.0.0.1:{spec.port + port_offset}' for name, spec in AGENTS.items()}
        for name, url in urls.items():
            _wait(f'{url}/.well-known/agent-card.json', 120, procs[-len(AGENTS) + list(AGENTS).index(name)])
        yield urls
    finally:
        for proc in procs:
            proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
