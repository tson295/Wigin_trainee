"""MCP tools cho bài tập; stdout dành riêng cho JSON-RPC."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from mcp.server.fastmcp import FastMCP

# Empower agent only to read files and list directories in the workspace, and run Python code with a timeout.
ROOT = Path(os.getenv('MCP_WORKSPACE', Path(__file__).parent / 'workspace')).resolve()
mcp = FastMCP('Assignment 3.5', host='127.0.0.1', port=8000, json_response=True)


def resolve_path(path):
    target = (ROOT / path).resolve()
    if not target.is_relative_to(ROOT):
        raise ValueError('Đường dẫn phải nằm trong MCP_WORKSPACE')
    return target


@mcp.tool()
def read_file(path: str) -> str:
    """Đọc file UTF-8 trong workspace, tối đa 100 KB."""
    with resolve_path(path).open('rb') as file:
        content = file.read(100_001)
    if len(content) > 100_000:
        raise ValueError('File lớn hơn 100 KB')
    return content.decode('utf-8')


@mcp.tool()
def list_directory(path: str = '.') -> list[dict]:
    """Liệt kê tên và loại của tối đa 200 mục trong thư mục workspace."""
    entries = sorted(resolve_path(path).iterdir(), key=lambda p: p.name)
    return [{'name': p.name, 'type': 'directory' if p.is_dir() else 'file'} for p in entries[:200]]


@mcp.tool()
def execute_python(code: str) -> dict:
    """Chạy Python tin cậy, tối đa 5 giây. Đây không phải sandbox bảo mật."""
    if len(code) > 10_000:
        raise ValueError('Code tối đa 10000 ký tự')
    # CWD tạm và env tối thiểu; code vẫn có quyền của user trên máy.
    with tempfile.TemporaryDirectory() as cwd, tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            run = subprocess.run([sys.executable, '-I', '-c', code], cwd=cwd,
                                 env={'PATH': os.defpath}, stdout=out, stderr=err, timeout=5)
            returncode, timed_out = run.returncode, False
        except subprocess.TimeoutExpired:
            returncode, timed_out = None, True
        out.seek(0)
        err.seek(0)
        return {'stdout': out.read(10001).decode('utf-8', errors='replace')[:10000],
                'stderr': err.read(10001).decode('utf-8', errors='replace')[:10000],
                'returncode': returncode, 'timed_out': timed_out}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--transport', choices=['stdio', 'streamable-http'], default='stdio')
    args = parser.parse_args()
    mcp.run(transport=args.transport)
