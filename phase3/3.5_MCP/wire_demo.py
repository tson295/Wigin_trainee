"""Nhìn JSON-RPC thô qua stdio, không dùng MCP client SDK."""
import json
from pathlib import Path
import queue
import subprocess
import sys
import threading


def main():
    process = subprocess.Popen([sys.executable, str(Path(__file__).with_name('server.py'))],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    lines = queue.Queue()

    def read_lines():
        for line in process.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=read_lines, daemon=True).start()

    def send(message):
        print('CLIENT → SERVER', json.dumps(message, ensure_ascii=False))
        process.stdin.write(json.dumps(message) + '\n')
        process.stdin.flush()
        if 'id' not in message:  # notification không có response
            return
        while True:
            line = lines.get(timeout=15)
            if line is None:
                raise RuntimeError('Server đóng stdout')
            reply = json.loads(line)
            print('SERVER → CLIENT', line.strip())
            if reply.get('id') == message['id']:
                if 'error' in reply:
                    raise RuntimeError(reply['error'])
                return reply
    try:
        send({'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {
            'protocolVersion': '2025-06-18', 'capabilities': {},
            'clientInfo': {'name': 'wire-demo', 'version': '1.0'}}})
        send({'jsonrpc': '2.0', 'method': 'notifications/initialized'})
        send({'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list', 'params': {}})
        send({'jsonrpc': '2.0', 'id': 3, 'method': 'tools/call', 'params': {
            'name': 'execute_python', 'arguments': {'code': 'print(2 + 3)'}}})
    finally:
        process.stdin.close()
        process.terminate()
        process.wait(timeout=10)


if __name__ == '__main__':
    main()
