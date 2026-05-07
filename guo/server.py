#!/usr/bin/env python
"""Guo - Shiba Inu Claude Chat Desktop"""

import os
import sys
import json
import subprocess
import threading
import webbrowser
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse

# Configuration
PORT = 8520
RENDERER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'renderer')
def find_claude_bin():
    home = os.environ.get('HOME', os.environ.get('USERPROFILE', ''))
    vscode_ext = os.path.join(home, '.vscode', 'extensions')
    for name in sorted(os.listdir(vscode_ext), reverse=True):
        if name.startswith('anthropic.claude-code-'):
            return os.path.join(vscode_ext, name, 'resources', 'native-binary', 'claude.exe')
    return os.path.join(home, '.vscode/extensions/anthropic.claude-code-2.1.129-win32-x64/resources/native-binary/claude.exe')

CLAUDE_BIN = find_claude_bin()
class GuoHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=RENDERER_DIR, **kwargs)

    def do_POST(self):
        if self.path == '/api/chat':
            content_length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_length)
            data = json.loads(body.decode('utf-8', errors='replace'))
            message = data.get('message', '')

            response_text = call_claude(message)

            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps({'response': response_text}, ensure_ascii=False).encode('utf-8'))
        else:
            self.send_response(404)
            self.end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

    def log_message(self, format, *args):
        pass  # Suppress log output

def call_claude(message):
    try:
        result = subprocess.run(
            [CLAUDE_BIN, '-p', message, '-c', '--output-format', 'text', '--bare'],
            capture_output=True,
            encoding='utf-8',
            errors='replace',
            timeout=300,
            env={**os.environ},
        )
        output = result.stdout or ''
        if result.stderr:
            output += '\n' + result.stderr
        if result.returncode != 0 and not output.strip():
            output = f'[Claude 进程退出，代码: {result.returncode}]'
        if not output:
            output = '[Claude 没有返回内容]'
        # Filter out path lines from Claude banner
        lines = output.split('\n')
        filtered = [l for l in lines if CLAUDE_BIN not in l]
        return '\n'.join(filtered).strip() or output.strip()
    except subprocess.TimeoutExpired:
        return '[请求超时，请重试]'
    except FileNotFoundError:
        return f'[未找到 Claude CLI: {CLAUDE_BIN}]'
    except Exception as e:
        return f'[错误: {e}]'

def main():
    server = HTTPServer(('127.0.0.1', PORT), GuoHandler)
    print(f'Guo server running at http://127.0.0.1:{PORT}')

    stop_event = threading.Event()

    def serve():
        server.serve_forever()

    t = threading.Thread(target=serve, daemon=True)
    t.start()

    webbrowser.open(f'http://127.0.0.1:{PORT}')
    print('Browser opened. Press Ctrl+C to stop.')

    try:
        stop_event.wait()
    except KeyboardInterrupt:
        pass
    finally:
        print('\nShutting down...')
        server.shutdown()

if __name__ == '__main__':
    main()
