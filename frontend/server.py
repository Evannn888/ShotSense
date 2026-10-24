#!/usr/bin/env python3
"""Loopback-only, read-only viewer for exact saved ShotSense photo outputs.

Static files are restricted to dist/. Full-size PNGs have a separate explicit
case/route whitelist; no upload, inference, project-root or directory endpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit, parse_qs

FRONTEND = Path(__file__).resolve().parent
PROJECT = FRONTEND.parent
DIST = (FRONTEND / 'dist').resolve()
NATIVE_ROOT = (PROJECT / 'artifacts/experiments/style_recipe_v3_manual/results').resolve()
SAFE_KEY = re.compile(r'^[a-z0-9_-]+$')


def load_native_map() -> dict:
    mapping = json.loads((FRONTEND / 'native-map.json').read_text())
    if mapping.get('readOnly') is not True or mapping.get('pathBase') != 'project-root':
        raise ValueError('Unsupported native map')
    entries = mapping['entries']
    for case, routes in entries.items():
        if not SAFE_KEY.fullmatch(case):
            raise ValueError('Invalid case key')
        for route, item in routes.items():
            path = (PROJECT / item['path']).resolve()
            if not SAFE_KEY.fullmatch(route) or not path.is_relative_to(NATIVE_ROOT) or path.suffix != '.png':
                raise ValueError('Native path must be a whitelisted experiment PNG')
            if not re.fullmatch(r'[a-f0-9]{64}', item['sha256']):
                raise ValueError('Invalid native digest')
    return entries


class Handler(BaseHTTPRequestHandler):
    server_version = 'ShotSenseLocal/1'

    def do_GET(self):
        self.respond(False)

    def do_HEAD(self):
        self.respond(True)

    def unsupported(self):
        self.send_response(HTTPStatus.METHOD_NOT_ALLOWED)
        self.send_header('Allow', 'GET, HEAD')
        self.send_header('Content-Length', '0')
        self.end_headers()

    do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = unsupported

    def error(self, code, message, head):
        body = (message + '\n').encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'text/plain; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def respond(self, head):
        authorities = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
        if self.headers.get('Host', '').strip().lower() not in authorities:
            return self.error(403, 'Local host required', head)
        origin = self.headers.get('Origin')
        if origin is not None and origin not in {f'http://{host}' for host in authorities}:
            return self.error(403, 'Same origin required', head)
        parsed = urlsplit(self.path)
        try:
            url_path = unquote(parsed.path, errors='strict')
        except (UnicodeError, ValueError):
            return self.error(400, 'Invalid URL', head)
        if not url_path.startswith('/') or url_path.startswith('//') or '\\' in url_path or '\0' in url_path or any(p in ('.', '..') for p in url_path.split('/')):
            return self.error(403, 'Path not allowed', head)
        if url_path == '/health':
            body = json.dumps({'status': 'ok', 'readOnly': True, 'nativeCount': sum(map(len, self.server.native_entries.values()))}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            if not head:
                self.wfile.write(body)
            return
        download = parse_qs(parsed.query).get('download') == ['1']
        filename = None
        if url_path.startswith('/native/'):
            parts = url_path.split('/')
            if len(parts) != 4 or not parts[3].endswith('.png'):
                return self.error(404, 'Saved result not found', head)
            case, route = parts[2], parts[3][:-4]
            item = self.server.native_entries.get(case, {}).get(route)
            if not item:
                return self.error(404, 'Saved result not found', head)
            path = (PROJECT / item['path']).resolve()
            if not path.is_relative_to(NATIVE_ROOT) or not path.is_file():
                return self.error(404, 'Saved result unavailable', head)
            # Open first, then validate and stream the same handle. No arbitrary paths.
            try:
                stream = path.open('rb')
                digest = hashlib.sha256()
                while block := stream.read(1024 * 1024):
                    digest.update(block)
                if digest.hexdigest() != item['sha256']:
                    stream.close()
                    return self.error(409, 'Saved result identity mismatch', head)
                stream.seek(0)
            except OSError:
                return self.error(404, 'Saved result unavailable', head)
            mime = 'image/png'
            filename = item['downloadName']
        else:
            relative = 'index.html' if url_path == '/' else url_path.lstrip('/')
            path = (DIST / relative).resolve()
            if not path.is_relative_to(DIST) or not path.is_file():
                return self.error(404, 'Page not found', head)
            try:
                stream = path.open('rb')
            except OSError:
                return self.error(404, 'File unavailable', head)
            mime = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
            filename = path.name
        with stream:
            size = stream.seek(0, 2)
            stream.seek(0)
            self.send_response(200)
            self.send_header('Content-Type', mime + ('; charset=utf-8' if mime.startswith('text/') else ''))
            self.send_header('Content-Length', str(size))
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Referrer-Policy', 'same-origin')
            self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self'; script-src 'self'; style-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'")
            safe_name = re.sub(r'[^a-zA-Z0-9._-]', '_', filename)
            self.send_header('Content-Disposition', f'{"attachment" if download else "inline"}; filename="{safe_name}"')
            self.end_headers()
            if not head:
                try:
                    while chunk := stream.read(1024 * 1024):
                        self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8773)
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    server.native_entries = load_native_map()
    print(f'ShotSense local frontend: http://127.0.0.1:{args.port}/', flush=True)
    print('Read-only static preview and 108 whitelisted native PNGs. Ctrl-C to stop.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
