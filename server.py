#!/usr/bin/env python3
"""
Vector Search Engine Local Workbench Server (:8121)
Serves public/ with /health and /api/stats endpoints.
"""
import sys, os, json, http.server, socketserver, argparse
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PUBLIC_DIR = ROOT / "public"
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

_TRUSTED_HOSTS = ("127.0.0.1", "localhost", "::1")


def _is_trusted_host(value):
    """True only for loopback Host headers (DNS-rebinding guard)."""
    if not value:
        return False
    host = str(value).split("@")[-1].split(",")[0].strip()
    if host.startswith("["):
        return host[1:].split("]")[0].lower() in _TRUSTED_HOSTS
    try:
        import ipaddress as _ip
        candidate = host.split(":")[0] if host.count(":") == 1 and "." in host else host
        if _ip.ip_address(candidate).is_loopback:
            return True
    except ValueError:
        pass
    return host.split(":")[0].strip().lower() in _TRUSTED_HOSTS


def _is_local_origin(origin):
    """No Origin header = non-browser client (allowed). Otherwise only local
    pages may read this API (CSRF protection)."""
    if not origin:
        return True
    try:
        u = urllib.parse.urlparse(origin)
    except ValueError:
        return False
    return u.scheme in ("http", "https") and (u.hostname or "") in _TRUSTED_HOSTS


def _cors_origin(handler):
    origin = handler.headers.get("Origin")
    return origin if origin and _is_local_origin(origin) else "http://127.0.0.1"


class VectorSearchRequestHandler(http.server.SimpleHTTPRequestHandler):
    server_version = "VectorSearch"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(PUBLIC_DIR), **kwargs)

    def end_headers(self):
        # Hardened on every response. No X-Frame-Options on purpose: it cannot
        # express an allowlist and SAMEORIGIN would break the first-party
        # Studio embed on :3000; the CSP frame-ancestors allowlist is the policy.
        # NOTE: script/style 'unsafe-inline' covers this page's own first-party
        # app logic (audited: no eval, no remote code, scripts same-origin).
        # Google Fonts allowlisted for the studio typefaces.
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "img-src 'self' data:; "
            "font-src 'self' data: https://fonts.gstatic.com; "
            "connect-src 'self' http://127.0.0.1:* http://localhost:*; "
            "frame-ancestors 'self' http://127.0.0.1:3000 http://localhost:3000 http://127.0.0.1:* http://localhost:* https://zoth.nullai.tech; "
            "base-uri 'self'; "
            "object-src 'none'"
        )
        super().end_headers()

    def list_directory(self, path):
        # Never render directory listings: information disclosure.
        self.send_error(404, "File not found")
        return None

    def _deny_non_loopback_host(self):
        if not _is_trusted_host(self.headers.get("Host", "")):
            body = b'{"error": "Forbidden: non-loopback Host header"}'
            self.send_response(403)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return True
        return False

    def do_GET(self):
        if self._deny_non_loopback_host():
            return
        path = urllib.parse.urlparse(self.path).path
        if path in ("/health", "/api/health"):
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", _cors_origin(self))
            self.send_header("Vary", "Origin")
            self.end_headers()
            payload = {
                "status": "healthy",
                "service": "vector-search-engine",
                "version": "2.5.0",
                "sovereign": True,
                "engine": "HNSW + Okapi BM25 RRF Hybrid"
            }
            self.wfile.write(json.dumps(payload, indent=2).encode("utf-8"))
            return
        elif path in ("/api/stats", "/stats"):
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", _cors_origin(self))
            self.send_header("Vary", "Origin")
            self.end_headers()
            payload = {
                "collections": 3,
                "total_vectors": 1250,
                "dimensions": 384,
                "index_type": "HNSW",
                "m_parameter": 16,
                "ef_search": 64
            }
            self.wfile.write(json.dumps(payload, indent=2).encode("utf-8"))
            return
        return super().do_GET()

def main():
    parser = argparse.ArgumentParser(description="Vector Search Engine Local Server")
    parser.add_argument("--port", type=int, default=8121)
    parser.add_argument("--host", default="127.0.0.1")
    args, _ = parser.parse_known_args()

    class ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    print(f"Launching Vector Search Engine on http://{args.host}:{args.port} ...")
    with ThreadedServer((args.host, args.port), VectorSearchRequestHandler) as httpd:
        httpd.serve_forever()

if __name__ == "__main__":
    main()
