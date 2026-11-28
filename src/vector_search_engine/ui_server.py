"""Pure Python UI server and REST API for Vector Studio.

Serves the Vector Studio web interface (design influenced by Material 3) and provides
REST endpoints for collection management, dense vector search, sparse BM25 search,
hybrid RRF fusion, graph visualizer inspection, diagnostics, and synthetic benchmarks.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from urllib.parse import parse_qs, unquote, urlparse

from vector_search_engine.compat import (
    get_platform_info,
    safe_ensure_dir,
    safe_path_normalization,
)
from vector_search_engine.models import (
    CollectionConfig,
    CollectionStats,
    DistanceMetric,
    HNSWConfig,
    IndexType,
    IVFConfig,
    SearchResult,
    VectorItem,
)
from vector_search_engine.indexes import FlatIndex, HNSWIndex
from vector_search_engine.metrics import generate_random_vector
from vector_search_engine.collection import VectorCollection

# Global in-memory registry of collections
_COLLECTIONS_REGISTRY: Dict[str, VectorCollection] = {}
_REGISTRY_LOCK = threading.Lock()
_START_TIME = time.time()

_TRUSTED_HOSTS = ("127.0.0.1", "localhost", "::1")

# Max JSON request body: 1 MiB. Anything larger is a 413, never read fully.
_MAX_JSON_BODY = 1_048_576


class _BadInput(ValueError):
    """Malformed user input that must surface as HTTP 400 (never 500)."""


def _is_trusted_host(value) -> bool:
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


def _clamp_num(value: Any, cast, default: Any, lo: float, hi: float, name: str) -> Any:
    """Coerce a JSON scalar into [lo, hi]; garbage raises _BadInput (400)."""
    if value is None:
        return default
    try:
        num = cast(value)
    except (TypeError, ValueError):
        raise _BadInput(f"field '{name}' must be numeric")
    if isinstance(num, float) and (num != num or num in (float("inf"), float("-inf"))):
        raise _BadInput(f"field '{name}' must be numeric")
    return max(lo, min(hi, num))


def _sanitize_col_name(value: Any) -> str:
    """Collection names are URL-safe tokens (also registry keys)."""
    import re
    name = str(value or "").strip()
    if not re.match(r"^[A-Za-z0-9_-]{1,64}$", name):
        raise _BadInput("field 'name' must be 1-64 chars of [A-Za-z0-9_-]")
    return name

# Root directory for public static assets
PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent
PUBLIC_DIR = PACKAGE_ROOT / "public"

EMBEDDED_HTML_FALLBACK = """<!DOCTYPE html>
<html>
<head><title>Vector Studio</title></head>
<body><h1>Vector Studio</h1><p>Embedded UI active.</p></body>
</html>"""


def _safe_rel(raw: str) -> str:
    """Request path -> safe relative path inside a static dir; '' (index) if it
    tries to climb out with '..' or is absolute. Raw request paths are not normalised."""
    from urllib.parse import unquote
    rel = unquote(str(raw or "")).replace("\\", "/").lstrip("/")
    parts = [p for p in rel.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts) or ":" in (parts[0] if parts else ""):
        return ""
    return "/".join(parts)


def _is_local_origin(origin) -> bool:
    """True for no Origin (CLI/curl/same-origin GET) or a localhost origin."""
    if not origin:
        return True
    from urllib.parse import urlparse
    try:
        u = urlparse(origin)
    except Exception:
        return False
    return u.scheme in ("http", "https") and (u.hostname or "") in ("localhost", "127.0.0.1", "::1")


def _cors_origin(handler) -> str:
    """Echo the Origin only when it is local; never '*'."""
    origin = handler.headers.get("Origin", "")
    return origin if origin and _is_local_origin(origin) else "http://127.0.0.1"


class StudioRequestHandler(BaseHTTPRequestHandler):
    """HTTP Request Handler providing REST API and static asset delivery."""

    server_version = "VectorStudio"

    def end_headers(self):
        # Hardened on every response. No X-Frame-Options on purpose: it cannot
        # express an allowlist and SAMEORIGIN would break the first-party
        # Studio embed on :3000; the CSP frame-ancestors allowlist is the policy.
        # NOTE: script/style 'unsafe-inline' covers this page's own first-party
        # app logic (audited: no eval, no remote code, scripts same-origin).
        # Google Fonts allowlisted for Google Sans / Roboto Mono / Roboto.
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
            "object-src 'none'",
        )
        super().end_headers()

    def _deny_non_loopback_host(self) -> bool:
        """Reject DNS-rebinding style Host headers with 403. True when denied."""
        if not _is_trusted_host(self.headers.get("Host", "")):
            body = b'{"error": "Forbidden: non-loopback Host header"}'
            self.send_response(403)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return True
        return False

    def _deny_evil_origin(self) -> bool:
        """Reject cross-origin browser POST/DELETE with JSON 403."""
        if not _is_local_origin(self.headers.get("Origin")):
            body = b'{"error": "cross-origin request blocked"}'
            self.send_response(403)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return True
        return False

    def _set_headers(
        self,
        status_code: int = 200,
        content_type: str = "application/json",
    ) -> None:
        self.send_response(status_code)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", _cors_origin(self))
        self.send_header("Vary", "Origin")
        self.send_header("Vary", "Origin")
        self.send_header(
            "Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"
        )
        self.send_header(
            "Access-Control-Allow-Headers", "Content-Type, Authorization"
        )
        self.end_headers()

    def do_OPTIONS(self) -> None:
        """Handle CORS preflight requests."""
        if self._deny_non_loopback_host():
            return
        self._set_headers(204)

    def _send_json(self, data: Any, status_code: int = 200) -> None:
        """Serialize and send JSON response with Content-Length header."""
        try:
            body = json.dumps(data, indent=2, default=str).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", _cors_origin(self))
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_error_json(self, message: str, status_code: int = 400) -> None:
        """Send JSON error payload."""
        self._send_json({"error": message, "status": status_code}, status_code=status_code)

    def _parse_json_body(self) -> Dict[str, Any]:
        # Raises _BadInput (a ValueError): oversize -> 413, malformed -> 400.
        try:
            content_length = int(self.headers.get("Content-Length") or 0)
        except (TypeError, ValueError):
            content_length = 0
        if content_length < 0:
            content_length = 0
        if content_length > _MAX_JSON_BODY:
            raise _BadInput("Request body too large (max 1 MiB)")
        if content_length == 0:
            return {}
        try:
            raw_body = self.rfile.read(content_length).decode("utf-8")
            body = json.loads(raw_body.strip() or "{}")
        except (UnicodeDecodeError, ValueError):
            raise _BadInput("Malformed JSON request body")
        if not isinstance(body, dict):
            raise _BadInput("JSON body must be an object")
        return body

    def do_GET(self) -> None:
        """Route GET requests for static files and REST endpoints."""
        if self._deny_non_loopback_host():
            return
        parsed_url = urlparse(self.path)
        path = unquote(parsed_url.path)

        # Health endpoint
        if path in ("/api/health", "/health"):
            self._send_json({
                "status": "ok",
                "version": "0.1.0",
                "service": "vector-search-engine",
                "uptime_seconds": round(time.time() - _START_TIME, 2),
            })
            return

        # Diagnostics endpoint
        if path == "/api/diagnostics":
            plat = get_platform_info()
            with _REGISTRY_LOCK:
                total_vectors = sum(len(c) for c in _COLLECTIONS_REGISTRY.values())
                cols_count = len(_COLLECTIONS_REGISTRY)

            self._send_json({
                "platform": plat.to_dict(),
                "uptime_seconds": round(time.time() - _START_TIME, 2),
                "collections_count": cols_count,
                "total_vectors": total_vectors,
            })
            return

        # Collections list
        if path == "/api/collections":
            with _REGISTRY_LOCK:
                collections_list = []
                for name, col in _COLLECTIONS_REGISTRY.items():
                    stats = col.stats()
                    collections_list.append({
                        "name": name,
                        "count": stats.count,
                        "dimension": stats.dimension,
                        "metric": stats.metric,
                        "index_type": stats.index_type,
                        "memory_bytes": stats.memory_bytes,
                    })
            self._send_json({"collections": collections_list})
            return

        # Collection detail / stats / items
        if path.startswith("/api/collections/"):
            sub_path = path[len("/api/collections/"):]
            parts = sub_path.split("/")
            col_name = parts[0]

            with _REGISTRY_LOCK:
                col = _COLLECTIONS_REGISTRY.get(col_name)

            if col is None:
                self._send_error_json(f"Collection '{col_name}' not found", status_code=404)
                return

            if len(parts) == 1:
                # GET /api/collections/<name>
                self._send_json({
                    "name": col_name,
                    "config": col.config.to_dict(),
                    "count": col.count,
                    "stats": col.stats().to_dict(),
                })
                return
            elif len(parts) == 2 and parts[1] == "stats":
                # GET /api/collections/<name>/stats
                self._send_json(col.stats().to_dict())
                return
            elif len(parts) == 2 and parts[1] in ("items", "export"):
                # GET /api/collections/<name>/items
                with _REGISTRY_LOCK:
                    items_data = [item.to_dict() for item in col._items.values()]
                self._send_json({"collection": col_name, "count": len(items_data), "items": items_data})
                return
            elif len(parts) == 2 and parts[1] == "clusters":
                # GET /api/collections/<name>/clusters
                qs = parse_qs(parsed_url.query)
                try:
                    k = _clamp_num(qs.get("k", [3])[0], int, 3, 1, 128, "k")
                except _BadInput as e:
                    self._send_error_json(str(e), status_code=400)
                    return
                method = qs.get("method", ["kmeans"])[0]
                with _REGISTRY_LOCK:
                    res = col.cluster(k=k, method=method)
                self._send_json(res.to_dict())
                return

        # Static Asset Serving
        self._serve_static_file(path)

    def _serve_static_file(self, path: str) -> None:
        """Serve public frontend assets or fallback embedded HTML."""
        if path in ("/", "/index.html", ""):
            index_path = PUBLIC_DIR / "index.html"
            if index_path.exists():
                content = index_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Access-Control-Allow-Origin", _cors_origin(self))
                self.send_header("Vary", "Origin")
                self.end_headers()
                self.wfile.write(content)
            else:
                content = EMBEDDED_HTML_FALLBACK.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Access-Control-Allow-Origin", _cors_origin(self))
                self.send_header("Vary", "Origin")
                self.end_headers()
                self.wfile.write(content)
            return

        # Attempt to serve relative file from public directory (traversal-safe:
        # _safe_rel drops '..'/absolute/drive segments, resolve() enforces
        # containment; no directory listings ever).
        rel_path = _safe_rel(path)
        target_file = None
        if rel_path:
            try:
                base = PUBLIC_DIR.resolve()
                candidate = (base / rel_path).resolve()
                if str(candidate).startswith(str(base) + os.sep) and candidate.is_file():
                    target_file = candidate
            except (OSError, RuntimeError):
                target_file = None
        if target_file is not None:
            mime_type, _ = mimetypes.guess_type(str(target_file))
            mime_type = mime_type or "application/octet-stream"
            content = target_file.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Access-Control-Allow-Origin", _cors_origin(self))
            self.send_header("Vary", "Origin")
            self.end_headers()
            self.wfile.write(content)
        else:
            self._send_error_json(f"Not Found: {path}", status_code=404)

    def do_POST(self) -> None:
        """Route POST requests for collection creation, inserts, queries, benchmarks."""
        if self._deny_non_loopback_host():
            return
        if self._deny_evil_origin():
            return
        parsed_url = urlparse(self.path)
        path = unquote(parsed_url.path)

        try:
            body = self._parse_json_body()
        except _BadInput as e:
            self._send_error_json(str(e), status_code=413 if "too large" in str(e) else 400)
            return
        except ValueError as e:
            self._send_error_json(str(e), status_code=400)
            return

        try:
            self._dispatch_post(path, body)
        except _BadInput as e:
            self._send_error_json(str(e), status_code=400)
        except ValueError as e:
            self._send_error_json(f"Invalid request: {e}", status_code=400)

    def _dispatch_post(self, path: str, body: Dict[str, Any]) -> None:
        """Route POST actions. Raises _BadInput on malformed user input."""
        # POST /api/collections (Create collection)
        if path == "/api/collections":
            col_name = _sanitize_col_name(body.get("name"))

            dim = _clamp_num(body.get("dimension", 128), int, 128, 1, 4096, "dimension")
            metric = body.get("metric", "cosine")
            index_type = body.get("index_type", "hnsw")
            hnsw_cfg = body.get("hnsw_config")
            ivf_cfg = body.get("ivf_config")

            config = CollectionConfig(
                name=col_name,
                dimension=dim,
                metric=DistanceMetric.from_str(metric),
                index_type=IndexType.from_str(index_type),
                hnsw_config=HNSWConfig.from_dict(hnsw_cfg) if hnsw_cfg else HNSWConfig(),
                ivf_config=IVFConfig.from_dict(ivf_cfg) if ivf_cfg else None,
            )

            with _REGISTRY_LOCK:
                _COLLECTIONS_REGISTRY[col_name] = VectorCollection(config=config)

            self._send_json({"status": "created", "name": col_name, "config": config.to_dict()}, status_code=201)
            return

        # POST /api/benchmark (Run synthetic performance benchmark)
        if path == "/api/benchmark":
            res = self._run_benchmark(body)
            self._send_json(res)
            return

        # Sub-routes under /api/collections/<name>
        if path.startswith("/api/collections/"):
            sub_path = path[len("/api/collections/"):]
            parts = sub_path.split("/")
            col_name = parts[0]

            with _REGISTRY_LOCK:
                col = _COLLECTIONS_REGISTRY.get(col_name)

            if col is None:
                self._send_error_json(f"Collection '{col_name}' not found", status_code=404)
                return

            if len(parts) == 2 and parts[1] == "insert":
                # POST /api/collections/<name>/insert
                docs = body.get("documents") or body.get("items") or []
                if isinstance(docs, dict):
                    docs = [docs]
                if not isinstance(docs, list):
                    self._send_error_json("Expected 'documents' to be a list", status_code=400)
                    return

                if len(docs) > 1000:
                    self._send_error_json("Too many documents (max 1000 per request)", status_code=400)
                    return
                inserted_ids = []
                for doc in docs:
                    if not isinstance(doc, dict):
                        self._send_error_json("Each document must be an object", status_code=400)
                        return
                    doc_id = str(doc.get("id") or f"doc_{len(col) + 1}")
                    vec = doc.get("vector")
                    if not vec:
                        vec = generate_random_vector(col.config.dimension, normalized=True)
                    item = VectorItem(
                        id=doc_id,
                        vector=vec,
                        document=doc.get("document") or doc.get("text"),
                        metadata=doc.get("metadata") or {},
                    )
                    col.upsert(item)
                    inserted_ids.append(doc_id)

                self._send_json({"status": "inserted", "count": len(inserted_ids), "ids": inserted_ids})
                return

            elif len(parts) == 2 and parts[1] in ("query", "search"):
                # POST /api/collections/<name>/query
                vector = body.get("vector")
                if not vector:
                    self._send_error_json("Missing required field 'vector'", status_code=400)
                    return
                k = _clamp_num(body.get("k") if body.get("k") is not None else body.get("top_k"), int, 10, 1, 1000, "k")
                filter_expr = body.get("filter") or body.get("filter_expr")
                include_vector = bool(body.get("include_vector", False))

                t0 = time.perf_counter()
                results = col.query(
                    query_vector=vector,
                    k=k,
                    filter_expr=filter_expr,
                    include_vector=include_vector,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0

                self._send_json({
                    "results": [r.to_dict() for r in results],
                    "count": len(results),
                    "latency_ms": round(latency_ms, 3),
                })
                return

            elif len(parts) == 2 and parts[1] == "hybrid":
                # POST /api/collections/<name>/hybrid
                query_text = body.get("query_text") or body.get("query") or ""
                query_vec = body.get("query_vector") or body.get("vector")
                if not query_vec:
                    if col.count > 0:
                        query_vec = next(iter(col._items.values())).vector
                    else:
                        query_vec = generate_random_vector(col.config.dimension)

                k = _clamp_num(body.get("k") if body.get("k") is not None else body.get("top_k"), int, 10, 1, 1000, "k")
                alpha = _clamp_num(body.get("alpha", 0.5), float, 0.5, 0.0, 1.0, "alpha")
                fusion_method = str(body.get("fusion_method", "rrf"))
                filter_expr = body.get("filter") or body.get("filter_expr")

                t0 = time.perf_counter()
                hybrid_res = col.hybrid_search(
                    query_vector=query_vec,
                    query_text=query_text,
                    k=k,
                    alpha=alpha,
                    fusion_method=fusion_method,
                    filter_expr=filter_expr,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0

                self._send_json({
                    "results": [r.to_dict() for r in hybrid_res],
                    "count": len(hybrid_res),
                    "latency_ms": round(latency_ms, 3),
                })
                return

            elif len(parts) == 2 and parts[1] == "clusters":
                # POST /api/collections/<name>/clusters
                k = _clamp_num(body.get("k"), int, 3, 1, 128, "k")
                method = str(body.get("method") or "kmeans")
                filter_expr = body.get("filter") or body.get("filter_expr")
                max_iter = _clamp_num(body.get("max_iter"), int, 50, 1, 1000, "max_iter")
                seed = _clamp_num(body.get("seed"), int, 42, -2147483648, 2147483647, "seed")
                with _REGISTRY_LOCK:
                    res = col.cluster(
                        k=k,
                        method=method,
                        filter_expr=filter_expr,
                        max_iter=max_iter,
                        seed=seed,
                    )
                self._send_json(res.to_dict())
                return

        self._send_error_json(f"Unknown POST endpoint: {path}", status_code=404)

    def do_DELETE(self) -> None:
        """Route DELETE requests for collection deletion."""
        if self._deny_non_loopback_host():
            return
        if self._deny_evil_origin():
            return
        parsed_url = urlparse(self.path)
        path = unquote(parsed_url.path)

        if path.startswith("/api/collections/"):
            col_name = path[len("/api/collections/"):].split("/")[0]
            with _REGISTRY_LOCK:
                if col_name in _COLLECTIONS_REGISTRY:
                    del _COLLECTIONS_REGISTRY[col_name]
                    self._send_json({"status": "deleted", "name": col_name})
                    return

            self._send_error_json(f"Collection '{col_name}' not found", status_code=404)
            return

        self._send_error_json(f"Unknown DELETE endpoint: {path}", status_code=404)

    def _run_benchmark(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Execute in-memory synthetic benchmark comparing Flat vs HNSW."""
        num_vecs = _clamp_num(body.get("num_vectors", 300), int, 300, 1, 2000, "num_vectors")
        dim = _clamp_num(body.get("dimension", 32), int, 32, 1, 2048, "dimension")
        queries_count = _clamp_num(body.get("queries_count", 30), int, 30, 1, 200, "queries_count")
        k = _clamp_num(body.get("k", 10), int, 10, 1, 100, "k")
        metric = DistanceMetric.from_str(body.get("metric", "cosine"))

        # Generate vectors
        vectors = [generate_random_vector(dim, seed=i, normalized=True) for i in range(num_vecs)]
        query_vectors = [
            generate_random_vector(dim, seed=1000 + j, normalized=True)
            for j in range(queries_count)
        ]

        # Flat Index build & query
        flat = FlatIndex(dimension=dim, metric=metric)
        flat.add_batch([VectorItem(f"v_{i}", v) for i, v in enumerate(vectors)])

        # HNSW Index build & query
        t_build_start = time.perf_counter()
        hnsw = HNSWIndex(dimension=dim, metric=metric, config=HNSWConfig(m=16, ef_construction=64, ef_search=32), seed=42)
        hnsw.add_batch([VectorItem(f"v_{i}", v) for i, v in enumerate(vectors)])
        build_time_ms = (time.perf_counter() - t_build_start) * 1000.0

        # Benchmark Flat queries
        flat_latencies = []
        flat_ground_truth = []
        for q in query_vectors:
            t0 = time.perf_counter()
            res = flat.search(q, k=k)
            flat_latencies.append((time.perf_counter() - t0) * 1000.0)
            flat_ground_truth.append({r.id for r in res})

        # Benchmark HNSW queries
        hnsw_latencies = []
        hnsw_matches = 0
        total_k = queries_count * k

        for idx, q in enumerate(query_vectors):
            t0 = time.perf_counter()
            res = hnsw.search(q, k=k)
            hnsw_latencies.append((time.perf_counter() - t0) * 1000.0)
            hnsw_ids = {r.id for r in res}
            overlap = len(hnsw_ids & flat_ground_truth[idx])
            hnsw_matches += overlap

        recall = hnsw_matches / max(total_k, 1)
        flat_avg_lat = sum(flat_latencies) / len(flat_latencies)
        hnsw_avg_lat = sum(hnsw_latencies) / len(hnsw_latencies)

        hnsw_latencies.sort()
        p50 = hnsw_latencies[int(len(hnsw_latencies) * 0.50)]
        p95 = hnsw_latencies[int(len(hnsw_latencies) * 0.95)]

        hnsw_qps = (1000.0 / hnsw_avg_lat) if hnsw_avg_lat > 0 else 0
        flat_qps = (1000.0 / flat_avg_lat) if flat_avg_lat > 0 else 0
        speedup = flat_avg_lat / max(hnsw_avg_lat, 1e-6)

        return {
            "num_vectors": num_vecs,
            "dimension": dim,
            "queries_count": queries_count,
            "k": k,
            "build_time_ms": round(build_time_ms, 2),
            "hnsw_avg_latency_ms": round(hnsw_avg_lat, 3),
            "hnsw_p50_ms": round(p50, 3),
            "hnsw_p95_ms": round(p95, 3),
            "flat_avg_latency_ms": round(flat_avg_lat, 3),
            "hnsw_qps": round(hnsw_qps, 1),
            "flat_qps": round(flat_qps, 1),
            "recall_at_k": round(recall, 4),
            "speedup_factor": round(speedup, 2),
        }

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress noisy default request logging during automated tests."""
        if os.environ.get("VECTOR_DEBUG_HTTP") == "1":
            super().log_message(format, *args)


def start_ui_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    collections: Optional[Dict[str, VectorCollection]] = None,
    background: bool = False,
) -> ThreadingHTTPServer:
    """Start ThreadingHTTPServer serving Vector Studio and REST API."""
    if collections:
        with _REGISTRY_LOCK:
            _COLLECTIONS_REGISTRY.update(collections)

    server = ThreadingHTTPServer((host, port), StudioRequestHandler)
    if background:
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
    return server


def run_ui_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run UI server in foreground."""
    server = start_ui_server(host=host, port=port, background=False)
    print(f"🚀 Vector Studio UI running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Vector Studio UI server...")
    finally:
        server.server_close()


def main() -> None:
    """CLI entry point for running UI server."""
    parser = argparse.ArgumentParser(description="Vector Studio UI Server")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1; use 0.0.0.0 only on trusted networks)")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    args = parser.parse_args()
    run_ui_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
