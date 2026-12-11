"""Loopback + traversal + input-clamp guards for the Vector Studio server.

Live-server tests on an ephemeral port (never :8121): Host allowlisting,
trusted-origin CORS echo, 1 MiB body caps, malformed-input 400s, static
traversal rejection, generation-parameter clamps, and neutral banners.
"""
import http.client
import json
import threading
import unittest

from vector_search_engine import ui_server as US

GUARD_PORT = 0


def _raw(method, target, host="127.0.0.1", origin=None, body=None, timeout=10.0):
    conn = http.client.HTTPConnection("127.0.0.1", GUARD_PORT, timeout=timeout)
    hdrs = {"Host": host}
    if origin is not None:
        hdrs["Origin"] = origin
    data = None
    if body is not None:
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        hdrs["Content-Type"] = "application/json"
        hdrs["Content-Length"] = str(len(data))
    try:
        conn.request(method, target, body=data, headers=hdrs)
        resp = conn.getresponse()
        payload = resp.read()
        headers = dict(resp.getheaders())
        status = resp.status
    except (BrokenPipeError, ConnectionResetError, http.client.HTTPException, OSError):
        status, payload, headers = "TRANSPORT-REFUSED", b"", {}
    conn.close()
    return status, headers, payload


class TestVectorHelpers(unittest.TestCase):
    def test_trusted_hosts(self):
        self.assertTrue(US._is_trusted_host("127.0.0.1:18235"))
        self.assertTrue(US._is_trusted_host("localhost"))
        self.assertTrue(US._is_trusted_host("[::1]:18235"))
        self.assertFalse(US._is_trusted_host("evil.example"))
        self.assertFalse(US._is_trusted_host("8.8.8.8"))
        self.assertFalse(US._is_trusted_host(""))
        self.assertFalse(US._is_trusted_host(None))

    def test_safe_rel(self):
        self.assertEqual(US._safe_rel("/index.html"), "index.html")
        self.assertEqual(US._safe_rel("/"), "")
        self.assertEqual(US._safe_rel("/../../etc/passwd"), "")
        self.assertEqual(US._safe_rel("/%2e%2e/%2e%2e/etc/passwd"), "")
        self.assertEqual(US._safe_rel("/C:/Windows/win.ini"), "")

    def test_sanitize_col_name(self):
        self.assertEqual(US._sanitize_col_name("test_ui_col"), "test_ui_col")
        with self.assertRaises(US._BadInput):
            US._sanitize_col_name("../../etc")
        with self.assertRaises(US._BadInput):
            US._sanitize_col_name("")
        with self.assertRaises(US._BadInput):
            US._sanitize_col_name("a" * 65)

    def test_clamp_num(self):
        self.assertEqual(US._clamp_num("5", int, 0, 1, 10, "k"), 5)
        self.assertEqual(US._clamp_num(None, int, 7, 1, 10, "k"), 7)
        self.assertEqual(US._clamp_num(999, int, 0, 1, 10, "k"), 10)
        with self.assertRaises(US._BadInput):
            US._clamp_num("abc", int, 0, 1, 10, "k")


class TestVectorLiveGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global GUARD_PORT
        cls.httpd = US.start_ui_server(host="127.0.0.1", port=0, background=True)
        GUARD_PORT = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_evil_host_403(self):
        status, _, _ = _raw("GET", "/health", host="evil.example")
        self.assertEqual(status, 403)
        status, _, _ = _raw("POST", "/api/collections", host="8.8.8.8", body="{}")
        self.assertEqual(status, 403)

    def test_evil_origin_post_403(self):
        status, _, _ = _raw("POST", "/api/collections", origin="https://evil.example",
                            body=json.dumps({"name": "x", "dimension": 4}))
        self.assertEqual(status, 403)

    def test_evil_origin_delete_403(self):
        status, _, _ = _raw("DELETE", "/api/collections/nope", origin="https://evil.example")
        self.assertEqual(status, 403)

    def test_oversized_body_413(self):
        status, _, _ = _raw("POST", "/api/collections",
                            body='{"name": "x", "dimension": 4, "pad": "' + "y" * 1_100_000 + '"}')
        self.assertIn(status, (413, "TRANSPORT-REFUSED"))

    def test_malformed_and_nondict_400(self):
        status, _, _ = _raw("POST", "/api/collections", body="{nope")
        self.assertEqual(status, 400)
        status, _, _ = _raw("POST", "/api/collections", body="[1,2]")
        self.assertEqual(status, 400)

    def test_bad_collection_name_400(self):
        status, _, _ = _raw("POST", "/api/collections",
                            body=json.dumps({"name": "../../etc", "dimension": 4}))
        self.assertEqual(status, 400)

    def test_bad_numeric_400(self):
        status, _, _ = _raw("POST", "/api/collections",
                            body=json.dumps({"name": "guard_nums", "dimension": "lots"}))
        self.assertEqual(status, 400)
        status, _, _ = _raw("POST", "/api/collections",
                            body=json.dumps({"name": "guard_k_col", "dimension": 4}))
        self.assertEqual(status, 201)
        status, _, _ = _raw("GET", "/api/collections/guard_k_col/clusters?k=lots")
        self.assertEqual(status, 400)

    def test_benchmark_clamped(self):
        status, _, payload = _raw("POST", "/api/benchmark",
                                  body=json.dumps({"num_vectors": 10**9, "dimension": 8,
                                                   "queries_count": 2, "k": 2}),
                                  timeout=120.0)
        self.assertEqual(status, 200)
        data = json.loads(payload.decode())
        self.assertLessEqual(data["num_vectors"], 2000)

    def test_static_traversal_safe(self):
        status, _, payload = _raw("GET", "/../../etc/passwd")
        self.assertIn(status, (403, 404))
        self.assertNotIn(b"root:", payload)
        status, _, payload = _raw("GET", "/%2e%2e/%2e%2e/etc/passwd")
        self.assertIn(status, (403, 404))
        self.assertNotIn(b"root:", payload)

    def test_banner_and_security_headers(self):
        status, headers, _ = _raw("GET", "/api/collections")
        self.assertEqual(status, 200)
        self.assertTrue(headers.get("Server", "").startswith("VectorStudio"))
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "http://127.0.0.1")
        self.assertEqual(headers.get("Vary"), "Origin")
        self.assertIn("nosniff", headers.get("X-Content-Type-Options", ""))
        self.assertIn("frame-ancestors", headers.get("Content-Security-Policy", ""))

    def test_trusted_origin_echoed(self):
        _, headers, _ = _raw("GET", "/health", origin="http://localhost:3000")
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "http://localhost:3000")


if __name__ == "__main__":
    unittest.main()
