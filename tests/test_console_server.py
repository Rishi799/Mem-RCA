"""The console's HTTP layer: every bad request gets a JSON error, never a dropped connection."""
from __future__ import annotations

import http.client
import json
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from serve_console import Catalogue, make_handler  # noqa: E402


class StubSession:
    position, stream = 0, [0]

    def state(self) -> dict:
        return {"position": self.position}

    def enrol(self, candidate: int, name: str) -> dict:
        next(c for c in () if c == candidate)
        return self.state()


class StubCatalogue:
    forecaster = None

    def session(self, scenario: str, threshold: str) -> StubSession:
        return {"known": StubSession()}[scenario]


class BadRequestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(StubCatalogue()))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def post(self, path: str, raw: bytes) -> tuple[int, dict]:
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        try:
            connection.request("POST", path, raw)
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def test_unreadable_bodies_are_rejected(self) -> None:
        for raw in (b"{oops", b"[1]", b"null", b"\xff\xfe"):
            status, body = self.post("/api/session", raw)
            self.assertEqual(status, 400, raw)
            self.assertTrue(body["error"])

    def test_wrong_values_are_rejected_and_the_session_survives(self) -> None:
        for raw in (b"{}", b'{"scenario": "nope"}', b'{"scenario": []}'):
            self.assertEqual(self.post("/api/session", raw)[0], 400, raw)
        self.assertEqual(self.post("/api/session", b'{"scenario": "known"}')[0], 200)
        for raw in (b"{}", b'{"candidate": null}', b'{"candidate": 9}', b'{"candidate": "x"}'):
            status, body = self.post("/api/enrol", raw)
            self.assertEqual(status, 400, raw)
            self.assertTrue(body["error"])
        self.assertEqual(self.post("/api/session", b'{"scenario": "known"}')[0], 200)


class PackagedEvidenceTests(unittest.TestCase):
    def test_archived_figures_remain_visible_without_experiment_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evidence = Catalogue(root, root).evidence()
        self.assertTrue(evidence["archive_only"])
        self.assertTrue(any(r["role"] == "E2 global_max" for r in evidence["re2_memrca"]))
        self.assertTrue(any(r["system"] == "tt" for r in evidence["propagation_re3"]))

    def test_empty_checkout_opens_benchmarks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Catalogue(root, root)))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
                connection.request("GET", "/")
                response = connection.getresponse()
                self.assertEqual(response.status, 302)
                self.assertEqual(response.getheader("Location"), "/?view=evidence")
                connection.close()
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
