"""The console's HTTP layer: every bad request gets a JSON error, never a dropped connection."""
from __future__ import annotations

import http.client
import json
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from serve_console import make_handler  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
