"""Run an isolated, real HTTP microservice failure lab.

Start: python live_demo/run.py
Open:  http://127.0.0.1:8870

Gateway -> Catalog + Checkout -> Inventory. Each service is a separate Python
process and HTTP server. The dashboard generates traffic and diagnoses local
service failures from counters; it does not claim to run the RCAEval ANN model.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOST = "127.0.0.1"
PORTS = {"dashboard": 8870, "gateway": 8871, "checkout": 8872, "inventory": 8873, "catalog": 8874}
SERVICES = ("gateway", "catalog", "checkout", "inventory")
BASE = Path(__file__).resolve().parent


def request(service: str, path: str = "/work", payload: dict | None = None, timeout: float = 2.0) -> tuple[int, dict]:
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        f"http://{HOST}:{PORTS[service]}{path}", body,
        {"Content-Type": "application/json"} if body is not None else {},
        method="POST" if body is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.load(exc)
        except (ValueError, OSError):
            return exc.code, {"error": "upstream response invalid"}
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        return 503, {"error": type(exc).__name__}


class ServiceState:
    def __init__(self, name: str):
        self.name = name
        self.lock = threading.Lock()
        self.mode = "healthy"
        self.requests = 0
        self.failures = 0
        self.local_issues = 0
        self.upstream_failures = 0
        self.latency_total_ms = 0.0

    def count(self, status: int, latency_ms: float, local: bool = False, upstream: bool = False) -> None:
        with self.lock:
            self.requests += 1
            self.failures += status >= 500
            self.local_issues += local
            self.upstream_failures += upstream
            self.latency_total_ms += latency_ms

    def metrics(self) -> dict:
        with self.lock:
            return {"service": self.name, "requests": self.requests, "failures": self.failures,
                    "local_issues": self.local_issues, "upstream_failures": self.upstream_failures,
                    "latency_total_ms": round(self.latency_total_ms, 2)}


def send_json(handler: BaseHTTPRequestHandler, status: int, value: dict) -> None:
    body = json.dumps(value).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


def service_handler(state: ServiceState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/health":
                return send_json(self, 200, {"service": state.name, "ready": True})
            if self.path == "/metrics":
                return send_json(self, 200, state.metrics())
            if self.path != "/work":
                return send_json(self, 404, {"error": "not found"})
            start = time.monotonic()
            status, result, local, upstream = 200, {}, False, False
            if state.name == "inventory":
                with state.lock:
                    mode = state.mode
                if mode == "outage":
                    status, result, local = 503, {"error": "inventory unavailable"}, True
                else:
                    if mode == "slow":
                        time.sleep(0.65)
                        local = True
                    result = {"stock": 8, "item": "demo-book"}
            elif state.name == "catalog":
                result = {"item": "demo-book", "price": 299}
            elif state.name == "checkout":
                code, stock = request("inventory")
                if code >= 500:
                    status, result, upstream = 502, {"error": "inventory dependency failed"}, True
                else:
                    result = {"checkout": "ready", "stock": stock.get("stock")}
            elif state.name == "gateway":
                catalog_code, _ = request("catalog")
                checkout_code, _ = request("checkout")
                if catalog_code >= 500 or checkout_code >= 500:
                    status, result, upstream = 502, {"error": "request failed downstream"}, True
                else:
                    result = {"order": "ready"}
            elapsed = (time.monotonic() - start) * 1000
            state.count(status, elapsed, local=local, upstream=upstream)
            send_json(self, status, result)

        def do_POST(self) -> None:
            if state.name != "inventory" or self.path != "/admin/fault":
                return send_json(self, 404, {"error": "not found"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            except (ValueError, TypeError):
                return send_json(self, 400, {"error": "invalid JSON"})
            mode = body.get("mode")
            if mode not in ("healthy", "outage", "slow"):
                return send_json(self, 400, {"error": "mode must be healthy, outage or slow"})
            with state.lock:
                state.mode = mode
            send_json(self, 200, {"mode": mode})

    return Handler


class Lab:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = True
        self.fault = "healthy"
        self.events = deque(maxlen=30)
        self.history = deque(maxlen=90)
        self.previous = {}
        self.tick = 0
        self.detected_at = None
        self.injected_at = None
        self.recovered_at = None
        self.traffic_total = 0
        self.traffic_failed = 0
        self.children: list[subprocess.Popen] = []

    def add_event(self, message: str) -> None:
        with self.lock:
            self.events.appendleft({"time": time.strftime("%H:%M:%S"), "message": message})

    def start_services(self) -> None:
        for name in SERVICES:
            self.children.append(subprocess.Popen([sys.executable, str(BASE / "run.py"), "--service", name],
                                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        for _ in range(60):
            if all(request(name, "/health", timeout=0.2)[0] == 200 for name in SERVICES):
                break
            if any(child.poll() is not None for child in self.children):
                raise RuntimeError("a service exited during startup; check whether ports 8871–8874 are free")
            time.sleep(0.1)
        else:
            raise RuntimeError("microservices did not become ready")
        self.add_event("Four independent HTTP services started")
        threading.Thread(target=self.traffic_loop, daemon=True).start()
        threading.Thread(target=self.sample_loop, daemon=True).start()

    def traffic_loop(self) -> None:
        while self.running:
            code, _ = request("gateway")
            with self.lock:
                self.traffic_total += 1
                self.traffic_failed += code >= 500
            time.sleep(0.4)

    def sample_loop(self) -> None:
        while self.running:
            samples = {}
            for name in SERVICES:
                code, values = request(name, "/metrics", timeout=0.4)
                if code != 200:
                    continue
                previous = self.previous.get(name, values)
                delta = {key: max(0, values[key] - previous[key]) for key in
                         ("requests", "failures", "local_issues", "upstream_failures", "latency_total_ms")}
                delta["avg_ms"] = round(delta["latency_total_ms"] / max(delta["requests"], 1))
                samples[name] = delta
                self.previous[name] = values
            with self.lock:
                self.tick += 1
                self.history.append({"tick": self.tick, "services": samples})
                recent = list(self.history)[-4:]
                local = {name: sum(point["services"].get(name, {}).get("local_issues", 0) for point in recent)
                         for name in SERVICES}
                roots = [name for name, count in local.items() if count >= 2]
                active_injection = self.injected_at is not None and (
                    self.recovered_at is None or self.injected_at > self.recovered_at)
                if roots and self.detected_at is None and active_injection:
                    self.detected_at = time.monotonic()
                    self.events.appendleft({"time": time.strftime("%H:%M:%S"),
                                            "message": f"Telemetry flagged {roots[0]} as likely origin"})
            time.sleep(1)

    def set_fault(self, mode: str) -> dict:
        code, response = request("inventory", "/admin/fault", {"mode": mode})
        if code != 200:
            raise RuntimeError(response.get("error", "fault control failed"))
        with self.lock:
            self.fault = mode
            self.detected_at = None
            if mode == "healthy":
                self.recovered_at = time.monotonic()
                message = "Inventory recovered; traffic remains active"
            else:
                self.injected_at = time.monotonic()
                message = f"Operator injected inventory {mode}"
            self.events.appendleft({"time": time.strftime("%H:%M:%S"), "message": message})
        return {"mode": mode}

    def state(self) -> dict:
        with self.lock:
            history = list(self.history)
            recent = history[-4:]
            local = {name: sum(point["services"].get(name, {}).get("local_issues", 0) for point in recent)
                     for name in SERVICES}
            affected = {name: sum(point["services"].get(name, {}).get("failures", 0) for point in recent)
                        for name in SERVICES}
            root = max(local, key=local.get) if local and max(local.values()) >= 2 else None
            return {"fault_mode": self.fault, "root": root, "local_issues": local,
                    "affected": affected, "history": history, "events": list(self.events),
                    "traffic_total": self.traffic_total, "traffic_failed": self.traffic_failed,
                    "detection_delay_s": round(self.detected_at - self.injected_at, 1)
                    if self.fault != "healthy" and self.detected_at and self.injected_at
                    and self.detected_at >= self.injected_at else None,
                    "method": "Live telemetry rule: recent local service issues, not injected fault labels or ANN inference"}

    def stop(self) -> None:
        self.running = False
        for child in self.children:
            child.terminate()
        for child in self.children:
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()


def dashboard_handler(lab: Lab):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/api/state":
                return send_json(self, 200, lab.state())
            if self.path == "/":
                body = (BASE / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                return self.wfile.write(body)
            send_json(self, 404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/api/fault":
                return send_json(self, 404, {"error": "not found"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                mode = body["mode"]
                if mode not in ("healthy", "outage", "slow"):
                    raise ValueError("invalid fault mode")
                result = lab.set_fault(mode)
            except (KeyError, ValueError, TypeError, RuntimeError) as exc:
                return send_json(self, 400, {"error": str(exc)})
            send_json(self, 200, result)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service", choices=SERVICES)
    args = parser.parse_args()
    if args.service:
        state = ServiceState(args.service)
        ThreadingHTTPServer((HOST, PORTS[args.service]), service_handler(state)).serve_forever()
        return
    lab = Lab()
    try:
        lab.start_services()
        server = ThreadingHTTPServer((HOST, PORTS["dashboard"]), dashboard_handler(lab))
        print(f"Live microservice lab: http://{HOST}:{PORTS['dashboard']}", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        lab.stop()


if __name__ == "__main__":
    main()
