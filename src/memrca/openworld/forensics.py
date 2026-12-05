"""Log and trace evidence for one incident, for the console's evidence cards.

Compares a normal window before the fault injection with the window after it, per service:
log volume and error-like lines, span latency (p95) and error spans. Only data up to
``until_s`` seconds after injection is used, so a live replay never shows the future.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from memrca.data.loader import load_logs, load_traces

ERROR_RE = r"(?i)error|exception|fail|timeout|refused|unavailable|panic|fatal|denied|unhealthy"
NORMAL_S = 300


def norm_service(name: str) -> str:
    """Logs, traces and metrics spell service names differently (frontend vs frontendservice)."""
    s = str(name).lower()
    s = re.sub(r"^ts-", "", s)
    s = re.sub(r"-?service$", "", s)
    return s.replace("-", "")


def _inject_time(raw: Path, case: str) -> int:
    return int((raw / case / "inject_time.txt").read_text().strip())


def _logs(raw: Path, case: str, t0: int, until_s: int) -> dict | None:
    logs = load_logs(raw, case)
    if logs is None or logs.empty:
        return None
    ts = pd.to_numeric(logs["timestamp"], errors="coerce")
    logs = logs.assign(t=ts - t0)
    logs = logs[(logs["t"] >= -NORMAL_S) & (logs["t"] <= until_s)]
    if logs.empty:
        return None
    msg = logs["message"].astype(str)
    logs = logs.assign(err=msg.str.contains(ERROR_RE, regex=True, na=False), msg=msg)
    before, after = logs[logs["t"] < 0], logs[logs["t"] >= 0]
    span_b, span_a = float(NORMAL_S), float(max(until_s, 1))
    rows = []
    for service in sorted(logs["container_name"].astype(str).unique()):
        b, a = before[before["container_name"] == service], after[after["container_name"] == service]
        first = a.loc[a["err"], "t"]
        rows.append({
            "service": service, "norm": norm_service(service),
            "rate_before": round(len(b) / span_b, 3), "rate_after": round(len(a) / span_a, 3),
            "errors_before": int(b["err"].sum()), "errors_after": int(a["err"].sum()),
            "err_rate_before": round(int(b["err"].sum()) / span_b, 4), "err_rate_after": round(int(a["err"].sum()) / span_a, 4),
            "first_error_s": int(first.min()) if len(first) else None,
        })
    errs = after[after["err"]]
    samples = []
    if not errs.empty:
        key = errs["msg"].str.replace(r"[0-9a-f]{8,}", "<id>", regex=True).str.replace(r"\d+", "#", regex=True).str.slice(0, 180)
        grouped = errs.assign(key=key).groupby(["container_name", "key"]).agg(count=("t", "size"), first_s=("t", "min"),
                                                                               example=("msg", "first"))
        for (service, _), r in grouped.sort_values("count", ascending=False).head(12).iterrows():
            samples.append({"service": str(service), "norm": norm_service(service), "message": str(r["example"])[:220],
                            "count": int(r["count"]), "first_s": int(r["first_s"])})
    return {"services": rows, "samples": samples}


def _p95(x: pd.Series) -> float | None:
    return round(float(np.percentile(x, 95)) / 1000.0, 2) if len(x) else None  # µs -> ms


def _traces(raw: Path, case: str, t0: int, until_s: int) -> dict | None:
    tr = load_traces(raw, case)
    if tr is None or tr.empty:
        return None
    t = pd.to_numeric(tr["startTimeMillis"], errors="coerce") / 1000.0 - t0
    tr = tr.assign(t=t)
    tr = tr[(tr["t"] >= -NORMAL_S) & (tr["t"] <= until_s)]
    if tr.empty:
        return None
    status = pd.to_numeric(tr.get("statusCode", 0), errors="coerce").fillna(0)
    tr = tr.assign(err=status != 0, duration=pd.to_numeric(tr["duration"], errors="coerce").fillna(0))
    before, after = tr[tr["t"] < 0], tr[tr["t"] >= 0]
    span_b, span_a = float(NORMAL_S), float(max(until_s, 1))
    rows = []
    for service in sorted(tr["serviceName"].astype(str).unique()):
        b, a = before[before["serviceName"] == service], after[after["serviceName"] == service]
        first = a.loc[a["err"], "t"]
        rows.append({
            "service": service, "norm": norm_service(service),
            "rate_before": round(len(b) / span_b, 2), "rate_after": round(len(a) / span_a, 2),
            "p95_before_ms": _p95(b["duration"]), "p95_after_ms": _p95(a["duration"]),
            "err_before": round(float(b["err"].mean()), 4) if len(b) else None,
            "err_after": round(float(a["err"].mean()), 4) if len(a) else None,
            "first_error_s": int(first.min()) if len(first) else None,
        })
    ops = []
    for (service, op), a in after.groupby(["serviceName", "operationName"]):
        if len(a) < 5 or "opentelemetry" in str(op).lower():  # skip the tracer's own export calls
            continue
        b = before[(before["serviceName"] == service) & (before["operationName"] == op)]
        p_b, p_a = _p95(b["duration"]), _p95(a["duration"])
        ops.append({"service": str(service), "norm": norm_service(service), "operation": str(op)[:120],
                    "p95_before_ms": p_b, "p95_after_ms": p_a, "err_after": round(float(a["err"].mean()), 4),
                    "count_after": int(len(a)),
                    "ratio": round(p_a / p_b, 2) if p_a and p_b else None})
    ops.sort(key=lambda o: -((o["ratio"] or 0) + 10 * o["err_after"]))
    return {"services": rows, "operations": ops[:12]}


@lru_cache(maxsize=32)
def _cached(raw: str, case: str, until_s: int) -> dict:
    path = Path(raw)
    t0 = _inject_time(path, case)
    return {"until_s": until_s, "normal_s": NORMAL_S,
            "logs": _logs(path, case, t0, until_s), "traces": _traces(path, case, t0, until_s)}


def incident_forensics(raw: Path, case: str, until_s: float) -> dict:
    """Per-service log and trace changes after injection, up to ``until_s`` seconds (rounded to 10 s)."""
    until = int(max(10, min(600, round(float(until_s) / 10) * 10)))
    return _cached(str(raw), case, until)
