"""Revision: online alert rule with an expanding baseline, tuned on RE2 only.

Every ``STEP_S`` seconds (from ``REFERENCE_S`` after the recording starts) the robust baseline of
every metric is refit on all data older than ``LAG_S`` seconds, and the next block of seconds is
scored against it: per service, the largest log10(1 + |robust z|) over its metrics, smoothed by a
5 s trailing median; a service is "above" when that exceeds the largest value it reached inside
its own baseline plus a margin. The alert fires when at least ``k`` services are above for
``persistence`` consecutive seconds. The injection time is never used.

Selection rule (fixed before RE1/RE3 are touched): false-alarm rate <= 5 % on RE2, then the most
incidents alerted within 120 s of the injection, then the smaller median delay.
"""
from __future__ import annotations

import argparse
import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
from memrca.data.loader import load_case, load_index, metric_columns_by_service  # noqa: E402

REFERENCE_S, STEP_S, LAG_S, SMOOTH = 240, 30, 30, 5


def service_excess(case) -> tuple[np.ndarray, int]:
    """(seconds, services) trace minus the service's own baseline maximum, block by block."""
    metrics = case.metrics.sort_index()
    start = int(metrics.index.min())
    groups = [cols for cols in metric_columns_by_service(metrics.columns).values()]
    x = metrics.to_numpy(dtype=float)
    col = {c: i for i, c in enumerate(metrics.columns)}
    idx = [[col[c] for c in cols] for cols in groups]
    n = len(x)
    excess = np.full((n, len(groups)), -np.inf)
    for block in range(REFERENCE_S, n, STEP_S):
        base = x[: max(block - LAG_S, 60)]
        q25, q50, q75 = np.nanpercentile(base, [25, 50, 75], axis=0)
        scale = (q75 - q25) / 1.349
        std = np.nanstd(base, axis=0)
        scale = np.where(scale > 1e-9, scale, std)
        scale = np.where(scale > 1e-9, scale, np.maximum(np.abs(q50) * 0.01, 1e-6))
        seg = x[: min(block + STEP_S, n)]
        z = np.log10(1.0 + np.clip(np.abs((seg - q50) / scale), 0, 1e4))
        for j, cols in enumerate(idx):
            tr = pd.Series(np.nan_to_num(np.nanmax(z[:, cols], axis=1), nan=0.0)).rolling(SMOOTH, min_periods=1).median().to_numpy()
            ref_max = tr[: max(block - LAG_S, 60)].max()
            excess[block: block + STEP_S, j] = tr[block: block + STEP_S] - ref_max
    return excess, int(case.inject_time) - start


def alert_index(excess, margin, persistence, k):
    count = (excess >= margin).sum(axis=1) >= k
    run = 0
    for t in range(REFERENCE_S, len(count)):
        run = run + 1 if count[t] else 0
        if run == persistence:
            return t - persistence + 1
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="experiments/revision")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "re2_excess.pkl"
    if cache.exists():
        data = pickle.loads(cache.read_bytes())
    else:
        index = load_index(args.raw)
        data = {c: service_excess(load_case(args.raw, c)) for c in index[index["suite"].eq("RE2")]["case"]}
        cache.write_bytes(pickle.dumps(data))
    rows = []
    for margin, persistence, k in itertools.product((0.2, 0.3, 0.5, 0.8, 1.2), (5, 10, 20), (1, 2, 3, 5)):
        o = []
        for excess, inject in data.values():
            a = alert_index(excess, margin, persistence, k)
            o.append(np.nan if a is None else a - inject)
        o = np.array(o, dtype=float)
        rows.append({"margin": margin, "persistence": persistence, "min_services": k,
                     "false_alarm": float(np.mean(o < 0)), "missed": float(np.mean(np.isnan(o))),
                     "within_120s": float(np.mean((o >= 0) & (o < 120))),
                     "median_delay_s": float(np.nanmedian(np.where(o >= 0, o, np.nan)))})
    df = pd.DataFrame(rows)
    df.to_csv(out / "detector2_tuning_re2.csv", index=False)
    ok = df[df["false_alarm"] <= 0.05].sort_values(["within_120s", "median_delay_s"], ascending=[False, True])
    best = (ok if len(ok) else df.sort_values("false_alarm")).iloc[0].to_dict()
    (out / "detector2_rule.json").write_text(json.dumps(best, indent=2))
    pd.set_option("display.width", 200)
    print(df.sort_values(["false_alarm", "within_120s"], ascending=[True, False]).head(12).round(3).to_string(index=False))
    print(ok.head(8).round(3).to_string(index=False))
    print("chosen:", best)


if __name__ == "__main__":
    main()
