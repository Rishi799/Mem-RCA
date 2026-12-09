"""Revision: choose the non-oracle alert rule on RE2 only (development), then freeze it.

Per-service anomaly traces are computed against a reference window at the start of each
recording (no injection time). Rules vary the margin above the reference maximum, the
persistence and how many services must be above threshold at the same time. Criterion,
fixed before looking at RE1/RE3: among rules whose false-alarm rate (alert before the
injection) is at most 5 %, the highest share of incidents alerted within 120 s of the
injection; ties go to the smaller median delay.

    python scripts/rev_tune_detector.py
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
from memrca.revision.detection import CLIP_Z, REFERENCE_S, _robust  # noqa: E402


def traces(case, smooth: int = 5) -> tuple[np.ndarray, np.ndarray, int]:
    """(seconds, services) smoothed traces, per-service reference maxima, injection index."""
    metrics = case.metrics.sort_index()
    start = int(metrics.index.min())
    reference = metrics[metrics.index < start + REFERENCE_S]
    cols = []
    for columns in metric_columns_by_service(metrics.columns).values():
        base = reference[columns].astype(float)
        if len(base.dropna(how="all")) < 30:
            continue
        q50, scale = _robust(base)
        z = ((metrics[columns].astype(float) - q50) / scale).clip(-CLIP_Z, CLIP_Z)
        cols.append(np.log10(1.0 + z.abs()).max(axis=1, skipna=True).rolling(smooth, min_periods=1).median().to_numpy())
    tr = np.nan_to_num(np.column_stack(cols), nan=0.0)
    ref = tr[: REFERENCE_S].max(axis=0)
    inject = int(case.inject_time) - start
    return tr, ref, inject


def alert_index(tr, ref, margin, floor, persistence, k) -> int | None:
    above = (tr >= np.maximum(ref + margin, floor)[None, :]).astype(int)
    count = above.sum(axis=1) >= k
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
    cache = out / "re2_traces.pkl"
    if cache.exists():
        data = pickle.loads(cache.read_bytes())
    else:
        index = load_index(args.raw)
        cases = index[index["suite"].eq("RE2")]["case"].tolist()
        data = {c: traces(load_case(args.raw, c)) for c in cases}
        cache.write_bytes(pickle.dumps(data))
    rows = []
    for margin, floor, persistence, k in itertools.product((0.3, 0.5, 0.8, 1.2), (0.8, 1.2), (5, 10, 20), (1, 2, 3)):
        offsets = []
        for tr, ref, inject in data.values():
            a = alert_index(tr, ref, margin, floor, persistence, k)
            offsets.append(np.nan if a is None else a - inject)
        o = np.array(offsets, dtype=float)
        rows.append({"margin": margin, "floor": floor, "persistence": persistence, "min_services": k,
                     "false_alarm": float(np.mean(o < 0)), "missed": float(np.mean(np.isnan(o))),
                     "within_120s": float(np.mean((o >= 0) & (o < 120))),
                     "median_delay_s": float(np.nanmedian(np.where(o >= 0, o, np.nan)))})
    df = pd.DataFrame(rows)
    df.to_csv(out / "detector_tuning_re2.csv", index=False)
    ok = df[df["false_alarm"] <= 0.05].sort_values(["within_120s", "median_delay_s"], ascending=[False, True])
    best = (ok if len(ok) else df.sort_values("false_alarm")).iloc[0].to_dict()
    (out / "detector_rule.json").write_text(json.dumps(best, indent=2))
    pd.set_option("display.width", 200)
    print(df.sort_values(["false_alarm", "within_120s"], ascending=[True, False]).head(15).round(3).to_string(index=False))
    print("chosen:", best)


if __name__ == "__main__":
    main()
