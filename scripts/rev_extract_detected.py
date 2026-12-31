"""Revision: anchor-error sensitivity and external learning-free localisers for every incident.

The original fingerprints start their 120 s evidence window at the recorded injection time and
use everything before it as the normal reference (oracle timing, as in the RCAEval protocol).
This script re-extracts, for every RCAEval incident (RE1, RE2, RE3), the metric-shift profile
with the window anchored at injection + d for d in OFFSETS, the normal reference ending at the
anchor. A positive d models a late alert (the baseline then contains fault seconds), a negative
d an early one. It also scores two external learning-free root-cause localisers at each anchor:
  BARO     robust scaling (median, IQR) on the normal period; a service's score is the largest
           |scaled value| over its metrics in the evidence window (Pham et al., FSE 2024)
  N-Sigma  the same with mean and standard deviation

Output: experiments/revision/profiles/<suite>_<system>.npz, aligned with the original profiles,
with arrays shift_d<d>, baro_d<d>, nsigma_d<d> (d written as m30, 0, 15, 30, 60).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
from memrca.data.loader import load_case, metric_columns_by_service  # noqa: E402
from memrca.revision.detection import shift_profile_at  # noqa: E402

HORIZON = 120
OFFSETS = [-30, 0, 15, 30, 60]


def tag(d: int) -> str:
    return f"m{-d}" if d < 0 else str(d)


def root_scores(case, services: list[str], anchor: int) -> tuple[np.ndarray, np.ndarray]:
    metrics = case.metrics
    normal = metrics[metrics.index < anchor]
    window = metrics[(metrics.index >= anchor) & (metrics.index < anchor + HORIZON)]
    groups = metric_columns_by_service(metrics.columns)
    baro, nsigma = np.zeros(len(services)), np.zeros(len(services))
    for s, service in enumerate(services):
        columns = groups.get(service, [])
        if not columns or normal.empty or window.empty:
            continue
        base, now = normal[columns].astype(float), window[columns].astype(float)
        med, iqr = base.median(), base.quantile(0.75) - base.quantile(0.25)
        mean, std = base.mean(), base.std()
        iqr = iqr.where(iqr > 1e-9, std).where(lambda v: v > 1e-9, 1.0)
        std = std.where(std > 1e-9, 1.0)
        baro[s] = np.nan_to_num(((now - med).abs() / iqr).max().max(), nan=0.0)
        nsigma[s] = np.nan_to_num(((now - mean).abs() / std).max().max(), nan=0.0)
    return baro, nsigma


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--profiles", default="experiments/open_world/profiles")
    ap.add_argument("--out", default="experiments/revision/profiles")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(args.profiles).glob("re*_*.npz")):
        if (out / path.name).exists():
            print(f"skip {path.name} (exists)", flush=True)
            continue
        p = dict(np.load(path, allow_pickle=False))
        services = [str(s) for s in p["services"]]
        n = len(p["case"])
        arrays = {}
        for d in OFFSETS:
            arrays[f"shift_d{tag(d)}"] = np.full_like(p["shift"], np.nan)
            arrays[f"baro_d{tag(d)}"] = np.zeros((n, len(services)))
            arrays[f"nsigma_d{tag(d)}"] = np.zeros((n, len(services)))
        for i, name in enumerate(p["case"]):
            case = load_case(args.raw, str(name))
            for d in OFFSETS:
                anchor = int(case.inject_time) + d
                arrays[f"shift_d{tag(d)}"][i] = shift_profile_at(case, services, anchor, guard=0)
                arrays[f"baro_d{tag(d)}"][i], arrays[f"nsigma_d{tag(d)}"][i] = root_scores(case, services, anchor)
        np.savez_compressed(out / path.name, **p, **arrays)
        same = np.nanmax(np.abs(np.nan_to_num(arrays["shift_d0"]) - np.nan_to_num(p["shift"])))
        print(f"{path.stem}: {n} incidents; max |d0 - original profile| = {same:.2e}", flush=True)


if __name__ == "__main__":
    main()
