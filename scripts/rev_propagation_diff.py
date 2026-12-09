"""Revision: paired bootstrap of the per-incident C-index difference PropagationNet - graph table.

Reads experiments/revision/results/propagation_e2e{,_lr}_rows.csv (forecasts at t0), 5000 draws
over incidents. Output: experiments/revision/results/propagation_e2e_cindex_diff.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rev_propagation_ci import incident_cindex  # noqa: E402


def main() -> None:
    rng = np.random.default_rng(1)
    rows = []
    for suffix in ("", "_lr"):
        r = pd.read_csv(f"experiments/revision/results/propagation_e2e{suffix}_rows.csv")
        r = r[r["start_s"].eq(0)]
        for split, g in r.groupby("split"):
            c = {m: {k: incident_cindex(x) for k, x in gg.groupby("case")} for m, gg in g.groupby("method")}
            cases = sorted(c["PropagationNet"])
            d = np.array([c["PropagationNet"][k] - c["graph table"][k] for k in cases])
            bs = np.array([np.nanmean(d[rng.integers(0, len(d), len(d))]) for _ in range(5000)])
            rows.append({"root": "shift" if suffix == "" else "lr", "split": split, "diff": np.nanmean(d),
                         "lo": np.quantile(bs, .025), "hi": np.quantile(bs, .975), "p_le0": float(np.mean(bs <= 0))})
    df = pd.DataFrame(rows)
    df.to_csv("experiments/revision/results/propagation_e2e_cindex_diff.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
