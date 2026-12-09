"""Revision: bootstrap 95 % intervals for the end-to-end PropagationNet results (fast version).

Reads the per-service rows written by scripts/rev_propagation_e2e.py and resamples incidents
(2000 draws). The C-index of every incident is computed once with exactly the definition of
train_propagation.summarise (pairs: a hit, b not hit or hit later; ties count 1/2; mean over
incidents); the pooled AUROC is recomputed on the resampled rows.
Outputs: experiments/revision/results/propagation_e2e{,_lr}_ci.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

R = Path("experiments/revision/results")
RNG = np.random.default_rng(2026)
B = 2000


def incident_cindex(inc: pd.DataFrame) -> float:
    hit = inc["hit"].to_numpy(bool)
    p = inc["p_hit"].to_numpy(float)
    delay = inc["true_delay"].to_numpy(float)
    conc = tot = 0.0
    for a in np.where(hit)[0]:
        later = (~hit) | (delay > delay[a])
        tot += later.sum()
        conc += (p[a] > p[later]).sum() + 0.5 * (p[a] == p[later]).sum()
    return conc / tot if tot else np.nan


def main() -> None:
    for suffix in ("", "_lr"):
        path = R / f"propagation_e2e{suffix}_rows.csv"
        if not path.exists():
            continue
        rows = pd.read_csv(path)
        rows = rows[rows["start_s"].eq(0)]
        out = []
        for (split, method), g in rows.groupby(["split", "method"]):
            cases = g["case"].unique()
            parts = {c: x for c, x in g.groupby("case")}
            cidx = np.array([incident_cindex(parts[c]) for c in cases])
            y = [parts[c]["hit"].to_numpy(bool) for c in cases]
            s = [parts[c]["p_hit"].to_numpy(float) for c in cases]
            auc, cc = [], []
            for _ in range(B):
                pick = RNG.integers(0, len(cases), len(cases))
                yy, ss = np.concatenate([y[i] for i in pick]), np.concatenate([s[i] for i in pick])
                auc.append(roc_auc_score(yy, ss) if 0 < yy.sum() < len(yy) else np.nan)
                cc.append(np.nanmean(cidx[pick]))
            out.append({"split": split, "method": method, "incidents": len(cases),
                        "c_index": np.nanmean(cidx),
                        "auroc_ci_low": np.nanquantile(auc, .025), "auroc_ci_high": np.nanquantile(auc, .975),
                        "c_index_ci_low": np.nanquantile(cc, .025), "c_index_ci_high": np.nanquantile(cc, .975)})
        df = pd.DataFrame(out)
        df.to_csv(R / f"propagation_e2e{suffix}_ci.csv", index=False)
        print(suffix or "shift"); print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
