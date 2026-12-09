"""Revision (reviewer issue B7): uncertainty for the localisation comparison.

For every suite and system, at the oracle-timed window (offset 0), the per-incident Hit@1 of the
service-agnostic ranker and of BARO / N-Sigma / largest shift is compared with
  - a bootstrap 95 % interval (incidents resampled, 2000 draws) of each ranker's Hit@1, and
  - an exact two-sided McNemar test of the agnostic ranker against each other ranker, on the
    incidents pooled over the three systems of a suite.
Same rankers and training as scripts/rev_localisation.py.
Output: experiments/revision/results/localisation_stats.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rev_localisation import fit_lr, hits, load, lr_scores, service_features, truth_index  # noqa: E402

RNG = np.random.default_rng(7)


def per_incident(rev: Path) -> pd.DataFrame:
    rows = []
    for system in ("ob", "ss", "tt"):
        re2 = load(rev, "re2", system)
        f2, t2, rep = service_features(re2["shift_d0"]), truth_index(re2), re2["repetition"]
        models = {"dev": fit_lr(f2[rep != 3], t2[rep != 3]), "all": fit_lr(f2, t2)}
        for suite in ("re1", "re2", "re3"):
            p = load(rev, suite, system)
            truth = truth_index(p)
            test = (p["repetition"] == 3) if suite == "re2" else np.ones(len(truth), bool)
            scores = {"BARO": p["baro_d0"], "N-Sigma": p["nsigma_d0"],
                      "largest shift": np.nan_to_num(np.abs(p["shift_d0"]), nan=0.0).max(axis=2),
                      "agnostic LR": lr_scores(models["dev" if suite == "re2" else "all"], service_features(p["shift_d0"]))}
            keep = test & (truth >= 0)
            for name, sc in scores.items():
                h1, _ = hits(sc[keep], truth[keep])
                for case, h in zip(p["case"][keep], h1):
                    rows.append({"suite": suite.upper(), "system": system, "case": str(case), "ranker": name, "hit": h})
    return pd.DataFrame(rows)


def main() -> None:
    d = per_incident(Path("experiments/revision/profiles"))
    out = []
    for (suite, system), g in pd.concat([d, d.assign(system="all")]).groupby(["suite", "system"]):
        wide = g.pivot_table(index="case", columns="ranker", values="hit")
        for r in wide.columns:
            v = wide[r].to_numpy()
            boot = [v[RNG.integers(0, len(v), len(v))].mean() for _ in range(2000)]
            row = {"suite": suite, "system": system, "ranker": r, "incidents": len(v), "hit_at_1": v.mean(),
                   "ci_low": np.quantile(boot, 0.025), "ci_high": np.quantile(boot, 0.975)}
            if r != "agnostic LR":
                a, b = wide["agnostic LR"].to_numpy(), v
                only_lr, only_other = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
                n = only_lr + only_other
                row.update({"lr_only": only_lr, "other_only": only_other,
                            "mcnemar_p_vs_lr": binomtest(only_lr, n, 0.5).pvalue if n else 1.0})
            out.append(row)
    df = pd.DataFrame(out)
    df.to_csv("experiments/revision/results/localisation_stats.csv", index=False)
    pd.set_option("display.width", 220)
    print(df[df["system"].eq("all")].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
