"""Root-row fingerprints anchored on the service-agnostic ranker (exploratory accuracy experiment).

The ablation showed that the predicted root's own profile row carries most of the novelty signal,
and the agnostic ranker finds far more true roots than the protocol's localisers. This script tests
whether combining the two improves the open-world decision.

Variants (view and score chosen per system by the pseudo-open-set check on train/validation only;
test incidents are never used to choose anything):
  original              protocol candidates: anchor / global max / hybrid on the protocol root
  root row (agnostic)   the agnostic root's profile row only
  root row + g.max      [agnostic root row || global max]
  all candidates        original candidates plus the two views above, on the agnostic root
  root row (oracle)     true root's row: an upper bound, not a usable method
Thresholds: keep95 (original rule) and pseudo (balanced accuracy in the pseudo-open-set check).
Outputs: experiments/accuracy/results/root_row_{by_run,summary}.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from acc_improve import (ORIGINAL_ROOT, OUT, PROJECT, balanced_tau, fingerprints, lr_root, pseudo,
                         re1_sets, re2_sets, re3_sets, root_sources, test_rows)


def view(d: dict, name: str) -> np.ndarray:
    roots = d["_roots"]
    if name.startswith("rootrow_") or name.startswith("rootmax_"):
        kind, _, src = name.partition("_")
        row = np.stack([np.nan_to_num(d["shift"][i][roots[src][i]], nan=0.0) for i in range(len(d["shift"]))])
        if kind == "rootrow":
            return row
        return np.concatenate([row, fingerprints(d, "shift", "global_max", roots)], axis=1)
    return fingerprints(d, "shift", name, roots)


def protocol_views(root: str) -> list[str]:
    return [f"anchor_{root}", "global_max", f"hybrid_{root}"]


def run(sets: list[dict], views: list[str], kinds=("knn1", "knn3")):
    scores, cache = {}, {}
    for v in views:
        xs = [view(d, v) for d in sets]
        for k in kinds:
            scores[(v, k)] = [pseudo(d, x, k) for d, x in zip(sets, xs)]
            for r, x in enumerate(xs):
                cache[((v, k), r)] = x
    best = max(scores, key=lambda c: (np.mean([p["val_auroc"] for p in scores[c]]),
                                      np.mean([p["val_oscr"] for p in scores[c]])))
    rows = []
    for r, d in enumerate(sets):
        p = scores[best][r]
        rows.append({"view": best[0], "score": best[1], "val_auroc": p["val_auroc"],
                     **test_rows(d, cache[(best, r)], best[1], balanced_tau(p["known"], p["unseen"]))})
    return best, rows


def main() -> None:
    groups: dict[tuple[str, str], list[dict]] = {}
    for suite, sets in (("RE2", re2_sets(PROJECT / "experiments/open_world/features")),
                        ("RE1", re1_sets(PROJECT / "experiments/open_world/profiles", PROJECT / "experiments/external/re1/runs")),
                        ("RE3", re3_sets(PROJECT / "experiments/open_world/profiles"))):
        for run_info, d in sets:
            d["_roots"] = {**root_sources(d), "lr": lr_root(d)}
            groups.setdefault((suite, run_info["system"]), []).append(d)
    variants = lambda suite: {  # noqa: E731
        "original": protocol_views(ORIGINAL_ROOT[suite]),
        "root row (agnostic)": ["rootrow_lr"],
        "root row + g.max (agnostic)": ["rootmax_lr"],
        "all candidates (agnostic)": protocol_views("lr") + ["rootrow_lr", "rootmax_lr"],
        "root row (oracle, bound)": ["rootrow_oracle"],
    }
    by_run = []
    for (suite, system), sets in groups.items():
        for name, views in variants(suite).items():
            best, rows = run(sets, views)
            by_run += [{"suite": suite, "system": system, "variant": name, "run": r, **row} for r, row in enumerate(rows)]
            print(f"{suite} {system} {name}: {best}", flush=True)
    df = pd.DataFrame(by_run)
    df.to_csv(OUT / "root_row_by_run.csv", index=False)
    cols = ["auroc", "oscr", "known_typed", "flagged_keep95", "kept_keep95", "balanced_keep95",
            "flagged_pseudo", "kept_pseudo", "balanced_pseudo", "open_acc_keep95", "open_acc_pseudo"]
    df.groupby(["suite", "system", "variant", "view", "score"], sort=False)[cols].mean().reset_index() \
      .to_csv(OUT / "root_row_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.groupby(["suite", "system", "variant"], sort=False)[["auroc", "oscr", "balanced_pseudo"]].mean().round(3).unstack("system").to_string())
    print(df.groupby(["suite", "variant"], sort=False)[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
