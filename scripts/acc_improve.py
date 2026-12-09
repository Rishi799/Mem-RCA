"""Accuracy improvements for the open-world decision, evaluated against the original Mem-RCA.

Variants, each selected and calibrated with train/validation incidents of known types only
(the test incidents are never used to choose anything):
  original      the protocol's Mem-RCA: root from the learned localiser (RE1/RE2) or the largest
                shift (RE3); views anchor / global max / hybrid; k-NN familiarity, k in {1, 3}
  + agnostic    the same candidates, anchored on the service-agnostic ranker's root. The ranker is
                trained on the incident set's own train + validation incidents (root vs. non-root)
  + mahal       as "+ agnostic", with a Mahalanobis familiarity added to the candidates
Threshold rules, reported for every variant:
  keep95        tau = 5th percentile of familiarity on validation incidents (the original rule)
  pseudo        tau maximising balanced accuracy (unseen flagged + known kept) / 2 in the
                pseudo-open-set check, where each known type in turn plays the unseen type
Outputs: experiments/accuracy/results/{summary,by_run}.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
from memrca.openworld.fingerprint import fingerprints, root_sources  # noqa: E402
from memrca.openworld.metrics import novelty_auroc, oscr  # noqa: E402
from rev_localisation import fit_lr, lr_scores, service_features  # noqa: E402
from rev_memrca_plus import Scorer  # noqa: E402
from rev_open_world import masks, re1_sets, re2_sets, re3_sets  # noqa: E402

OUT = PROJECT / "experiments" / "accuracy" / "results"
ORIGINAL_ROOT = {"RE2": "pred", "RE1": "pred", "RE3": "shift"}


def lr_root(d: dict) -> np.ndarray:
    """Root index per incident from the service-agnostic ranker, trained on train + validation only."""
    services = [str(s) for s in d["services"]]
    truth = np.array([services.index(r) if r in services else -1 for r in d["root"]])
    feats = service_features(np.asarray(d["shift"], dtype=float))
    fit = np.isin(d["split"], ["train", "validation"]) & (truth >= 0)
    return lr_scores(fit_lr(feats[fit], truth[fit]), feats).argmax(axis=1)


def candidates(root: str, kinds: tuple[str, ...]) -> list[tuple[str, str]]:
    return [(view, kind) for view in (f"anchor_{root}", "global_max", f"hybrid_{root}") for kind in kinds]


def pseudo(d: dict, x: np.ndarray, kind: str) -> dict:
    """Leave-one-known-type-out on train/validation: mean AUROC and OSCR, plus the pooled
    familiarities used to set the balanced threshold."""
    fault, split = d["fault"], d["split"]
    aur, osc, known_f, unseen_f = [], [], [], []
    for t in sorted(set(fault[split == "train"])):
        train = (split == "train") & (fault != t)
        known = (split == "validation") & (fault != t)
        unseen = np.isin(split, ["train", "validation"]) & (fault == t)
        s = Scorer(kind, x[train], fault[train])
        f = s.familiarity(x)
        aur.append(novelty_auroc(f[known], f[unseen]))
        osc.append(oscr(f[known], (s.types(x) == fault)[known], f[unseen]))
        # familiarities are compared on a per-run rank scale, so runs with different memories pool fairly
        known_f.append(f[known]); unseen_f.append(f[unseen])
    return {"val_auroc": float(np.mean(aur)), "val_oscr": float(np.mean(osc)),
            "known": np.concatenate(known_f), "unseen": np.concatenate(unseen_f)}


def balanced_tau(known: np.ndarray, unseen: np.ndarray) -> float:
    grid = np.unique(np.r_[known, unseen])
    score = [((unseen < t).mean() + (known >= t).mean()) / 2 for t in grid]
    return float(grid[int(np.argmax(score))])


def test_rows(d: dict, x: np.ndarray, kind: str, tau_pseudo: float) -> dict:
    m = masks(d)
    s = Scorer(kind, x[m["train"]], d["fault"][m["train"]])
    f = s.familiarity(x)
    correct = s.types(x) == d["fault"]
    tau95 = float(np.quantile(f[m["val"]], 0.05))
    row = {"auroc": novelty_auroc(f[m["known"]], f[m["unseen"]]), "oscr": oscr(f[m["known"]], correct[m["known"]], f[m["unseen"]]),
           "known_typed": float(correct[m["known"]].mean())}
    for name, tau in (("keep95", tau95), ("pseudo", tau_pseudo)):
        flagged, kept = float((f[m["unseen"]] < tau).mean()), float((f[m["known"]] >= tau).mean())
        row |= {f"flagged_{name}": flagged, f"kept_{name}": kept, f"balanced_{name}": (flagged + kept) / 2,
                f"open_acc_{name}": float(np.mean(np.r_[f[m["unseen"]] < tau, (f[m["known"]] >= tau) & correct[m["known"]]]))}
    return row


def run_variant(sets: list[dict], root: str, kinds: tuple[str, ...]) -> tuple[tuple[str, str], list[dict]]:
    """Choose (view, score) by the mean pseudo-open-set AUROC over the system's runs, then test."""
    scores, cache = {}, {}
    for c in candidates(root, kinds):
        per = []
        for r, d in enumerate(sets):
            x = fingerprints(d, "shift", c[0], d["_roots"])
            cache[(c, r)] = x
            per.append(pseudo(d, x, c[1]))
        scores[c] = per
    best = max(scores, key=lambda c: (np.mean([p["val_auroc"] for p in scores[c]]), np.mean([p["val_oscr"] for p in scores[c]])))
    rows = []
    for r, d in enumerate(sets):
        p = scores[best][r]
        rows.append({"view": best[0], "score": best[1], "val_auroc": p["val_auroc"],
                     **test_rows(d, cache[(best, r)], best[1], balanced_tau(p["known"], p["unseen"]))})
    return best, rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    groups: dict[tuple[str, str], list[dict]] = {}
    for suite, sets in (("RE2", re2_sets(PROJECT / "experiments/open_world/features")),
                        ("RE1", re1_sets(PROJECT / "experiments/open_world/profiles", PROJECT / "experiments/external/re1/runs")),
                        ("RE3", re3_sets(PROJECT / "experiments/open_world/profiles"))):
        for run, d in sets:
            d["_roots"] = {**root_sources(d), "lr": lr_root(d)}
            groups.setdefault((suite, run["system"]), []).append(d)
    by_run = []
    for (suite, system), sets in groups.items():
        services = [[str(s) for s in d["services"]] for d in sets]
        root_hit = {src: float(np.mean([np.mean([sv[j] == r for j, r in zip(d["_roots"][src], d["root"])])
                                        for d, sv in zip(sets, services)])) for src in (ORIGINAL_ROOT[suite], "lr")}
        for variant, root, kinds in (("original", ORIGINAL_ROOT[suite], ("knn1", "knn3")),
                                     ("+ agnostic root", "lr", ("knn1", "knn3")),
                                     ("+ agnostic root + Mahalanobis", "lr", ("knn1", "knn3", "mahal"))):
            best, rows = run_variant(sets, root, kinds)
            for r, row in enumerate(rows):
                by_run.append({"suite": suite, "system": system, "variant": variant, "run": r,
                               "root_hit_at_1": root_hit[root], **row})
            print(f"{suite} {system} {variant}: {best}", flush=True)
    df = pd.DataFrame(by_run)
    df.to_csv(OUT / "by_run.csv", index=False)
    cols = ["root_hit_at_1", "auroc", "oscr", "known_typed", "flagged_keep95", "kept_keep95", "balanced_keep95",
            "flagged_pseudo", "kept_pseudo", "balanced_pseudo", "open_acc_keep95", "open_acc_pseudo"]
    summary = df.groupby(["suite", "system", "variant", "view", "score"], sort=False)[cols].mean().reset_index()
    summary.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(summary.round(3).to_string(index=False))
    print(df.groupby(["suite", "variant"], sort=False)[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
