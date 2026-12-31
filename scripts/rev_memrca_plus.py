"""Revision (post-hoc, exploratory): Mem-RCA+ adds a Mahalanobis familiarity to the candidates.

The external-baseline comparison (rev_open_world.py) showed that a class-conditional Mahalanobis
score with a shared Ledoit-Wolf covariance beats Mem-RCA's k-NN familiarity in several settings.
Mem-RCA+ keeps the original selection procedure unchanged (pseudo-open-set check on memory and
validation incidents of known types only, per system) but lets it choose among
  views   anchor, global max, hybrid  (root source as in the original protocol)
  scores  k-NN familiarity k = 1, 3 (original)  and  Mahalanobis (new)
Because this variant was designed after the RE1/RE3 results were seen, its RE1/RE3 numbers are
exploratory, not confirmatory.
Output: experiments/revision/results/memrca_plus.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
from memrca.openworld.fingerprint import fingerprints, root_sources  # noqa: E402
from memrca.openworld.memory import IncidentMemory  # noqa: E402
from memrca.openworld.metrics import novelty_auroc, oscr  # noqa: E402
from rev_open_world import masks, re1_sets, re2_sets, re3_sets  # noqa: E402


class Scorer:
    """familiarity(x) and type(x) fitted on memory incidents; 'mahal' or a k-NN memory."""

    def __init__(self, kind: str, x: np.ndarray, y: np.ndarray) -> None:
        self.kind = kind
        self.mem = IncidentMemory("split", 1 if kind in ("mahal", "knn1") else 3).fit(x, list(y))
        if kind == "mahal":
            z = self.mem._embed(x)
            lab = np.array([self.mem.labels.index(v) for v in y])
            self.means = np.stack([z[lab == c].mean(axis=0) for c in range(len(self.mem.labels))])
            self.cov = LedoitWolf().fit(z - self.means[lab])

    def familiarity(self, x: np.ndarray) -> np.ndarray:
        if self.kind != "mahal":
            return self.mem.best_similarity(x)
        z = self.mem._embed(x)
        return -np.stack([self.cov.mahalanobis(z - mu) for mu in self.means], axis=1).min(axis=1)

    def types(self, x: np.ndarray) -> np.ndarray:
        if self.kind != "mahal":
            return np.array([self.mem.labels[j] for j in self.mem.similarities(x).argmax(axis=1)])
        z = self.mem._embed(x)
        d = np.stack([self.cov.mahalanobis(z - mu) for mu in self.means], axis=1)
        return np.array([self.mem.labels[j] for j in d.argmin(axis=1)])


def pseudo(fault, split, x, kind) -> tuple[float, float]:
    aur, osc = [], []
    for t in sorted(set(fault[split == "train"])):
        train = (split == "train") & (fault != t)
        known = (split == "validation") & (fault != t)
        unseen = np.isin(split, ["train", "validation"]) & (fault == t)
        s = Scorer(kind, x[train], fault[train])
        f = s.familiarity(x)
        aur.append(novelty_auroc(f[known], f[unseen]))
        osc.append(oscr(f[known], (s.types(x) == fault)[known], f[unseen]))
    return float(np.mean(aur)), float(np.mean(osc))


def test_row(d, x, kind) -> dict:
    m = masks(d)
    s = Scorer(kind, x[m["train"]], d["fault"][m["train"]])
    f = s.familiarity(x)
    tau = float(np.quantile(f[m["val"]], 0.05))
    correct = s.types(x) == d["fault"]
    return {"auroc": novelty_auroc(f[m["known"]], f[m["unseen"]]), "oscr": oscr(f[m["known"]], correct[m["known"]], f[m["unseen"]]),
            "unseen_flagged": float((f[m["unseen"]] < tau).mean()), "known_accepted": float((f[m["known"]] >= tau).mean())}


def main() -> None:
    groups = {}
    for suite, sets in (("RE2", re2_sets(Path("experiments/open_world/features"))),
                        ("RE1", re1_sets(Path("experiments/open_world/profiles"), Path("experiments/external/re1/runs"))),
                        ("RE3", re3_sets(Path("experiments/open_world/profiles")))):
        for run, d in sets:
            groups.setdefault((suite, run["system"]), []).append(d)
    root_of = {"RE2": "pred", "RE1": "pred", "RE3": "shift"}
    rows = []
    for (suite, system), sets in groups.items():
        root = root_of[suite]
        views = [f"anchor_{root}", "global_max", f"hybrid_{root}"]
        cands = [(v, k) for v in views for k in ("knn1", "knn3", "mahal")]
        val = {}
        for v, k in cands:
            scores = [pseudo(d["fault"], d["split"], fingerprints(d, "shift", v, root_sources(d)), k) for d in sets]
            val[(v, k)] = tuple(np.mean(scores, axis=0))
        orig = max([c for c in cands if c[1] != "mahal"], key=lambda c: val[c])
        plus = max(cands, key=lambda c: val[c])
        for role, (v, k) in (("Mem-RCA (original candidates)", orig), ("Mem-RCA+ (with Mahalanobis)", plus)):
            tests = [test_row(d, fingerprints(d, "shift", v, root_sources(d)), k) for d in sets]
            rows.append({"suite": suite, "system": system, "role": role, "view": v, "score": k,
                         "val_auroc": val[(v, k)][0], **pd.DataFrame(tests).mean().to_dict()})
        print(f"{suite} {system}: original {orig}, plus {plus}", flush=True)
    df = pd.DataFrame(rows)
    out = Path("experiments/revision/results")
    df.to_csv(out / "memrca_plus.csv", index=False)
    pd.set_option("display.width", 220)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
