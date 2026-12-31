"""Revision: root-cause localisation against external baselines (reviewer issues A2, B1, A1).

Rankers, all scored on the same incidents:
  BARO, N-Sigma     external learning-free baselines (scripts/rev_extract_detected.py)
  largest shift     Mem-RCA's learning-free rule: max over metric types of |p_s,k|
  agnostic LR       a service-agnostic learned ranker: one logistic regression scores every service
                    from its own 8-type shift profile (|p| and signed p) and its rank features, so it
                    cannot memorise which services are roots. Trained on RE2.
Settings:
  suites            every incident of RE1, RE2 and RE3 (learning-free rankers need no split); the
                    agnostic LR is trained on RE2 repetitions 1-2 and tested on RE2 repetition 3,
                    and trained on all RE2 for RE1/RE3
  root hold-out     per system and root service: agnostic LR trained on RE2 incidents of the other
                    four roots, tested on the held-out root (the original learned localiser's
                    numbers come from experiments/service_holdout)
  anchor offsets    the evidence window shifted by d in {-30, 0, 15, 30, 60} s
Outputs: experiments/revision/results/localisation*.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

SYSTEMS = ["ob", "ss", "tt"]
TAGS = {"m30": -30, "0": 0, "15": 15, "30": 30, "60": 60}


def load(rev: Path, suite: str, system: str) -> dict:
    return dict(np.load(rev / f"{suite}_{system}.npz", allow_pickle=False))


def service_features(shift: np.ndarray) -> np.ndarray:
    """(incidents, services, features): |p|, signed p, and the service's rank of max |p| in the incident."""
    a = np.nan_to_num(np.abs(shift), nan=0.0)
    s = np.nan_to_num(shift, nan=0.0)
    mag = a.max(axis=2)
    rank = (-mag).argsort(axis=1).argsort(axis=1) / max(mag.shape[1] - 1, 1)
    share = mag / np.maximum(mag.sum(axis=1, keepdims=True), 1e-9)
    return np.concatenate([a, s, mag[..., None], rank[..., None], share[..., None]], axis=2)


def truth_index(p: dict) -> np.ndarray:
    services = [str(s) for s in p["services"]]
    return np.array([services.index(r) if r in services else -1 for r in p["root"]])


def hits(scores: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-scores, axis=1, kind="stable")
    rank = np.array([np.where(order[i] == truth[i])[0][0] + 1 if truth[i] >= 0 else 10**6 for i in range(len(truth))])
    return (rank == 1).astype(float), (rank <= 3).astype(float)


def fit_lr(feats: np.ndarray, truth: np.ndarray) -> LogisticRegression:
    n, s, f = feats.shape
    y = np.zeros((n, s))
    ok = truth >= 0
    y[np.where(ok)[0], truth[ok]] = 1
    x = feats[ok].reshape(-1, f)
    return LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0).fit(x, y[ok].reshape(-1))


def lr_scores(model: LogisticRegression, feats: np.ndarray) -> np.ndarray:
    n, s, f = feats.shape
    return model.decision_function(feats.reshape(-1, f)).reshape(n, s)


def align(feats: np.ndarray, source: list[str], target: list[str]) -> np.ndarray:
    out = np.zeros((feats.shape[0], len(target), feats.shape[2]))
    for j, svc in enumerate(target):
        if svc in source:
            out[:, j] = feats[:, source.index(svc)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--revision", default="experiments/revision/profiles")
    ap.add_argument("--out", default="experiments/revision/results")
    args = ap.parse_args()
    rev, out = Path(args.revision), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, hold = [], []
    for system in SYSTEMS:
        re2 = load(rev, "re2", system)
        re2_services = [str(s) for s in re2["services"]]
        for tag, offset in TAGS.items():
            f2 = service_features(re2[f"shift_d{tag}"])
            t2 = truth_index(re2)
            rep = re2["repetition"]
            model_dev = fit_lr(f2[rep != 3], t2[rep != 3])
            model_all = fit_lr(f2, t2)
            for suite in ("re1", "re2", "re3"):
                p = load(rev, suite, system)
                services = [str(s) for s in p["services"]]
                truth = truth_index(p)
                shift = p[f"shift_d{tag}"]
                rankers = {"BARO": p[f"baro_d{tag}"], "N-Sigma": p[f"nsigma_d{tag}"],
                           "largest shift": np.nan_to_num(np.abs(shift), nan=0.0).max(axis=2)}
                feats = service_features(shift)
                if suite == "re2":
                    test = rep == 3
                    rankers = {k: v[test] for k, v in rankers.items()}
                    truth = truth[test]
                    rankers["agnostic LR"] = lr_scores(model_dev, feats[test])
                else:
                    # the ranker is service-agnostic: it scores each service of the suite from its
                    # own features, so the suite's service list need not match RE2's
                    rankers["agnostic LR"] = lr_scores(model_all, feats)
                for name, sc in rankers.items():
                    h1, h3 = hits(sc, truth)
                    rows.append({"suite": suite.upper(), "system": system, "offset_s": offset, "ranker": name,
                                 "incidents": int((truth >= 0).sum()), "hit_at_1": float(h1[truth >= 0].mean()),
                                 "hit_at_3": float(h3[truth >= 0].mean())})
            if tag == "0":
                for root in sorted(set(re2["root"])):
                    held = re2["root"] == root
                    model = fit_lr(f2[~held], t2[~held])
                    for name, sc in {"agnostic LR": lr_scores(model, f2[held]), "BARO": re2["baro_d0"][held],
                                     "N-Sigma": re2["nsigma_d0"][held],
                                     "largest shift": np.nan_to_num(np.abs(re2["shift_d0"][held]), nan=0.0).max(axis=2)}.items():
                        h1, h3 = hits(sc, t2[held])
                        hold.append({"system": system, "held_out_root": root, "ranker": name,
                                     "hit_at_1": float(h1.mean()), "hit_at_3": float(h3.mean()), "incidents": int(held.sum())})
        print(f"{system} done", flush=True)
    loc = pd.DataFrame(rows)
    loc.to_csv(out / "localisation.csv", index=False)
    h = pd.DataFrame(hold)
    h.to_csv(out / "localisation_holdout_by_root.csv", index=False)
    hs = h.groupby(["system", "ranker"])[["hit_at_1", "hit_at_3"]].mean().reset_index()
    orig = Path("experiments/service_holdout/service_holdout_summary.csv")
    if orig.exists():
        o = pd.read_csv(orig)
        print(o.to_string(index=False))
    hs.to_csv(out / "localisation_holdout.csv", index=False)
    pd.set_option("display.width", 220)
    print(loc[loc["offset_s"].eq(0)].pivot_table(index=["suite", "system"], columns="ranker", values="hit_at_1").round(3))
    print(loc.pivot_table(index=["suite", "ranker"], columns="offset_s", values="hit_at_1").round(3))
    print(hs.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
