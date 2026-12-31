"""Revision experiments for the open-world memory (reviewer issues A2, A3, A1, B3, B5, B7).

Same incident sets, splits and Mem-RCA configurations as the original protocol
(docs/EXTERNAL_VALIDATION_PROTOCOL.md); only new comparisons and controls are added:

  detectors   Mem-RCA's familiarity vs established out-of-distribution scores on the same
              fingerprints: Mahalanobis distance with a shared shrinkage covariance, maximum softmax
              probability and the energy score of a multinomial logistic classifier, k-NN distance
              (k = 1), Isolation Forest and LOF. Every detector's threshold keeps 95 % of the
              validation incidents, exactly like Mem-RCA's tau.
  bootstrap   95 % intervals for novelty AUROC (incidents resampled within each fold) and the
              paired Mem-RCA - global max difference behind H2.
  campaign    RE2 memory vs RE1 incidents of the *same* five fault types (campaign shift only)
              and vs RE3 code faults (campaign + new type), on the six metric types RE1 has,
              over all incidents and over root services shared with RE2.
  anchor      evidence window shifted by d in {-30, 0, 15, 30, 60} s (learning-free root).
  views       ablation of the anchored fingerprint: root row only, symptom signature only, anchor,
              global max, hybrid (prototype and split memory).
Outputs: experiments/revision/results/*.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import LocalOutlierFactor

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
from memrca.openworld.fingerprint import fingerprints, pool, root_sources  # noqa: E402
from memrca.openworld.incidents import (RE1_TYPES, align_services, cross_suite_incident_set,  # noqa: E402
                                        holdout_type_incident_set, load_profiles)
from memrca.openworld.memory import MEMORIES, IncidentMemory, parse_config  # noqa: E402
from memrca.openworld.metrics import novelty_auroc, oscr  # noqa: E402
sys.path.insert(0, str(PROJECT / "scripts"))
from select_fingerprint import mem_rca_candidates, pick, pseudo_open_set  # noqa: E402

SYSTEMS = ["ob", "ss", "tt"]
OFFSETS = {"m30": -30, "0": 0, "15": 15, "30": 30, "60": 60}
SHARED_TYPES = [0, 1, 4, 5, 6, 7]  # cpu, mem, workload, latency-50, latency-90, error (RE1 has no diskio/socket)
B = 1000
RNG = np.random.default_rng(2026)


# ---------------------------------------------------------------- incident sets
def revision_lookup(rev: Path, system: str, key: str) -> dict[str, tuple[np.ndarray, list[str]]]:
    """case -> (profile under revision array ``key``, its services), over every suite of a system
    (cross-suite sets mix RE2 memory incidents with RE1/RE3 incidents)."""
    out = {}
    for suite in ("re1", "re2", "re3"):
        p = np.load(rev / f"{suite}_{system}.npz", allow_pickle=False)
        services = [str(s) for s in p["services"]]
        for case, profile in zip(p["case"], p[key]):
            out[str(case)] = (profile, services)
    return out


def with_offset(d: dict, lookup: dict) -> dict:
    """Copy of incident set d whose metric-shift profiles come from the revision lookup."""
    target = [str(s) for s in d["services"]]
    rows = [align_services(lookup[str(c)][0][None], lookup[str(c)][1], target)[0] for c in d["case"]]
    out = dict(d)
    out["shift"] = np.stack(rows)
    return out


def re2_sets(features: Path) -> list[tuple[dict, dict]]:
    runs = []
    for path in sorted(features.glob("seed*/fold*/*.npz")):
        d = dict(np.load(path, allow_pickle=False))
        runs.append(({"seed": path.parent.parent.name, "fold": path.parent.name, "system": path.stem}, d))
    return runs


def re1_sets(profiles: Path, models: Path) -> list[tuple[dict, dict]]:
    runs = []
    for system in SYSTEMS:
        p = load_profiles(profiles, "re1", system)
        for unseen in RE1_TYPES:
            pred = models / f"{system}_{unseen}" / "fold1" / system / "root_cause_case_predictions.csv"
            runs.append(({"system": system, "unseen_type": unseen}, holdout_type_incident_set(p, unseen, pred)))
    return runs


def re3_sets(profiles: Path) -> list[tuple[dict, dict]]:
    return [({"system": s}, cross_suite_incident_set(load_profiles(profiles, "re2", s), load_profiles(profiles, "re3", s)))
            for s in SYSTEMS]


def masks(d: dict) -> dict:
    split, status = d["split"], d["status"]
    return {"train": split == "train", "val": split == "validation",
            "known": (split == "test") & (status == "known"),
            "unseen": (status == "unseen") & np.isin(split, ["test", "test_extra"])}


# ---------------------------------------------------------------- detectors
def detector_scores(x: np.ndarray, d: dict, scoring: str, k: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """familiarity (higher = more known) and predicted type index, per detector."""
    m = masks(d)
    fault = d["fault"]
    memory = IncidentMemory(scoring, k).fit(x[m["train"]], list(fault[m["train"]]))
    labels = memory.labels
    z = memory._embed(x)
    out = {"Mem-RCA": (memory.best_similarity(x), memory.similarities(x).argmax(axis=1))}
    ztr, ytr = z[m["train"]], np.array([labels.index(f) for f in fault[m["train"]]])
    # Mahalanobis with class means and a shared Ledoit-Wolf covariance (Lee et al., NeurIPS 2018)
    means = np.stack([ztr[ytr == c].mean(axis=0) for c in range(len(labels))])
    cov = LedoitWolf().fit(ztr - means[ytr])
    dist = np.stack([cov.mahalanobis(z - mu) for mu in means], axis=1)
    out["Mahalanobis"] = (-dist.min(axis=1), dist.argmin(axis=1))
    # max softmax probability (Hendrycks & Gimpel, ICLR 2017) and energy (Liu et al., NeurIPS 2020)
    clf = LogisticRegression(max_iter=5000, C=1.0).fit(ztr, ytr)
    logits = clf.decision_function(z)
    prob = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    out["MSP"] = (prob.max(axis=1), logits.argmax(axis=1))
    out["Energy"] = (logsumexp(logits, axis=1), logits.argmax(axis=1))
    # k-NN distance in the normalised space (Sun et al., ICML 2022), one-class IF and LOF
    proto_type = (z @ memory.prototypes.T).argmax(axis=1)
    knn = np.sort(((z[:, None, :] - ztr[None, :, :]) ** 2).sum(-1), axis=1)[:, 0]
    out["k-NN distance"] = (-knn, proto_type)
    iso = IsolationForest(n_estimators=300, random_state=0).fit(ztr)
    out["Isolation Forest"] = (iso.score_samples(z), proto_type)
    lof = LocalOutlierFactor(n_neighbors=min(5, len(ztr) - 1), novelty=True).fit(ztr)
    out["LOF"] = (lof.score_samples(z), proto_type)
    return out, labels


def detector_rows(x, d, scoring, k, run: dict) -> list[dict]:
    m = masks(d)
    scores, labels = detector_scores(x, d, scoring, k)
    rows = []
    for name, (fam, typed) in scores.items():
        tau = float(np.quantile(fam[m["val"]], 0.05))
        correct = np.array([labels[t] for t in typed]) == d["fault"]
        rows.append({**run, "detector": name, "auroc": novelty_auroc(fam[m["known"]], fam[m["unseen"]]),
                     "oscr": oscr(fam[m["known"]], correct[m["known"]], fam[m["unseen"]]),
                     "known_accepted": float((fam[m["known"]] >= tau).mean()),
                     "unseen_flagged": float((fam[m["unseen"]] < tau).mean()),
                     "closed_set_acc": float(correct[m["known"]].mean()),
                     "known_test": int(m["known"].sum()), "unseen_test": int(m["unseen"].sum())})
    return rows


# ---------------------------------------------------------------- bootstrap
def boot_auroc(known: np.ndarray, unseen: np.ndarray, b: int = B) -> np.ndarray:
    vals = np.empty(b)
    for i in range(b):
        kk = known[RNG.integers(0, len(known), len(known))]
        uu = unseen[RNG.integers(0, len(unseen), len(unseen))]
        vals[i] = novelty_auroc(kk, uu)
    return vals


def familiarity(d: dict, config: str, roots: dict) -> np.ndarray:
    space, pooling, memory = parse_config(config)
    x = fingerprints(d, space, pooling, roots)
    scoring, k = MEMORIES[memory]
    m = masks(d)
    return IncidentMemory(scoring, k).fit(x[m["train"]], list(d["fault"][m["train"]])).best_similarity(x)


def select(d: dict, roots: dict, root: str) -> str:
    rows = {}
    for config in mem_rca_candidates(root):
        space, pooling, memory = parse_config(config)
        x = fingerprints(d, space, pooling, roots)
        rows[config] = pseudo_open_set(d["fault"], d["split"], x, *MEMORIES[memory])
    return pick(pd.DataFrame(rows).T)


def select_over_folds(sets: list[tuple[dict, dict]], root: str) -> str:
    """Mem-RCA's choice for a system: best mean pseudo-open-set score over its folds (as in the protocol)."""
    scores = []
    for _, d in sets:
        roots = root_sources(d)
        for config in mem_rca_candidates(root):
            space, pooling, memory = parse_config(config)
            x = fingerprints(d, space, pooling, roots)
            scores.append({"config": config, **pseudo_open_set(d["fault"], d["split"], x, *MEMORIES[memory])})
    return pick(pd.DataFrame(scores).groupby("config")[["val_auroc", "val_oscr"]].mean())


# ---------------------------------------------------------------- experiments
def run_detectors(groups: dict[str, list[tuple[dict, dict]]], root_of: dict) -> pd.DataFrame:
    rows = []
    for (suite, system), sets in groups.items():
        root = root_of[suite]
        config = select_over_folds(sets, root)
        for run, d in sets:
            roots = root_sources(d)
            space, pooling, memory = parse_config(config)
            x = fingerprints(d, space, pooling, roots)
            rows += detector_rows(x, d, *MEMORIES[memory], {"suite": suite, "system": system, "config": config, **run})
        print(f"detectors {suite} {system}: {config}", flush=True)
    return pd.DataFrame(rows)


def run_bootstrap(groups, root_of) -> pd.DataFrame:
    """AUROC intervals for Mem-RCA and the fixed views; paired Mem-RCA - global max (H2)."""
    rows = []
    for (suite, system), sets in groups.items():
        root = root_of[suite]
        configs = {"Mem-RCA": select_over_folds(sets, root), "global max": "shift:global_max+prototype",
                   "global mean": "shift:global_mean+prototype", "anchor": f"shift:anchor_{root}+prototype"}
        draws = {name: [] for name in configs}
        point = {name: [] for name in configs}
        for _, d in sets:
            roots = root_sources(d)
            m = masks(d)
            idx_k, idx_u = np.where(m["known"])[0], np.where(m["unseen"])[0]
            fams = {name: familiarity(d, c, roots) for name, c in configs.items()}
            bk = RNG.integers(0, len(idx_k), (B, len(idx_k)))
            bu = RNG.integers(0, len(idx_u), (B, len(idx_u)))
            for name, fam in fams.items():
                point[name].append(novelty_auroc(fam[idx_k], fam[idx_u]))
                draws[name].append([novelty_auroc(fam[idx_k][bk[i]], fam[idx_u][bu[i]]) for i in range(B)])
        for name in configs:
            arr = np.array(draws[name]).mean(axis=0)  # mean over folds, per bootstrap draw
            rows.append({"suite": suite, "system": system, "method": name, "config": configs[name],
                         "auroc": float(np.mean(point[name])), "ci_low": float(np.quantile(arr, 0.025)),
                         "ci_high": float(np.quantile(arr, 0.975)), "draws": arr})
    df = pd.DataFrame(rows)
    # H2 on RE1: mean over systems of Mem-RCA minus global max, paired draws
    re1 = df[df["suite"].eq("RE1")]
    if len(re1):
        diff = np.mean([re1[(re1.system == s) & (re1.method == "Mem-RCA")]["draws"].iloc[0]
                        - re1[(re1.system == s) & (re1.method == "global max")]["draws"].iloc[0] for s in SYSTEMS], axis=0)
        df = pd.concat([df, pd.DataFrame([{"suite": "RE1", "system": "mean", "method": "Mem-RCA - global max (H2)",
                                           "auroc": float(np.mean([re1[(re1.system == s) & (re1.method == "Mem-RCA")]["auroc"].iloc[0]
                                                                   - re1[(re1.system == s) & (re1.method == "global max")]["auroc"].iloc[0]
                                                                   for s in SYSTEMS])),
                                           "ci_low": float(np.quantile(diff, 0.025)), "ci_high": float(np.quantile(diff, 0.975)),
                                           "p_le_0": float(np.mean(diff <= 0))}])], ignore_index=True)
    return df.drop(columns="draws")


def keep_types(d: dict, types: list[int]) -> dict:
    out = dict(d)
    shift = np.array(d["shift"], dtype=float)
    drop = [t for t in range(shift.shape[2]) if t not in types]
    shift[:, :, drop] = np.nan
    out["shift"] = shift
    return out


def run_campaign(profiles: Path) -> pd.DataFrame:
    """RE2 memory; unseen side = RE1 same-type incidents (campaign only) or RE3 code faults."""
    rows = []
    for system in SYSTEMS:
        re2 = load_profiles(profiles, "re2", system)
        re2_roots = set(re2["root"])
        for other, label in (("re1", "RE1, same 5 fault types (campaign shift only)"),
                             ("re3", "RE3, code-level faults (campaign + new type)")):
            new = load_profiles(profiles, other, system)
            if other == "re1":
                keep = np.isin(new["fault"], RE1_TYPES)
                new = {k: (v[keep] if np.ndim(v) and len(v) == len(keep) else v) for k, v in new.items()}
            for subset in ("all roots", "roots shared with RE2"):
                n = new
                if subset != "all roots":
                    keep = np.isin(n["root"], list(re2_roots))
                    if keep.sum() < 5:
                        continue
                    n = {k: (v[keep] if np.ndim(v) and len(v) == len(keep) else v) for k, v in n.items()}
                for types, tname in ((SHARED_TYPES, "6 shared metric types"), (list(range(8)), "all 8 types")):
                    if other == "re1" and tname == "all 8 types":
                        continue
                    d = keep_types(cross_suite_incident_set(re2, n), types)
                    roots = {"shift": root_sources(d)["shift"]}
                    config = select(d, roots, "shift")
                    fam = familiarity(d, config, roots)
                    m = masks(d)
                    draws = boot_auroc(fam[m["known"]], fam[m["unseen"]])
                    space, pooling, memory = parse_config(config)
                    x = fingerprints(d, space, pooling, roots)
                    mem = IncidentMemory(*MEMORIES[memory]).fit(x[m["train"]], list(d["fault"][m["train"]]))
                    tau = mem.calibrate(x[m["val"]])
                    typed = np.array([mem.labels[j] for j in mem.similarities(x).argmax(axis=1)])
                    row = {"system": system, "unseen_side": label, "roots": subset, "metric_types": tname,
                           "config": config, "known_test": int(m["known"].sum()), "unseen_test": int(m["unseen"].sum()),
                           "auroc": novelty_auroc(fam[m["known"]], fam[m["unseen"]]),
                           "ci_low": float(np.quantile(draws, 0.025)), "ci_high": float(np.quantile(draws, 0.975)),
                           "flagged_at_tau": float((fam[m["unseen"]] < tau).mean())}
                    if other == "re1":
                        row["re1_typed_correctly"] = float((typed[m["unseen"]] == d["fault"][m["unseen"]]).mean())
                    rows.append(row)
        print(f"campaign {system} done", flush=True)
    return pd.DataFrame(rows)


def run_offsets(groups_lf: dict, rev_dir: Path) -> pd.DataFrame:
    """Learning-free Mem-RCA (config chosen at d = 0) with the evidence window shifted by d."""
    rows = []
    for (suite, system), sets in groups_lf.items():
        config = select_over_folds(sets, "shift")
        for tag, d_s in OFFSETS.items():
            lookup = revision_lookup(rev_dir, system, f"shift_d{tag}")
            aurocs, flagged, known_acc = [], [], []
            for _, d in sets:
                dd = with_offset(d, lookup)
                roots = {"shift": root_sources(dd)["shift"]}
                space, pooling, memory = parse_config(config)
                x = fingerprints(dd, space, pooling, roots)
                m = masks(dd)
                mem = IncidentMemory(*MEMORIES[memory]).fit(x[m["train"]], list(dd["fault"][m["train"]]))
                tau = mem.calibrate(x[m["val"]])
                fam = mem.best_similarity(x)
                aurocs.append(novelty_auroc(fam[m["known"]], fam[m["unseen"]]))
                flagged.append(float((fam[m["unseen"]] < tau).mean()))
                known_acc.append(float((fam[m["known"]] >= tau).mean()))
            rows.append({"suite": suite, "system": system, "config": config, "offset_s": d_s,
                         "auroc": float(np.mean(aurocs)), "unseen_flagged": float(np.mean(flagged)),
                         "known_accepted": float(np.mean(known_acc))})
        print(f"offsets {suite} {system} done", flush=True)
    return pd.DataFrame(rows)


def root_only(d, roots, source):
    return np.stack([np.nan_to_num(d["shift"][i][roots[source][i]], nan=0.0) for i in range(len(d["case"]))])


def signature_only(d, roots, source):
    mag = np.nan_to_num(np.abs(d["shift"]), nan=0.0).max(axis=2)
    return np.stack([pool(d["shift"][i], int(roots[source][i]), mag[i], "anchor")[8:] for i in range(len(d["case"]))])


def run_views(groups: dict, root_of: dict) -> pd.DataFrame:
    rows = []
    for (suite, system), sets in groups.items():
        root = root_of[suite]
        for _, d in sets:
            roots = root_sources(d)
            m = masks(d)
            views = {"root row only": root_only(d, roots, root), "symptom signature only": signature_only(d, roots, root),
                     "anchor (root + signature)": fingerprints(d, "shift", f"anchor_{root}", roots),
                     "global max": fingerprints(d, "shift", "global_max", roots),
                     "global mean": fingerprints(d, "shift", "global_mean", roots),
                     "hybrid": fingerprints(d, "shift", f"hybrid_{root}", roots)}
            for view, x in views.items():
                for memory in ("prototype", "split1"):
                    mem = IncidentMemory(*MEMORIES[memory]).fit(x[m["train"]], list(d["fault"][m["train"]]))
                    tau = mem.calibrate(x[m["val"]])
                    fam = mem.best_similarity(x)
                    rows.append({"suite": suite, "system": system, "root": root, "view": view, "memory": memory,
                                 "auroc": novelty_auroc(fam[m["known"]], fam[m["unseen"]]),
                                 "unseen_flagged": float((fam[m["unseen"]] < tau).mean())})
        print(f"views {suite} {system} done", flush=True)
    return pd.DataFrame(rows).groupby(["suite", "system", "root", "view", "memory"], as_index=False).mean(numeric_only=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", default="experiments/open_world/features")
    ap.add_argument("--profiles", default="experiments/open_world/profiles")
    ap.add_argument("--models", default="experiments/external/re1/runs")
    ap.add_argument("--revision", default="experiments/revision/profiles")
    ap.add_argument("--out", default="experiments/revision/results")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = set(args.only or ["detectors", "bootstrap", "campaign", "offsets", "views"])

    re2 = re2_sets(Path(args.features))
    re1 = re1_sets(Path(args.profiles), Path(args.models))
    re3 = re3_sets(Path(args.profiles))
    groups = {}
    for run, d in re2:
        groups.setdefault(("RE2", run["system"]), []).append((run, d))
    for run, d in re1:
        groups.setdefault(("RE1", run["system"]), []).append((run, d))
    for run, d in re3:
        groups.setdefault(("RE3", run["system"]), []).append((run, d))
    learned = {"RE2": "pred", "RE1": "pred", "RE3": "shift"}  # the original protocol's root sources
    free = {"RE2": "shift", "RE1": "shift", "RE3": "shift"}
    pd.set_option("display.width", 240)

    if "detectors" in todo:
        det = run_detectors(groups, learned)
        det.to_csv(out / "novelty_detectors_by_run.csv", index=False)
        summ = det.groupby(["suite", "system", "detector"])[["auroc", "oscr", "unseen_flagged", "known_accepted",
                                                             "closed_set_acc"]].mean().reset_index()
        summ.to_csv(out / "novelty_detectors.csv", index=False)
        print(summ.round(3).to_string(index=False))
    if "bootstrap" in todo:
        boot = run_bootstrap(groups, learned)
        boot.to_csv(out / "novelty_bootstrap.csv", index=False)
        print(boot.round(3).to_string(index=False))
    if "campaign" in todo:
        camp = run_campaign(Path(args.profiles))
        camp.to_csv(out / "campaign_control.csv", index=False)
        print(camp.round(3).to_string(index=False))
    if "offsets" in todo:
        off = run_offsets(groups, Path(args.revision))
        off.to_csv(out / "anchor_offsets.csv", index=False)
        print(off.round(3).to_string(index=False))
    if "views" in todo:
        views = pd.concat([run_views(groups, learned), run_views({k: v for k, v in groups.items() if k[0] != "RE3"}, free)])
        views.drop_duplicates().to_csv(out / "view_ablation.csv", index=False)
        print(views.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
