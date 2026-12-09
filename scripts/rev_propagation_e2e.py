"""Revision (reviewer issue A4): PropagationNet on RE3 with the *predicted* root, not the true one.

The original confirmatory test (scripts/train_propagation.py --confirm) built every RE3 incident
around its true root service: t0, the hop features and the at-risk set all depend on it. Here
the same models (trained on all RE2 incidents with their true roots, seeds 42-44, unchanged
settings) forecast RE3 incidents built around the root a learning-free localiser predicts
(largest metric shift, oracle-timed window as in the original protocol), with the fault type
unknown. Labels (anomaly onsets) do not depend on the root; t0 is the predicted root's onset.
Also reported: the same with the true root (reproduces the original numbers) and the subset of
incidents where the prediction is right. Bootstrap 95 % intervals resample incidents.
Outputs: experiments/revision/results/propagation_e2e*.csv
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
from memrca.data.loader import load_case, load_index  # noqa: E402
from memrca.propagation.dataset import build_incident  # noqa: E402
from train_propagation import Baselines, net_predict, score_rows, summarise, train_net  # noqa: E402

RNG = np.random.default_rng(2026)


def predicted_roots(profiles: Path) -> dict[str, str]:
    out = {}
    for system in ("ob", "ss", "tt"):
        p = np.load(profiles / f"re3_{system}.npz", allow_pickle=False)
        mag = np.nan_to_num(np.abs(p["shift"]), nan=0.0).max(axis=2)
        for case, j in zip(p["case"], mag.argmax(axis=1)):
            out[str(case)] = str(p["services"][j])
    return out


def lr_roots(revision: Path) -> dict[str, str]:
    """Roots from the service-agnostic logistic ranker (trained on all RE2, oracle-timed window)."""
    from rev_localisation import fit_lr, load, lr_scores, service_features, truth_index
    out = {}
    for system in ("ob", "ss", "tt"):
        re2, re3 = load(revision, "re2", system), load(revision, "re3", system)
        model = fit_lr(service_features(re2["shift_d0"]), truth_index(re2))
        scores = lr_scores(model, service_features(re3["shift_d0"]))
        for case, j in zip(re3["case"], scores.argmax(axis=1)):
            out[str(case)] = str(re3["services"][j])
    return out


def build_re3(raw: str, edges: pd.DataFrame, roots: dict[str, str] | None, cache: Path) -> list:
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    index = load_index(raw)
    incidents = []
    for row in index[index["suite"].eq("RE3")].itertuples(index=False):
        root = row.root_cause_service if roots is None else roots[row.case]
        meta = {"case": row.case, "system": row.system, "fault": row.fault, "root": root,
                "repetition": row.repetition, "suite": "RE3"}
        incidents.append(build_incident(load_case(raw, row.case), meta, edges[edges["system"].eq(row.system)],
                                        fault_known=False))
    cache.write_bytes(pickle.dumps(incidents))
    return incidents


def rows_for(models, baselines, incidents, split):
    rows = []
    for inc in incidents:
        for method in ("graph table",):
            p, onset = baselines.predict(inc, method)
            rows += score_rows(inc, 0, p, onset, method, split)
        preds = [net_predict(m, inc, 0) for m in models]
        p = np.mean([q[0] for q in preds], axis=0)
        onset = np.nanmedian(np.stack([q[1] for q in preds]), axis=0)
        rows += score_rows(inc, 0, p, onset, "PropagationNet", split)
    return rows


def bootstrap(detail: pd.DataFrame, b: int = 300) -> pd.DataFrame:
    out = []
    for (split, method), g in detail.groupby(["split", "method"]):
        cases = g["case"].unique()
        by_case = {c: x for c, x in g.groupby("case")}
        auc, cidx = [], []
        for _ in range(b):
            pick = RNG.choice(cases, len(cases))
            sample = pd.concat([by_case[c].assign(case=f"{c}#{i}") for i, c in enumerate(pick)])
            s = summarise(sample)
            s = s[s["system"].eq("all")]
            auc.append(float(s["auroc"].iloc[0]))
            cidx.append(float(s["c_index"].iloc[0]))
        out.append({"split": split, "method": method, "auroc_ci_low": np.nanquantile(auc, .025),
                    "auroc_ci_high": np.nanquantile(auc, .975), "c_index_ci_low": np.nanquantile(cidx, .025),
                    "c_index_ci_high": np.nanquantile(cidx, .975)})
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--edges", default="experiments/graph/re2_graph_all_edges.csv")
    ap.add_argument("--profiles", default="experiments/open_world/profiles")
    ap.add_argument("--prop", default="experiments/propagation_forecast")
    ap.add_argument("--out", default="experiments/revision/results")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--root-source", choices=["shift", "lr"], default="shift",
                    help="learning-free largest shift (original) or the service-agnostic ranker")
    ap.add_argument("--revision", default="experiments/revision/profiles")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    edges = pd.read_csv(args.edges)[["system", "source", "target"]].drop_duplicates()
    re2 = pickle.loads((Path(args.prop) / "incidents_re2.pkl").read_bytes())
    true_re3 = pickle.loads((Path(args.prop) / "incidents_re3.pkl").read_bytes())
    suffix = "" if args.root_source == "shift" else "_lr"
    roots = predicted_roots(Path(args.profiles)) if args.root_source == "shift" else lr_roots(Path(args.revision))
    pred_re3 = build_re3(args.raw, edges, roots, out.parent / f"incidents_re3_predicted_root{suffix}.pkl")
    correct = {i.case for i in true_re3 if roots[i.case] == i.root}
    print(f"predicted root correct on {len(correct)}/{len(true_re3)} RE3 incidents", flush=True)

    models = [train_net(re2, seed) for seed in args.seeds]
    baselines = Baselines(re2)
    rows = rows_for(models, baselines, true_re3, "true root")
    rows += rows_for(models, baselines, pred_re3, "predicted root")
    rows += rows_for(models, baselines, [i for i in pred_re3 if i.case in correct], "predicted root, correct only")
    rows += rows_for(models, baselines, [i for i in pred_re3 if i.case not in correct], "predicted root, wrong only")
    detail = pd.DataFrame(rows)
    detail.to_csv(out / f"propagation_e2e{suffix}_rows.csv", index=False)
    summary = summarise(detail)
    summary.to_csv(out / f"propagation_e2e{suffix}.csv", index=False)
    ci = bootstrap(detail)
    ci.to_csv(out / f"propagation_e2e{suffix}_ci.csv", index=False)
    pd.set_option("display.width", 220)
    print(summary[summary["system"].eq("all")].round(3).to_string(index=False))
    print(ci.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
