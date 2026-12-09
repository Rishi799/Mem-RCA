"""Figures for the revised paper, drawn only from the result files of the revision experiments.

Palette: the validated categorical order (dataviz reference palette, light steps); text in ink
colours, never series colours; one axis per chart; legends for >= 2 series and value labels where
a light hue is below 3:1 contrast. Outputs PDF + PNG in docs/figures/revision/.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R = Path("experiments/revision/results")
OUT = Path("docs/figures/revision")
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6", "#e34948", "#008300"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e2e1dc"
SYS = {"ob": "Online\nBoutique", "ss": "Sock\nShop", "tt": "Train\nTicket"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 300})


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def bars(ax, groups, series, values, errs=None, colors=S, label_series=(0,), fmt="{:.2f}", ymax=1.0):
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(groups))
    for k, name in enumerate(series):
        pos = x - 0.4 + width * (k + 0.5)
        v = np.asarray(values[k], dtype=float)
        e = None if errs is None or errs[k] is None else np.abs(np.asarray(errs[k], dtype=float))
        ax.bar(pos, v, width * 0.92, color=colors[k], label=name, yerr=e,
               error_kw={"elinewidth": 0.8, "ecolor": INK2, "capsize": 1.5})
        if k in label_series:
            top = v if e is None else v + (e[1] if e.ndim == 2 else e)
            for p, val, t in zip(pos, v, top):
                if np.isfinite(val):
                    ax.text(p, t + 0.015, fmt.format(val), ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, ymax)


def fig_campaign() -> None:
    c = pd.read_csv(R / "campaign_control.csv")
    c = c[c["metric_types"].eq("6 shared metric types") & c["roots"].eq("all roots")]
    groups = [SYS[s] for s in ["ob", "ss", "tt"]]
    vals, errs = [], []
    for side in ("RE1, same 5 fault types (campaign shift only)", "RE3, code-level faults (campaign + new type)"):
        sub = c[c["unseen_side"].eq(side)].set_index("system").loc[["ob", "ss", "tt"]]
        vals.append(sub["auroc"].to_numpy())
        errs.append(np.vstack([sub["auroc"] - sub["ci_low"], sub["ci_high"] - sub["auroc"]]))
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    bars(ax, groups, ["RE1, known fault types\n(new campaign only)", "RE3, code-level faults\n(new campaign + new type)"],
         vals, errs, colors=[S[2], S[0]], label_series=(0, 1), ymax=1.1)
    ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
    ax.set_ylabel("Novelty AUROC vs RE2 memory")
    ax.legend(loc="upper center", fontsize=6.5, ncol=2, bbox_to_anchor=(0.5, -0.27))
    save(fig, "fig_campaign_control")


def fig_detectors() -> None:
    d = pd.read_csv(R / "novelty_detectors.csv")
    plus = pd.read_csv(R / "memrca_plus.csv")
    order = ["Mem-RCA", "Mahalanobis", "Energy", "MSP", "LOF", "Isolation Forest"]
    settings = [(s, y) for s in ("RE2", "RE1", "RE3") for y in ("ob", "ss", "tt")]
    labels = [f"{s}\n{y.upper()}" for s, y in settings]
    vals = []
    for det in order:
        sub = d[d["detector"].eq(det)].set_index(["suite", "system"])
        vals.append([sub.loc[k, "auroc"] for k in settings])
    p = plus[plus["role"].str.startswith("Mem-RCA+")].set_index(["suite", "system"])
    fig, ax = plt.subplots(figsize=(7.16, 2.4))
    names = ["Mem-RCA (k-NN familiarity)", "Mahalanobis", "Energy", "MSP", "LOF", "Isolation Forest"]
    bars(ax, labels, names, vals, colors=[S[0], S[1], S[2], S[3], S[4], S[5]], label_series=())
    x = np.arange(len(settings))
    ax.scatter(x - 0.4 + 0.8 / 6 * 0.5, [p.loc[k, "auroc"] for k in settings], marker="D", s=14, color=INK, zorder=5,
               label="Mem-RCA+ (validation-selected)")
    ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
    ax.set_ylabel("Novelty AUROC")
    ax.legend(ncol=4, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.01))
    save(fig, "fig_novelty_detectors")


def fig_offsets() -> None:
    o = pd.read_csv(R / "anchor_offsets.csv")
    loc = pd.read_csv(R / "localisation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.3), gridspec_kw={"wspace": 0.3})
    for k, suite in enumerate(["RE2", "RE1", "RE3"]):
        sub = o[o["suite"].eq(suite)].groupby("offset_s")["auroc"].mean()
        axes[0].plot(sub.index, sub.values, marker="o", ms=4, lw=2, color=S[k], label=suite)
    axes[0].set_xlabel("Evidence window start − injection (s)")
    axes[0].set_ylabel("Novelty AUROC (mean of 3)")
    axes[0].set_ylim(0.4, 1.0)
    axes[0].axvline(0, color=INK2, lw=0.8, ls=":")
    axes[0].legend(fontsize=7)
    for k, ranker in enumerate(["agnostic LR", "largest shift", "BARO", "N-Sigma"]):
        sub = loc[loc["ranker"].eq(ranker)].groupby("offset_s")["hit_at_1"].mean()
        axes[1].plot(sub.index, sub.values, marker="o", ms=4, lw=2, color=[S[5], S[2], S[1], S[3]][k],
                     label="service-agnostic LR" if ranker == "agnostic LR" else ranker)
    axes[1].set_xlabel("Evidence window start − injection (s)")
    axes[1].set_ylabel("Root Hit@1 (mean of 9)")
    axes[1].set_ylim(0, 1.0)
    axes[1].axvline(0, color=INK2, lw=0.8, ls=":")
    axes[1].legend(fontsize=7)
    save(fig, "fig_anchor_offsets")


def fig_localisation() -> None:
    st = pd.read_csv(R / "localisation_stats.csv")
    st = st[st["system"].eq("all")]
    order = [("agnostic LR", "Service-agnostic LR", S[5]), ("BARO", "BARO", S[1]), ("N-Sigma", "N-Sigma", S[3]),
             ("largest shift", "Largest shift", S[2])]
    suites = ["RE2", "RE1", "RE3"]
    labels = ["RE2\nrep. 3", "RE1\nall", "RE3\nall"]
    vals, errs = [], []
    for r, _, _ in order:
        sub = st[st["ranker"].eq(r)].set_index("suite").loc[suites]
        vals.append(sub["hit_at_1"].to_numpy())
        errs.append(np.vstack([sub["hit_at_1"] - sub["ci_low"], sub["ci_high"] - sub["hit_at_1"]]))
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    bars(ax, labels, [o[1] for o in order], vals, errs, colors=[o[2] for o in order], label_series=(0,), ymax=1.1)
    ax.set_ylabel("Root Hit@1 (95% CI)")
    ax.legend(fontsize=6.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(fig, "fig_localisation_external")


def fig_root_vs_symptom() -> None:
    v = pd.read_csv(R / "view_ablation.csv")
    root = {"RE2": "pred", "RE1": "pred", "RE3": "shift"}
    v = v[v.apply(lambda r: r["root"] == root[r["suite"]], axis=1) & v["memory"].eq("prototype")]
    views = [("root row only", "Root row only", S[0]), ("global max", "Global max", S[2]),
             ("symptom signature only", "Non-root rows only", S[1])]
    settings = [(s, y) for s in ("RE2", "RE1", "RE3") for y in ("ob", "ss", "tt")]
    labels = [f"{s}\n{y.upper()}" for s, y in settings]
    vals = [[v[(v["suite"] == s) & (v["system"] == y) & (v["view"] == k)]["auroc"].iloc[0] for s, y in settings]
            for k, _, _ in views]
    fig, ax = plt.subplots(figsize=(7.16, 2.2))
    bars(ax, labels, [n for _, n, _ in views], vals, colors=[c for _, _, c in views], label_series=(), ymax=1.05)
    ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
    ax.set_ylabel("Novelty AUROC (prototype)")
    ax.legend(ncol=3, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.01))
    save(fig, "fig_root_vs_symptom")


def fig_holdout() -> None:
    orig = pd.read_csv("experiments/service_holdout/service_holdout_summary.csv")
    new = pd.read_csv(R / "localisation_holdout.csv")
    groups = [SYS[s] for s in ["ob", "ss", "tt"]]
    learned = orig[orig["status"].eq("unseen_root") & orig["method"].eq("learned_head")].set_index("system").loc[["ob", "ss", "tt"], "hit_at_1"]
    vals = [learned.to_numpy()]
    for r in ["agnostic LR", "BARO", "N-Sigma", "largest shift"]:
        vals.append(new[new["ranker"].eq(r)].set_index("system").loc[["ob", "ss", "tt"], "hit_at_1"].to_numpy())
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    bars(ax, groups, ["Learned localiser (per-service)", "Service-agnostic LR (learned)", "BARO", "N-Sigma",
                      "Largest shift (Mem-RCA)"], vals, colors=[S[0], S[5], S[1], S[3], S[2]], label_series=(0, 1))
    ax.set_ylabel("Hit@1 on held-out root services")
    ax.legend(fontsize=6.5, ncol=2, loc="lower left", bbox_to_anchor=(-0.05, 1.0))
    save(fig, "fig_holdout_localisers")


def fig_propagation() -> None:
    """True root vs the two predicted roots, forecasts at t0 on RE3 (pooled)."""
    settings = [("", "true root", "True root\n(bound)"), ("_lr", "predicted root", "Agnostic\nranker"),
                ("", "predicted root", "Largest-shift\nroot")]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.2), gridspec_kw={"wspace": 0.3})
    for a, metric in enumerate(["auroc", "c_index"]):
        vals, errs = [], []
        for method in ("PropagationNet", "graph table"):
            v, lo, hi = [], [], []
            for suffix, split, _ in settings:
                s = pd.read_csv(R / f"propagation_e2e{suffix}.csv")
                s = s[s["system"].eq("all") & s["start_s"].eq(0) & s["split"].eq(split) & s["method"].eq(method)]
                c = pd.read_csv(R / f"propagation_e2e{suffix}_ci.csv")
                c = c[c["split"].eq(split) & c["method"].eq(method)]
                v.append(float(s[metric].iloc[0]))
                lo.append(float(c[f"{metric}_ci_low"].iloc[0]))
                hi.append(float(c[f"{metric}_ci_high"].iloc[0]))
            vals.append(np.array(v))
            errs.append(np.vstack([np.array(v) - lo, np.array(hi) - v]))
        bars(axes[a], [x[2] for x in settings], ["PropagationNet", "Graph table"], vals, errs, colors=[S[0], S[1]],
             label_series=(0, 1))
        axes[a].axhline(0.5, color=INK2, lw=0.8, ls="--")
        axes[a].set_ylabel("AUROC, hit within 300 s" if metric == "auroc" else "C-index (onset order)")
    axes[0].legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    save(fig, "fig_propagation_e2e")


if __name__ == "__main__":
    for f in (fig_campaign, fig_detectors, fig_offsets, fig_localisation, fig_root_vs_symptom, fig_holdout,
              fig_propagation):
        try:
            f()
            print(f"{f.__name__}: ok")
        except FileNotFoundError as e:
            print(f"{f.__name__}: waiting for {e.filename}")
