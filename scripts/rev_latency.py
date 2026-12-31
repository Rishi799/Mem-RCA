"""Revision: per-incident latency and model size of each Mem-RCA stage (CPU, one thread pool).

Stages timed on 10 Train Ticket and 10 Online Boutique RE2 incidents (the largest and smallest
systems), median of the per-incident times:
  load        reading the incident's metrics from Parquet
  profile     metric-shift profile (8 types x services)
  localiser   the temporal-graph model over the first 120 s of 30 s windows (seed 42, fold 1)
  memory      fingerprint + familiarity + naming against a 20-incident memory
  discovery   HDBSCAN over a 30-incident NOVEL buffer
  forecast    PropagationNet: 30 hazard bins for every service
Output: experiments/revision/results/latency.csv
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import HDBSCAN

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
from extract_incident_features import case_features, load_model  # noqa: E402
from memrca.data.loader import load_case  # noqa: E402
from memrca.openworld.fingerprint import fingerprints, metric_shift_profile, root_sources  # noqa: E402
from memrca.openworld.memory import IncidentMemory  # noqa: E402
from memrca.propagation.dataset import DYNAMIC_NAMES, N_BINS, STATIC_NAMES  # noqa: E402
from memrca.propagation.model import PropagationNet, forecast  # noqa: E402


def timed(fn, *a, **k):
    t = time.perf_counter()
    r = fn(*a, **k)
    return r, (time.perf_counter() - t) * 1000.0


def main() -> None:
    torch.set_num_threads(4)
    device = torch.device("cpu")
    rows = []
    prop = pickle.loads(Path("experiments/propagation_forecast/incidents_re2.pkl").read_bytes())
    ckpt = torch.load("experiments/propagation_forecast/propagation_net.pt", map_location="cpu", weights_only=False)
    pnet = PropagationNet(len(STATIC_NAMES), len(DYNAMIC_NAMES))
    pnet.load_state_dict(ckpt["state"])
    pnet_params = sum(p.numel() for p in pnet.parameters())
    for system in ("tt", "ob"):
        feats = dict(np.load(f"experiments/open_world/features/seed42/fold1/{system}.npz", allow_pickle=False))
        model, services, scalers, edge, cfg = load_model(
            Path(f"experiments/temporal_graph_re2_grid/full/seed42/fold1/{system}/model.pt"), device)
        params = sum(p.numel() for p in model.parameters())
        roots = root_sources(feats)
        x = fingerprints(feats, "shift", "global_max", roots)
        train = feats["split"] == "train"
        memory = IncidentMemory("split", 1).fit(x[train], list(feats["fault"][train]))
        buffer = x[np.isin(feats["split"], ["test", "test_extra"])]
        cases = [c for c in feats["case"][feats["split"] == "test"]][:10]
        incs = [i for i in prop if i.system == system][:10]
        for name, inc in zip(cases, incs):
            case, t_load = timed(load_case, "data/raw", str(name))
            _, t_prof = timed(metric_shift_profile, case, [str(s) for s in feats["services"]])
            with torch.no_grad():
                _, t_loc = timed(case_features, model, services, scalers, edge, cfg, case, 120, device)
            xi = x[list(feats["case"]).index(name)][None]
            _, t_mem = timed(lambda v: (memory.best_similarity(v), memory.similarities(v).argmax(axis=1)), xi)
            _, t_disc = timed(lambda b: HDBSCAN(min_cluster_size=3).fit_predict(memory._embed(b)), buffer)
            with torch.no_grad():
                _, t_fc = timed(forecast, pnet, inc.static, inc.dynamic[0], inc.edge_index, 0, N_BINS,
                                DYNAMIC_NAMES.index("elapsed"))
            rows.append({"system": system, "services": len(services), "localiser_params": params,
                         "propagationnet_params": pnet_params, "load_ms": t_load, "profile_ms": t_prof,
                         "localiser_ms": t_loc, "memory_ms": t_mem, "discovery_ms": t_disc, "forecast_ms": t_fc})
        print(f"{system} done", flush=True)
    df = pd.DataFrame(rows)
    out = Path("experiments/revision/results")
    out.mkdir(parents=True, exist_ok=True)
    summary = df.groupby("system").median(numeric_only=True).reset_index()
    summary.to_csv(out / "latency.csv", index=False)
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
