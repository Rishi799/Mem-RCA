"""Interactive open-world session behind the Mem-RCA console (scripts/serve_console.py).

A session replays a stream of incidents against an incident memory:
  1. localise the root service and build the incident's fingerprint;
  2. compare it with every failure type in memory; below tau it is NOVEL;
  3. NOVEL incidents wait in a buffer; groups of similar ones (HDBSCAN) are proposed
     as candidate new failure types;
  4. the operator names a group and it is enrolled into memory, without retraining.
Everything shown comes from the same fingerprint, memory and threshold code that the
experiments use.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.cluster import HDBSCAN

from memrca.data.loader import load_case, metric_columns_by_service
from memrca.openworld.fingerprint import METRIC_ALIASES, METRIC_TYPES, fingerprints, root_sources
from memrca.openworld.memory import MEMORIES, NOVEL, IncidentMemory, parse_config

FORECAST_FAULTS = {"cpu", "mem", "disk", "delay", "loss", "socket"}
SEGMENT_NAMES = {"anchor": ["Root service", "Symptoms elsewhere (weighted)"],
                 "hybrid": ["Root service", "Symptoms elsewhere (weighted)", "Strongest symptom anywhere"],
                 "global_max": ["Strongest symptom anywhere"], "global_mean": ["Average over services"]}


def _softmax(v: np.ndarray) -> np.ndarray:
    e = np.exp(v - v.max())
    return e / e.sum()


# threshold rules for the NOVEL decision: name -> description shown in the console
THRESHOLDS = {"keep95": "keeps 95 % of known validation incidents (paper protocol)",
              "balanced": "maximises balanced accuracy in a pseudo-open-set check on known types"}


def majority(labels: list[str]) -> str:
    """Most common label; a tie goes to the one seen first, so that every run scores the same."""
    return Counter(labels).most_common(1)[0][0]


class ConsoleSession:
    def __init__(self, d: dict, config: str, stream: np.ndarray, raw_dir: str | Path | None = None,
                 title: str = "", min_cluster: int = 3, system: str = "",
                 threshold: str = "keep95") -> None:
        self.d, self.config, self.stream, self.title, self.system = d, config, np.asarray(stream), title, system
        self.last: dict | None = None
        self.raw_dir = Path(raw_dir) if raw_dir else None
        self.min_cluster = min_cluster
        self.space, self.pooling, memory_name = parse_config(config)
        self.roots = root_sources(d)
        self.root_source = self.pooling.rpartition("_")[2] if self.pooling.startswith(("anchor", "hybrid")) else None
        self.x = fingerprints(d, self.space, self.pooling, self.roots)
        split, fault = d["split"], d["fault"]
        self.memory = IncidentMemory(*MEMORIES[memory_name]).fit(self.x[split == "train"], list(fault[split == "train"]))
        if threshold not in THRESHOLDS:
            raise ValueError(f"Unknown threshold rule {threshold!r}; choose from {list(THRESHOLDS)}")
        self.threshold = threshold
        if threshold == "balanced":
            self.memory.calibrate_balanced(self.x[split == "train"], fault[split == "train"],
                                           self.x[split == "validation"], fault[split == "validation"])
        else:
            self.memory.calibrate(self.x[split == "validation"], keep_fraction=0.95)
        self.initial_types = list(self.memory.labels)
        # every incident stored in memory, with the type it is stored under (grows when types are enrolled)
        self.stored: list[tuple[int, str]] = [(int(i), str(fault[i])) for i in np.where(split == "train")[0]]
        # fixed 2-D map of the memory space (PCA of the stored incidents)
        z = self.memory._embed(self.x[split == "train"])
        self._centre = z.mean(axis=0)
        self._axes = np.linalg.svd(z - self._centre, full_matrices=False)[2][:2]
        self.position = 0
        self.buffer: list[int] = []
        self.candidates: list[dict] = []
        self.history: list[dict] = []
        self.enrolled: list[dict] = []
        self.aliases: dict[str, str] = {}  # enrolled name -> majority true type (for scoring only)
        self._next_candidate_id = 0

    # ---------- views ----------
    def _project(self, rows: np.ndarray) -> list[list[float]]:
        return ((self.memory._embed(rows) - self._centre) @ self._axes.T).round(4).tolist()

    def _ranking(self, i: int) -> dict:
        services = [str(s) for s in self.d["services"]]
        magnitude = np.nan_to_num(np.abs(self.d["shift"][i]), nan=0.0).max(axis=1)
        out = {"metric_shift": [{"service": services[j], "score": float(magnitude[j])}
                                for j in np.argsort(-magnitude)[:5]]}
        if "root_logits" in self.d:
            p = _softmax(np.asarray(self.d["root_logits"][i], dtype=float))
            out["learned"] = [{"service": services[j], "score": float(p[j])} for j in np.argsort(-p)[:5]]
        return out

    def _segments(self, i: int) -> list[dict]:
        base = self.pooling.rpartition("_")[0] if self.pooling.endswith(("_pred", "_shift", "_oracle")) else self.pooling
        names = SEGMENT_NAMES.get(base, [base])
        width = len(METRIC_TYPES)
        return [{"name": name, "values": np.nan_to_num(self.x[i][k * width:(k + 1) * width]).round(3).tolist()}
                for k, name in enumerate(names) if (k + 1) * width <= len(self.x[i])]

    def _series(self, i: int, service: str) -> dict | None:
        """The anchor service's most-shifted metric around the alert, for the incident chart."""
        if self.raw_dir is None or not (self.raw_dir / str(self.d["case"][i]) / "metrics.parquet").is_file():
            return None
        case = load_case(self.raw_dir, str(self.d["case"][i]))
        services = [str(s) for s in self.d["services"]]
        shift = np.nan_to_num(np.abs(self.d["shift"][i][services.index(service)]), nan=0.0)
        columns = metric_columns_by_service(case.metrics.columns).get(service, [])
        if not columns:
            return None
        wanted = METRIC_TYPES[int(shift.argmax())]
        column = next((c for c in columns if METRIC_ALIASES.get(c.partition("_")[2], c.partition("_")[2]) == wanted),
                      columns[0])
        window = case.metrics[column].astype(float)
        window = window[(window.index >= case.inject_time - 240) & (window.index < case.inject_time + 240)].dropna()
        step = max(1, len(window) // 240)
        window = window.iloc[::step]
        return {"metric": column, "t": (window.index - case.inject_time).astype(int).tolist(),
                "v": window.round(5).tolist()}

    def _all_series(self, i: int, service: str) -> list[dict]:
        """Every recorded metric for the origin service with normal vs faulty stats and downsampled series."""
        if self.raw_dir is None or not (self.raw_dir / str(self.d["case"][i]) / "metrics.parquet").is_file():
            return []
        case = load_case(self.raw_dir, str(self.d["case"][i]))
        columns = metric_columns_by_service(case.metrics.columns).get(service, [])
        services = [str(s) for s in self.d["services"]]
        shift_row = np.nan_to_num(np.asarray(self.d["shift"][i][services.index(service)], dtype=float), nan=0.0) if service in services else np.zeros(len(METRIC_TYPES))
        out = []
        for col in columns:
            raw_m = col.partition("_")[2]
            mtype = METRIC_ALIASES.get(raw_m, raw_m)
            s = case.metrics[col].astype(float)
            win = s[(s.index >= case.inject_time - 240) & (s.index < case.inject_time + 240)].dropna()
            if win.empty:
                continue
            before = win[win.index < case.inject_time]
            after = win[win.index >= case.inject_time]
            b_mean = float(before.mean()) if len(before) else None
            a_mean = float(after.mean()) if len(after) else None
            pct_chg = round(((a_mean - b_mean) / abs(b_mean)) * 100.0, 1) if (b_mean is not None and a_mean is not None and abs(b_mean) > 1e-9) else None
            z = float(shift_row[METRIC_TYPES.index(mtype)]) if mtype in METRIC_TYPES else 0.0
            step = max(1, len(win) // 160)
            ds = win.iloc[::step]
            out.append({
                "metric": col, "type": mtype, "before": round(b_mean, 4) if b_mean is not None else None,
                "after": round(a_mean, 4) if a_mean is not None else None, "pct_change": pct_chg,
                "z": round(z, 3), "times": round(self._times_normal(z), 1),
                "t": (ds.index - case.inject_time).astype(int).tolist(), "v": ds.round(5).tolist(),
            })
        out.sort(key=lambda r: -abs(r["z"]))
        return out

    def _service_matrix(self, i: int) -> list[dict]:
        """Signed log-z shifts for every service across all metric types, ordered by peak shift."""
        services = [str(s) for s in self.d["services"]]
        shift = np.nan_to_num(np.asarray(self.d["shift"][i], dtype=float), nan=0.0)
        peak = np.abs(shift).max(axis=1)
        order = np.argsort(-peak)
        return [{"service": services[j], "peak": round(float(peak[j]), 2),
                 "values": np.round(shift[j], 2).tolist()} for j in order if peak[j] > 1e-6 or j == order[0]]

    # ---------- explanations ----------
    @staticmethod
    def _times_normal(p: float) -> float:
        """Profile entries are sign(z) * log10(1 + |z|); z is the shift in units of the normal spread."""
        return float(np.sign(p) * (10 ** abs(p) - 1))

    def _row(self, i: int, service: str | None) -> np.ndarray:
        """Signed metric-shift row of one service of incident i (the largest-shift service if unknown)."""
        services = [str(s) for s in self.d["services"]]
        shift = np.nan_to_num(np.asarray(self.d["shift"][i], dtype=float), nan=0.0)
        j = services.index(service) if service in services else int(np.abs(shift).max(axis=1).argmax())
        return shift[j]

    def _stored_root(self, i: int) -> str:
        """Root of a stored (past, labelled) incident; for incidents whose root is not in the service list,
        the service with the largest shift."""
        services = [str(s) for s in self.d["services"]]
        root = str(self.d["root"][i])
        if root in services:
            return root
        shift = np.nan_to_num(np.abs(np.asarray(self.d["shift"][i], dtype=float)), nan=0.0)
        return services[int(shift.max(axis=1).argmax())]

    def _evidence(self, row: np.ndarray, top: int = 2) -> list[dict]:
        order = np.argsort(-np.abs(row))[:top]
        return [{"metric": METRIC_TYPES[k], "times": round(self._times_normal(row[k]), 1)} for k in order if abs(row[k]) > 1e-9]

    def _neighbours(self, i: int, origin: str, k: int = 3) -> list[dict]:
        """The k stored incidents closest to incident i in the memory's space (the memory made visible)."""
        z = self.memory._embed(self.x[i][None, :])[0]
        idx = np.array([s for s, _ in self.stored])
        sims = self.memory._embed(self.x[idx]) @ z
        here = self._row(i, origin)
        out = []
        for j in np.argsort(-sims)[:k]:
            s, label = self.stored[int(j)]
            root = self._stored_root(s)
            row = self._row(s, root)
            out.append({"case": str(self.d["case"][s]), "type": label, "similarity": round(float(sims[j]), 3),
                        "root": root, "evidence": self._evidence(row, 1),
                        "profile": np.round(row, 3).tolist(), "here": np.round(here, 3).tolist()})
        return out

    def _explain(self, i: int, origin: str, verdict: str, nearest: str) -> dict:
        """Why the memory decided what it did, in terms an engineer can check: the origin's strongest
        metric shifts, and how the same metrics usually behave at the root of the closest known pattern."""
        here = self._row(i, origin)
        members = [s for s, label in self.stored if label == nearest]
        typical = np.median(np.stack([self._row(s, self._stored_root(s)) for s in members]), axis=0) if members else np.zeros_like(here)
        if verdict == NOVEL:  # the metric that departs most from the closest pattern
            gap = int(np.argmax(np.abs(here - typical)))
        else:  # the metric both shift strongly, in the same direction: what they have in common
            gap = int(np.argmax(np.where(np.sign(here) == np.sign(typical), np.minimum(np.abs(here), np.abs(typical)), -1)))
        return {"origin": origin, "evidence": self._evidence(here, 2), "nearest": nearest, "novel": verdict == NOVEL,
                "contrast": {"metric": METRIC_TYPES[gap], "here": round(self._times_normal(here[gap]), 1),
                             "typical": round(self._times_normal(typical[gap]), 1), "stored": len(members)}}

    def _truth_correct(self, true_type: str, verdict: str) -> bool:
        """Right type (an enrolled name counts as the type most of its incidents had), or NOVEL
        when no type in memory stands for the incident's true type."""
        meaning = {label: self.aliases.get(label, label) for label in self.memory.labels}
        if true_type in meaning.values():
            return meaning.get(verdict) == true_type
        return verdict == NOVEL

    # ---------- actions ----------
    def peek_case(self) -> str | None:
        """The recording the next incident comes from, for the live replay (not shown to the user)."""
        return str(self.d["case"][int(self.stream[self.position])]) if self.position < len(self.stream) else None

    def next_incident(self) -> dict | None:
        if self.position >= len(self.stream):
            return None
        i = int(self.stream[self.position])
        self.position += 1
        names, best = self.memory.predict(self.x[i][None, :])
        sims = self.memory.similarities(self.x[i][None, :])[0]
        services = [str(s) for s in self.d["services"]]
        anchor = services[int(self.roots[self.root_source][i])] if self.root_source else None
        true_type = str(self.d["fault"][i])
        verdict = names[0]
        ranking = self._ranking(i)
        origin = anchor or (ranking.get("learned") or ranking["metric_shift"])[0]["service"]
        nearest = self.memory.labels[int(np.argmax(sims))]
        record = {
            "step": self.position, "index": i, "case": str(self.d["case"][i]),
            "verdict": verdict, "familiarity": float(best[0]), "tau": self.memory.tau, "threshold": self.threshold,
            "similar_types": sorted([{"type": t, "similarity": float(s)} for t, s in zip(self.memory.labels, sims)],
                                    key=lambda r: -r["similarity"]),
            "anchor": anchor, "ranking": ranking, "segments": self._segments(i),
            "explanation": self._explain(i, origin, verdict, nearest), "neighbours": self._neighbours(i, origin),
            "metric_types": METRIC_TYPES, "map": self._project(self.x[i][None, :])[0],
            "series": self._series(i, origin),
            "all_series": self._all_series(i, origin),
            "service_matrix": self._service_matrix(i),
            "truth": {"type": true_type, "root": str(self.d["root"][i]),
                      "known_at_start": true_type in self.initial_types,
                      "correct": self._truth_correct(true_type, verdict)},
        }
        self.history.append({k: record[k] for k in ("step", "index", "case", "verdict", "familiarity", "truth")})
        self.last = record
        if verdict == NOVEL:
            self.buffer.append(i)
            self._propose()
        return record

    def _propose(self) -> None:
        self.candidates = []
        if len(self.buffer) < self.min_cluster:
            return
        labels = HDBSCAN(min_cluster_size=self.min_cluster, copy=True).fit_predict(self.memory._embed(self.x[self.buffer]))
        for c in sorted(set(labels) - {-1}):
            members = [self.buffer[j] for j in np.where(labels == c)[0]]
            truth = [str(self.d["fault"][m]) for m in members]
            centre = self.x[members].mean(axis=0)
            width = len(METRIC_TYPES)
            root_part = np.nan_to_num(centre[:width])
            top = [METRIC_TYPES[k] for k in np.argsort(-np.abs(root_part))[:2]]
            self.candidates.append({
                "id": self._next_candidate_id, "members": [str(self.d["case"][m]) for m in members],
                "indices": members, "size": len(members), "signature": top,
                "truth_majority": majority(truth), "map": self._project(centre[None, :])[0],
            })
            self._next_candidate_id += 1

    def propagation_context(self) -> dict | None:
        """Root and fault type to condition the time-to-impact forecast of the latest incident on:
        the anchored (or top-ranked) root, and the memory's verdict when it is a known fault type."""
        if self.last is None:
            return None
        ranking = self.last["ranking"]
        root = self.last["anchor"] or (ranking.get("learned") or ranking["metric_shift"])[0]["service"]
        verdict = self.last["verdict"]
        return {"case": self.last["case"], "system": self.system, "root": root,
                "fault": verdict if verdict in FORECAST_FAULTS else None, "verdict": verdict}

    def enrol(self, candidate_id: int, name: str) -> dict:
        candidate = next(c for c in self.candidates if c["id"] == candidate_id)
        taken = {label.casefold() for label in self.memory.labels}
        name = name.strip()
        if not name:
            k = len(self.enrolled) + 1
            while f"new-type-{k}" in taken:
                k += 1
            name = f"new-type-{k}"
        if name.casefold() == NOVEL.casefold():
            raise ValueError(f"{name!r} is reserved for incidents that match no type; choose another name")
        if name.casefold() in taken:  # enrolling under it would replace the examples already stored
            raise ValueError(f"{name!r} is already in the pattern library; choose another name")
        self.memory.enrol(name, self.x[candidate["indices"]])
        self.stored += [(int(m), name) for m in candidate["indices"]]
        self.aliases[name] = candidate["truth_majority"]
        self.enrolled.append({"name": name, "size": candidate["size"], "at_step": self.position,
                              "truth_majority": candidate["truth_majority"]})
        self.buffer = [b for b in self.buffer if b not in candidate["indices"]]
        self._propose()
        return self.state()

    def state(self) -> dict:
        split, fault = self.d["split"], self.d["fault"]
        stored = np.where(split == "train")[0]
        verdicts = [h["verdict"] for h in self.history]
        correct = [h["truth"]["correct"] for h in self.history]
        types = [{"type": t, "stored": int(len(self.memory.examples[t])),
                  "enrolled": t not in self.initial_types} for t in self.memory.labels]
        return {
            "title": self.title, "config": self.config, "tau": self.memory.tau, "threshold": self.threshold,
            "position": self.position, "total": int(len(self.stream)),
            "kpis": {"processed": len(self.history), "recognised": sum(v != NOVEL for v in verdicts),
                     "novel": sum(v == NOVEL for v in verdicts), "enrolled": len(self.enrolled),
                     "types": len(self.memory.labels),
                     "open_set_accuracy": float(np.mean(correct)) if correct else None},
            "types": types,
            "map": {"stored": [{"xy": xy, "type": str(fault[i])} for xy, i in zip(self._project(self.x[stored]), stored)],
                    "prototypes": [{"xy": xy, "type": t} for xy, t in
                                   zip(((self.memory.prototypes - self._centre) @ self._axes.T).round(4).tolist(),
                                       self.memory.labels)],
                    "buffer": [{"xy": xy, "case": str(self.d["case"][i])} for xy, i in
                               zip(self._project(self.x[self.buffer]) if self.buffer else [], self.buffer)]},
            "buffer": [{"case": str(self.d["case"][i]), "truth": str(fault[i])} for i in self.buffer],
            "candidates": [{k: v for k, v in c.items() if k != "indices"} for c in self.candidates],
            "enrolled": self.enrolled,
            "history": self.history[-60:],
        }
