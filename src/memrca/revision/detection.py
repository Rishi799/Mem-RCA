"""Alert detection that never looks at the injection time.

The original fingerprints anchor the 120 s evidence window on the recorded injection time and
use everything before it as the normal reference. In operation neither is known. Here:

* the detector is calibrated on a fixed reference window at the start of each recording
  (``REFERENCE_S`` seconds; every RCAEval recording starts at least 360 s before its fault);
* a service's anomaly trace is the largest log-scaled robust z over its metrics against that
  reference, smoothed by a trailing median, exactly as in ``memrca.propagation.onsets``;
* the alert is the first second after the reference window at which some service stays above
  its threshold (reference maximum + margin, with a floor) for ``PERSISTENCE`` seconds;
* the fingerprint's normal period is everything before ``alert - GUARD_S`` and its evidence
  window is ``[alert, alert + horizon)``.

An alert before the injection is a false alarm and is kept as such (no correction is applied).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from memrca.data.loader import Case, metric_columns_by_service
from memrca.openworld.fingerprint import METRIC_ALIASES, METRIC_TYPES

REFERENCE_S = 240
PERSISTENCE = 5
MARGIN, FLOOR = 0.3, 0.8
GUARD_S = 10
CLIP_Z = 1e4


def _robust(base: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    q25, q50, q75 = base.quantile(0.25), base.quantile(0.5), base.quantile(0.75)
    scale = (q75 - q25) / 1.349
    scale = scale.where(scale > 1e-9, base.std())
    scale = scale.where(scale > 1e-9, (q50.abs() * 0.01).clip(lower=1e-6))
    return q50, scale


def detect_alert(case: Case, reference_s: int = REFERENCE_S, smooth: int = 5) -> dict:
    """Alert time (unix seconds) from a reference window at the start of the recording.

    Returns {"alert": t or None, "offset_s": t - inject (None if no alert), "service": first alerting service}.
    """
    metrics = case.metrics.sort_index()
    start = int(metrics.index.min())
    reference = metrics[metrics.index < start + reference_s]
    groups = metric_columns_by_service(metrics.columns)
    best_time, best_service = None, None
    for service, columns in groups.items():
        base = reference[columns].astype(float)
        if len(base.dropna(how="all")) < 30:
            continue
        q50, scale = _robust(base)
        z = ((metrics[columns].astype(float) - q50) / scale).clip(-CLIP_Z, CLIP_Z)
        trace = np.log10(1.0 + z.abs()).max(axis=1, skipna=True).rolling(smooth, min_periods=1).median()
        threshold = max(float(trace[trace.index < start + reference_s].max()) + MARGIN, FLOOR)
        after = trace[trace.index >= start + reference_s]
        run = 0
        for t, value in zip(after.index, after.to_numpy()):
            run = run + 1 if value >= threshold else 0
            if run == PERSISTENCE:
                onset = int(t) - PERSISTENCE + 1
                if best_time is None or onset < best_time:
                    best_time, best_service = onset, service
                break
    return {"alert": best_time, "offset_s": None if best_time is None else best_time - int(case.inject_time),
            "service": best_service}


def shift_profile_at(case: Case, services: list[str], alert: int, horizon: int = 120,
                     guard: int = GUARD_S, clip: float = 1e6) -> np.ndarray:
    """``metric_shift_profile`` with the evidence window anchored on ``alert`` instead of the injection,
    and the normal reference ending ``guard`` seconds before the alert."""
    metrics = case.metrics
    normal = metrics[metrics.index < alert - guard]
    faulty = metrics[(metrics.index >= alert) & (metrics.index < alert + horizon)]
    profile = np.full((len(services), len(METRIC_TYPES)), np.nan, dtype=np.float64)
    if normal.empty or faulty.empty:
        return profile
    groups = metric_columns_by_service(metrics.columns)
    type_index = {name: i for i, name in enumerate(METRIC_TYPES)}
    for s, service in enumerate(services):
        for column in groups.get(service, []):
            metric = METRIC_ALIASES.get(column.partition("_")[2], column.partition("_")[2])
            if metric not in type_index:
                continue
            before = normal[column].astype(float).dropna()
            after = faulty[column].astype(float).dropna()
            if len(before) < 5 or len(after) < 3:
                continue
            q25, q50, q75 = np.percentile(before, [25, 50, 75])
            scale = (q75 - q25) / 1.349
            if not np.isfinite(scale) or scale < 1e-9:
                scale = float(before.std())
            if not np.isfinite(scale) or scale < 1e-9:
                scale = max(abs(q50) * 0.01, 1e-6)
            z = float(np.clip((np.median(after) - q50) / scale, -clip, clip))
            value = float(np.sign(z) * np.log10(1.0 + abs(z)))
            current = profile[s, type_index[metric]]
            if np.isnan(current) or abs(value) > abs(current):
                profile[s, type_index[metric]] = value
    return profile
