"""Evaluate alert detection followed by root ranking without oracle timing.

The alert rule is selected on RE2 by rev_tune_detector2.py. This script reads
that frozen rule and reports RE3 alert coverage, timing, and root top-1 accuracy.
Root ranking uses only the metric window starting at the detected alert.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
from memrca.data.loader import load_case, load_index, metric_columns_by_service  # noqa: E402
from memrca.revision.detection import shift_profile_at  # noqa: E402
from rev_tune_detector2 import alert_index, service_excess  # noqa: E402


def evaluate_case(raw: str, name: str, rule: dict) -> dict:
    case = load_case(raw, name)
    excess, _ = service_excess(case)
    index = alert_index(excess, rule["margin"], int(rule["persistence"]),
                        int(rule["min_services"]))
    row = {"case": name, "suite": name[:3].upper(), "system": name[3:5],
           "true_root": case.root_cause, "alert": None, "offset_s": np.nan,
           "predicted_root": None, "root_correct": np.nan}
    if index is None:
        return row
    alert = int(case.metrics.index[index])
    services = list(metric_columns_by_service(case.metrics.columns))
    profile = shift_profile_at(case, services, alert)
    magnitudes = np.nan_to_num(np.abs(profile), nan=0.0).max(axis=1)
    predicted = services[int(magnitudes.argmax())]
    row.update(alert=alert, offset_s=alert - int(case.inject_time),
               predicted_root=predicted, root_correct=int(predicted == case.root_cause))
    return row


def summarise(rows: pd.DataFrame) -> dict:
    detected = rows[rows["alert"].notna()]
    timely = detected[detected["offset_s"].between(0, 119)]
    return {"cases": len(rows), "alerted": len(detected),
            "miss_rate": float(rows["alert"].isna().mean()),
            "early_alert_rate": float((rows["offset_s"] < 0).mean()),
            "timely_alert_rate": len(timely) / len(rows),
            "median_timely_delay_s": float(timely["offset_s"].median()) if len(timely) else None,
            "root_top1_alerted": float(detected["root_correct"].mean()) if len(detected) else None,
            "root_top1_timely": float(timely["root_correct"].mean()) if len(timely) else None,
            "joint_timely_root_rate": float(timely["root_correct"].sum() / len(rows))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--rule", default="experiments/revision/detector2_rule.json")
    parser.add_argument("--out", default="experiments/revision/results/detected_pipeline")
    parser.add_argument("--suite", default="RE3", choices=["RE1", "RE2", "RE3"])
    args = parser.parse_args()
    rule = json.loads(Path(args.rule).read_text())
    index = load_index(args.raw)
    cases = index.loc[index["suite"].eq(args.suite), "case"]
    rows = []
    for n, case in enumerate(cases, 1):
        rows.append(evaluate_case(args.raw, str(case), rule))
        if n % 10 == 0:
            print(f"evaluated {n}/{len(cases)}", flush=True)
    results = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out.with_suffix(".csv"), index=False)
    summary = {"suite": args.suite, "rule": {k: rule[k] for k in ("margin", "persistence", "min_services")},
               "overall": summarise(results),
               "by_system": {name: summarise(group) for name, group in results.groupby("system")}}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
