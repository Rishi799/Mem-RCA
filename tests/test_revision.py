from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from memrca.data.loader import Case
from memrca.openworld.fingerprint import metric_shift_profile
from memrca.revision.detection import shift_profile_at


def synthetic_case() -> Case:
    """db is the root (CPU jumps at 300 s); api's latency follows 40 s later; front stays normal."""
    rng = np.random.default_rng(0)
    t = np.arange(0, 600)
    data = {f"{s}_{m}": 10 + rng.normal(0, 1, len(t)) for s in ("front", "api", "db") for m in ("cpu", "latency-90")}
    data["db_cpu"][t >= 300] += 60
    data["api_latency-90"][t >= 340] += 50
    return Case("demo", "db", "cpu", 1, 300, pd.DataFrame(data, index=pd.Index(t, name="time")))


class AnchorTests(unittest.TestCase):
    def test_profile_at_injection_matches_the_original_profile(self) -> None:
        case = synthetic_case()
        services = ["front", "api", "db"]
        original = metric_shift_profile(case, services)
        anchored = shift_profile_at(case, services, case.inject_time, guard=0)
        np.testing.assert_allclose(np.nan_to_num(anchored), np.nan_to_num(original))

    def test_late_anchor_contaminates_the_baseline(self) -> None:
        case = synthetic_case()
        on_time = shift_profile_at(case, ["db"], case.inject_time, guard=0)[0, 0]
        late = shift_profile_at(case, ["db"], case.inject_time + 60, guard=0)[0, 0]
        self.assertGreater(on_time, late)  # fault seconds in the baseline shrink the measured shift


class LocaliserTests(unittest.TestCase):
    def test_baro_and_nsigma_rank_the_injected_service_first(self) -> None:
        from rev_extract_detected import root_scores

        case = synthetic_case()
        baro, nsigma = root_scores(case, ["front", "api", "db"], case.inject_time)
        self.assertEqual(int(np.argmax(baro)), 2)
        self.assertEqual(int(np.argmax(nsigma)), 2)

    def test_agnostic_features_do_not_depend_on_service_order(self) -> None:
        from rev_localisation import service_features

        shift = np.random.default_rng(1).normal(size=(4, 5, 8))
        perm = [3, 0, 4, 1, 2]
        a = service_features(shift)[:, perm]
        b = service_features(shift[:, perm])
        np.testing.assert_allclose(a, b)


if __name__ == "__main__":
    unittest.main()
