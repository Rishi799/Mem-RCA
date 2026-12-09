# Revision log: from the first draft to the final paper

**Inputs:**
- the first draft: `deliverables/paper/main.tex`;
- its strict review: `deliverables/paper/strict_review.md`.

**Output:** the new paper in `deliverables/paper_v2/`.

The original project is unchanged. Every revision experiment lives in new files:
- `src/memrca/revision/`;
- `scripts/rev_*.py`;
- `experiments/revision/`;
- `docs/figures/revision/`.

## 1. Issue register

| ID | Reviewer issue | What was done | Evidence (script → result file) | Status |
|---|---|---|---|---|
| A1 | Oracle injection time used as the "alert" | Oracle timing stated as an assumption everywhere. Window shifted by −30…+60 s for every incident. An onset detector was tuned on RE2 and its capability reported. | `rev_extract_detected.py`, `rev_open_world.py --only offsets` → `anchor_offsets.csv`; `rev_tune_detector*.py` → `detector*_rule.json` | Addressed (sensitivity). Not solved: the detector is too weak for detector-anchored results. |
| A2 | No external baselines | Six OOD detectors on identical fingerprints: Mahalanobis, MSP, energy, k-NN, Isolation Forest, LOF. BARO scoring and N-Sigma localisers on every incident. | `rev_open_world.py --only detectors` → `novelty_detectors.csv`; `rev_localisation.py` → `localisation.csv` | Addressed. CIRCA, RCD, Eadro and Nezha not run. |
| A3 | RE3 confounded by recording campaign | Campaign control on 6 shared metric types: RE2 memory vs RE1 known types (campaign only) vs RE3 (campaign + type). Same-root subset added. | `rev_open_world.py --only campaign` → `campaign_control.csv` | Addressed. Campaign effect 0.53–0.68 vs 0.76–0.90. |
| A4 | PropagationNet evaluated with the true root | RE3 rebuilt around the predicted root, using two localisers. Bootstrap intervals and a paired C-index difference added. | `rev_propagation_e2e.py [--root-source lr]`, `rev_propagation_ci.py`, `rev_propagation_diff.py` → `propagation_e2e*.csv` | Addressed |
| B1 | Hold-out contribution overclaimed; not novel vs Buljić | Repositioned as complementary. "Zero by construction" stated. Added a service-agnostic learned ranker that keeps 0.86–0.93 on held-out roots. | `rev_localisation.py` → `localisation_holdout*.csv` | Addressed |
| B2 | Title and "memory networks" overclaim | New title. NTM and "memory networks" removed. Memory described as non-parametric k-NN plus prototypes. | `paper_v2/main.tex` | Addressed |
| B3 | Symptom masquerading asserted, not measured | Root-row-only vs non-root-only fingerprint ablation. Non-root rows are near or below chance (0.27–0.61). | `rev_open_world.py --only views` → `view_ablation.csv` | Addressed |
| B4 | "Pre-registered" not verifiable | Reworded: protocol fixed internally and committed together with the results (commit e22b9d9), not externally registered. | `git log` | Addressed (disclosed) |
| B5 | Only AUROC reported | OSCR, flagged-at-τ and kept-at-τ for every setting. Weak operating point stated in the text. | `memrca_plus.csv` | Addressed |
| B6 | Protocol incomplete | Exact split composition per suite, the aggregation method, and the reason the training budgets differ. | `paper_v2` §XI–XII | Addressed |
| B7 | No uncertainty or significance tests | Bootstrap CIs for novelty, localisation and propagation. H2 paired bootstrap: not significant (p = 0.065). McNemar tests for localisers. | `novelty_bootstrap.csv`, `localisation_stats.csv`, `propagation_e2e*_ci.csv` | Addressed |
| B8 | PropagationNet weakly supported | Presented with its ablation: graph attention adds nothing and live evidence carries the skill. Harrell C-index defined. | `paper_v2` §VIII, §XV | Addressed |
| B9 | Missing equations | Equations added for the profile, the views, familiarity, the GAT layer as implemented (self + callers), both losses, the ranker, the hazard likelihood, OSCR and the C-index. Algorithm box added. | `paper_v2` §VIII–IX | Addressed |
| B10 | Thin related work | 44 references (2021–2026 coverage). Gap claim narrowed to the documented search. | `REFERENCE_AUDIT.md` | Addressed; not a systematic review |
| B11 | Reference integrity | Every entry checked on Crossref or arXiv. Three wrong DOIs corrected. | `REFERENCE_AUDIT.md` | Addressed |
| C1 | Course code as affiliation | Removed. | | Department, emails and ORCIDs still to be added by the authors |
| C2 | AI use not disclosed | Disclosed in the Acknowledgment. | | Addressed |
| C3 | Console section | Removed. | | Addressed |
| C4 | Generic opening, uncited claims | Rewritten; the quantitative claim was removed. | | Addressed |
| C5 | Durations and metrics per suite | Table I recomputed from the data. | | Addressed |
| C6 | No hyperparameter table | Table II added. | | Addressed |
| C7 | Development anomaly AUROC | Dropped. | | Addressed |
| C8 | "–" in Table III | Table replaced. | | Addressed |
| C9 | "60 combinations overfitted" anecdote | Dropped. | | Addressed |
| C10 | Discovery stream per system; simulated engineer | Per-system numbers given. Simulated engineer stated in the text and in the Limitations. | | Addressed |
| C11 | Fig. 1 contradicted A4 | New figure. Root feeds PropagationNet, which is now evaluated. | | Addressed |
| C12 | Too many contributions | Five contributions, each with its own evidence. Console dropped. | | Partly: still five |

## 2. Code changes

- **New package:** `src/memrca/revision/detection.py`, containing:
  - the onset detector;
  - `shift_profile_at` (shifted evidence window).
- **New scripts:**

  | Script | Purpose |
  |---|---|
  | `rev_tune_detector.py`, `rev_tune_detector2.py` | Tune the onset detector on RE2 only |
  | `rev_extract_detected.py` | Shifted profiles, BARO and N-Sigma for 735 incidents |
  | `rev_open_world.py` | Detectors, bootstrap, campaign control, offsets, views |
  | `rev_memrca_plus.py` | Mahalanobis candidate (exploratory) |
  | `rev_localisation.py`, `rev_localisation_stats.py` | Localisers, hold-out, McNemar |
  | `rev_propagation_e2e.py`, `rev_propagation_ci.py`, `rev_propagation_diff.py` | PropagationNet with predicted roots |
  | `rev_latency.py` | Per-stage latency |
  | `rev_make_figures.py` | All revision figures |
  | `build_paper_docx.py` | Word version of the paper |

- **Tests:** `tests/test_revision.py` (4 tests). The suite passes: 30 tests.
- **Bug found and fixed during the revision:** `rev_localisation.py` first aligned RE1/RE3 services onto RE2's service list. A missing service then received service 0's score. The ranker is service-agnostic, so it now scores each suite's services directly. Effect: RE3 SS Hit@1 went from 0.43 to 0.80. The fix is disclosed in the paper.

## 3. Original vs revised headline claims

| Claim in the first draft | Revised claim |
|---|---|
| RE3 novelty AUROC 0.84/0.83/0.96 shows open-world recognition | Same numbers. A campaign control shows that 0.53–0.68 is reachable from campaign shift alone, and that 0.22–0.33 of the effect is attributable to fault novelty. |
| H2 supported (0.74 vs 0.72) | Point estimate only. CI of the difference [−0.006, 0.053], p = 0.065: not significant. |
| Anchoring fixes symptom masquerading | Masquerading measured. The gain comes from the (predicted) root row. On RE3 TT the "root" is usually wrong, so the evidence is "most-shifted service", not "true root". |
| Learned localiser 0.20/0.13/0.09 on held-out roots = shortcut | Kept, with the "by construction" caveat. A service-agnostic learned ranker keeps 0.88/0.93/0.86 and beats BARO and N-Sigma on RE1 and RE3. |
| PropagationNet C-index 0.64 vs 0.55 | With the predicted root: 0.61 vs 0.53–0.54. Paired difference +0.07 [0.01, 0.13]. The skill comes from live evidence. |
| "after the alert" | Oracle timing stated. Sensitivity: an early alert (−30 s) costs 0.04–0.16 AUROC. A late alert of 15 s costs nothing. |
