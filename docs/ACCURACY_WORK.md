# How we worked on accuracy in Mem-RCA

This document explains how the accuracy of Mem-RCA was measured and improved from Phase 1 to the end of Phase 2. It covers what worked, what did not, and the limits that remain.

Every number here comes from a result file in `experiments/`, and the source is named next to each table.

---

## 1. What "accuracy" means in this project

Mem-RCA does three jobs, so it has three accuracy measures:

| Job | Question it answers | Metric | Meaning |
|---|---|---|---|
| Root-cause localisation | Which service started the failure? | **Hit@1** | % of incidents whose true root service is ranked first |
| Unseen-failure recognition | Is this a known failure type or a new one? | **Novelty AUROC**; **balanced accuracy** at the threshold | AUROC: 0.5 = random, 1.0 = perfect. Balanced accuracy = (new failures caught + known failures kept) / 2 |
| Blast-radius forecasting | Which services will be hit next, and in what order? | **C-index** | 0.5 = random order, 1.0 = perfect order |

**Data:** the RCAEval benchmark (735 recorded failures on Online Boutique, Sock Shop and Train Ticket).
- **RE2** was used for development.
- **RE1** and **RE3** were held back and tested once.

So the RE1 and RE3 numbers are the honest ones.

---

## 2. Starting point: Phase 1 baseline

Phase 1 used a per-service Isolation Forest anomaly detector and ranked services by their anomaly score (`docs/PHASE1_HANDOFF.md`).

| | Hit@1 (RE2 test) |
|---|---|
| Metric-only ranking | 0.589 |
| + call-graph reranking | 0.593 |

The call graph added almost nothing, and there was no notion of "new failure type" at all.

---

## 3. Step-by-step accuracy work

### Step 1: Deep learned localiser (LSTM + graph attention)

**What we did**
- Gave each service its own LSTM over its metrics, with a mask for missing data.
- Added a directed graph-attention layer over the call graph and one root output per service.

**Result** (`experiments/temporal_graph_re2_grid`, `experiments/service_holdout`):

| | OB | SS | TT |
|---|---|---|---|
| Hit@1, root services seen in training | 0.99 | 0.92 | 0.97 |

This looked like a big jump from 0.59.

### Step 2: Checking whether that accuracy was real (service hold-out)

**What we did:** removed each root service from training in turn and tested on it.

**Result:**

| | OB | SS | TT |
|---|---|---|---|
| Hit@1, root service never seen in training | **0.20** | **0.13** | **0.09** |

**Lesson:** the model had mostly learned *which services are usually roots*, not how to find a root. Each RCAEval system has only five root services, so this shortcut scores very well. A recent preprint reached a similar conclusion about this benchmark (Buljić, 2026).

### Step 3: Service-agnostic root ranker (the main localisation fix)

**What we did**
- Replaced the per-service output with **one logistic regression that scores every service from its own 19 shift features**:
  - how much each of its 8 metric types changed (absolute and signed);
  - its largest change;
  - its rank among the incident's services;
  - its share of the incident's total change.
- Because the same weights score every service, the model cannot memorise service names.

**Result** (`experiments/revision/results/localisation_stats.csv`, `localisation_holdout.csv`):

| Hit@1 | RE1 (held back) | RE3 (held back) | Held-out root services (OB / SS / TT) |
|---|---|---|---|
| Per-service LSTM + attention | — | — | 0.20 / 0.13 / 0.09 |
| **Service-agnostic ranker** | **0.89** [0.85, 0.91] | **0.86** [0.78, 0.92] | **0.88 / 0.93 / 0.86** |
| BARO (published method) | 0.67 | 0.64 | 0.90 / 0.86 / 0.76 |
| N-Sigma (published method) | 0.66 | 0.70 | 0.90 / 0.86 / 0.78 |
| Largest metric shift (our learning-free rule) | 0.80 | 0.46 | 0.93 / 0.84 / 0.79 |

On both held-back suites the ranker beats BARO and N-Sigma. Exact McNemar tests give p < 0.0001 on RE1, and p = 0.0013 (vs BARO) and p = 0.024 (vs N-Sigma) on RE3.

**Bug fixed after the first run:** services missing from RE2's service list had been given another service's score. Fixing it raised RE3 Sock Shop from 0.43 to 0.80. The fix is disclosed in the paper.

### Step 4: Recognising new failure types (fingerprint + memory)

**What we did**
- Summarised each incident as a **metric-shift fingerprint**: how much each metric type changed in the 120 s after the fault.
- Compared that fingerprint with stored incidents (k-nearest-neighbour familiarity).
- Below a threshold τ, the incident is reported as NOVEL.
- Chose the fingerprint view per system with a **pseudo-open-set check**: each known type in turn pretends to be unseen, using training and validation data only.

**Result** (`experiments/revision/results/novelty_bootstrap.csv`):

| Novelty AUROC | OB | SS | TT |
|---|---|---|---|
| RE1 (new resource fault type) | 0.82 | 0.76 | 0.65 |
| RE3 (new code-level faults) | 0.84 | 0.83 | 0.96 |

### Step 5: Checking whether that accuracy was real (four controls)

An internal strict review found four ways the numbers could be inflated. We tested each one.

| Concern | Test | Finding |
|---|---|---|
| RE3 is also a different recording campaign | Campaign control: known fault types from another campaign | They score 0.53–0.68. So most of the RE3 signal (+0.22 to +0.33) is real novelty, but not all. |
| No standard methods for comparison | Six out-of-distribution detectors on the same fingerprints | Mem-RCA is on par with Mahalanobis (RE1 0.74 vs 0.74; RE3 0.88 vs 0.85). It beats energy, softmax, LOF and Isolation Forest on average. |
| Fault start time taken from the ground truth | Shift the evidence window by −30 to +60 s | 30 s early: RE3 AUROC 0.88 → 0.72. 15 s late: no loss. |
| The blast-radius model was given the true root | Re-test with the predicted root | C-index 0.64 → 0.61, still above the call-graph baseline (0.53–0.54). Paired gain +0.07 [0.01, 0.13]. |

We also measured **why** the method works. Fingerprints built only from the non-root services score 0.27–0.61 (near or below chance); the root service's row alone scores 0.64–0.97. Downstream symptoms of a new failure look like a known failure ("symptom masquerading"), so the signal is in the root service's own metrics.

### Step 6: Improving the decision threshold (the main recognition fix)

**Problem:** with the original rule, "τ keeps 95 % of known validation incidents", only 9–38 % of new RE1/RE2 failures were flagged. AUROC was reasonable, but the operating point was poor.

**What we did:** chose τ from the pseudo-open-set check so that it maximises balanced accuracy. This still uses training and validation data only.

**Result** (`experiments/accuracy/results/summary.csv`, `threshold_gain.csv`):

| Mean over systems | RE2 | RE1 | RE3 |
|---|---|---|---|
| New failures caught: old τ → new τ | 29 % → 68 % | 26 % → 67 % | 63 % → 89 % |
| Known failures kept: old τ → new τ | 90 % → 66 % | 90 % → 68 % | 88 % → 66 % |
| **Balanced accuracy: old τ → new τ** | **0.593 → 0.666** | **0.576 → 0.671** | **0.756 → 0.772** |
| Open-set accuracy: old τ → new τ | 0.456 → 0.635 | 0.562 → 0.622 | 0.606 → 0.683 |

Open-set accuracy counts an incident as right when a new failure is flagged NOVEL, or a known failure is accepted *and* named correctly.

**Paired gain in balanced accuracy:**
- RE1: +0.094, 95 % CI [0.033, 0.158]; better in 11 of 15 runs.
- RE2: +0.074, 95 % CI [0.051, 0.096]; better in 25 of 27 runs.
- RE3: 3 runs only, too few to conclude.

**Trade-off:** about one known incident in three is now sent to an engineer as NOVEL, instead of about one in ten. This is the better setting when missing a new failure costs more than reviewing a known one.

### Step 7: Ideas that did not improve accuracy

| Idea | Result |
|---|---|
| Anchor the fingerprint on the more accurate agnostic root | No gain. It found far more true roots (RE3: 0.76 → 0.92), but novelty AUROC fell slightly (RE1: 0.741 → 0.717), because the selection mostly chooses a view that ignores the root. |
| Root-anchored fingerprint everywhere (hypothesis H1) | Not supported on RE1 Train Ticket (0.59 vs 0.60 / 0.62). |
| Mahalanobis familiarity | Mixed: Train Ticket 0.79 → 0.89 and better on RE3, no gain on average on RE1. |
| Graph attention (localiser and PropagationNet) | No measurable gain. Hop distances already carry the call-graph information. |
| Per-system view selection beats fixed views (H2) | 0.74 vs 0.72, but not significant (p = 0.065). |
| Our own onset detector, so we would not need the true fault start time | Missed 57–68 % of faults; not usable yet. |

---

## 4. Summary: before and after

| | Before | After |
|---|---|---|
| Root Hit@1 on a root service never seen in training | 0.09–0.20 (per-service LSTM) | 0.86–0.93 (agnostic ranker) |
| Root Hit@1 on held-back suites | 0.80 / 0.46 (largest-shift rule; RE1 / RE3) | 0.89 / 0.86; beats BARO and N-Sigma |
| New failures caught at the threshold (RE1) | 26 % | 67 % |
| Balanced accuracy for new-vs-known (RE1) | 0.576 | 0.671 |
| Blast-radius ordering with a *predicted* root | not measured | C-index 0.61 vs 0.53–0.54 baseline |

---

## 5. Limitations that remain

1. **Known fault start time.** All headline numbers assume we know when the fault began. An alert 30 s early costs up to 0.16 AUROC.
2. **Trade-off at the threshold.** Catching more new failures means more known failures are sent for review (about 1 in 3).
3. **Exploratory, not confirmatory.** The ranker, the threshold rule and Mahalanobis were designed after the held-back results were known. Nothing was tuned on test data, but they still need a fresh test set to be confirmed.
4. **Transfer between environments is weak.** A memory built on one recording campaign names known types correctly only about half the time on another.
5. **One benchmark.** Three demo applications, five root services each, replayed (not live) telemetry, and an engineer simulated with true labels.
6. **Few runs on RE3.** Only 30 incidents per system and 3 runs, so RE3 differences have wide intervals.
7. **Missing baselines.** Causal methods (CIRCA, RCD) were not compared.

## 6. Next steps

1. Build a fault-start detector accurate to about 15 s, and report end-to-end results.
2. Make the fingerprint campaign-invariant by normalising against each environment's own baseline.
3. Let operators choose the threshold by the review budget they can afford.
4. Compare with CIRCA and RCD on the service hold-out.
5. Test on production incidents.

---

## 7. How to reproduce

```
python scripts/rev_extract_detected.py         # profiles, BARO / N-Sigma scores at each offset
python scripts/rev_localisation.py             # localisers and service hold-out
python scripts/rev_localisation_stats.py       # bootstrap intervals and McNemar tests
python scripts/rev_open_world.py               # detectors, bootstrap, campaign control, offsets, views
python scripts/rev_propagation_e2e.py --root-source lr ; python scripts/rev_propagation_ci.py
python scripts/acc_improve.py                  # agnostic anchor, Mahalanobis, new threshold rule
```

Related documents:
- `docs/REVISION_LOG.md`: every reviewer issue and its fix;
- `docs/ACCURACY_IMPROVEMENTS.md`: the threshold experiment in detail;
- `deliverables/paper_v2/`: the paper.
