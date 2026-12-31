# Accuracy improvements (exploratory)

**Script:** `scripts/acc_improve.py`
**Results:** `experiments/accuracy/results/` (`summary.csv`, `by_run.csv`, `threshold_gain.csv`)

**Status: exploratory.** These variants were designed after the RE1/RE3 results were known. Every choice in them was made using train/validation incidents of known types only, but none of it is confirmatory.

## What was tried

Each variant is selected and calibrated without test incidents.

| Variant | Change |
|---|---|
| original | The protocol's Mem-RCA: learned-localiser root (RE1/RE2) or largest-shift root (RE3), k-NN familiarity |
| + agnostic root | The same candidates, anchored on the service-agnostic ranker. The ranker is trained on the set's train + validation incidents. |
| + agnostic root + Mahalanobis | The same, with a Mahalanobis familiarity added to the candidates |

Two threshold rules were applied to every variant:
- **keep95:** τ = 5th percentile of validation familiarity. This is the original rule.
- **pseudo:** τ maximises balanced accuracy, (unseen flagged + known kept) / 2, in the pseudo-open-set check on train/validation. In that check, each known type in turn plays the unseen type.

## Results

Means over systems. The RE2 numbers are optimistic because RE2 was the development suite.

| | RE2 | RE1 | RE3 |
|---|---|---|---|
| Novelty AUROC, original | 0.725 | 0.741 | 0.876 |
| Novelty AUROC, + agnostic root | 0.715 | 0.717 | 0.861 |
| Novelty AUROC, + agnostic root + Mahalanobis | 0.757 | 0.738 | 0.860 |
| Unseen flagged, keep95 → pseudo (original) | 0.29 → 0.68 | 0.26 → 0.67 | 0.63 → 0.89 |
| Known kept, keep95 → pseudo (original) | 0.90 → 0.66 | 0.90 → 0.68 | 0.88 → 0.66 |
| Balanced accuracy, keep95 → pseudo (original) | 0.593 → 0.666 | 0.576 → 0.671 | 0.756 → 0.772 |
| Open-set accuracy, keep95 → pseudo (original) | 0.456 → 0.635 | 0.562 → 0.622 | 0.606 → 0.683 |

Open-set accuracy counts an incident as right when it is an unseen incident flagged NOVEL, or a known incident accepted and typed correctly.

**Paired gain of the pseudo threshold, original variant.** Bootstrap over runs.
- **RE2:** balanced accuracy +0.074 [0.051, 0.096]; better in 25 of 27 runs.
- **RE1:** balanced accuracy +0.094 [0.033, 0.158]; better in 11 of 15 runs. Open-set accuracy +0.059 [0.013, 0.107].
- **RE3:** only 3 runs, too few to conclude.

## Conclusions

1. **The threshold rule was the main accuracy problem.** Choosing τ with the pseudo-open-set check flags about two-thirds of unseen failures instead of about a quarter. It improves balanced and open-set accuracy in every suite.
   - **The cost is explicit:** about a third of known incidents are now sent for review as NOVEL instead of about a tenth.
   - **Use:** this is the better default when missing a new failure is costlier than reviewing a known one.
2. **Anchoring on the more accurate root does not improve novelty detection.** It finds far more true roots on RE3 (0.76 → 0.92), but AUROC falls slightly. The per-system selection mostly picks the global-max view, which does not use the root.
3. **Mahalanobis familiarity helps on RE2 Train Ticket** (0.79 → 0.89) **and RE3 OSCR, but not on average on RE1.**

## Follow-up 1: root-row fingerprint on the agnostic root (negative result)

**Script:** `scripts/acc_root_row.py`. **Results:** `experiments/accuracy/results/root_row_{summary,by_run}.csv`.

The view ablation showed that the predicted root's own profile row carries most of the novelty signal, and the service-agnostic ranker finds far more true roots. We therefore tested a fingerprint made of the agnostic root's row only, alone, concatenated with global max, or added to the protocol candidates. As before, the view is chosen per system by the pseudo-open-set check on train and validation incidents only.

| Mean novelty AUROC | RE2 (dev.) | RE1 | RE3 |
|---|---|---|---|
| original | 0.725 | **0.741** | 0.876 |
| root row (agnostic) | **0.771** | 0.720 | 0.848 |
| root row + global max (agnostic) | 0.736 | 0.725 | **0.894** |
| all candidates (agnostic) | 0.743 | 0.720 | 0.841 |
| root row (true root, upper bound) | 0.791 | 0.740 | 0.866 |

- **RE2 gain is optimistic.** The RE2 gain (+0.05) does not carry over to the held-back RE1, where the original is best.
- **A correct root does not help on RE1.** Even with the true root, the root row reaches only 0.740 on RE1. The limit there is not root accuracy.
- **RE3 gain is too small to trust.** Root row + global max raises RE3 to 0.894 (+0.02), but that rests on three runs.
- **Decision:** not adopted.

## Follow-up 2: balanced threshold in the code and console

`IncidentMemory.calibrate_balanced` (in `src/memrca/openworld/memory.py`) implements the pseudo-open-set threshold. On real incident sets it reproduces the τ of `scripts/acc_improve.py` exactly, which was checked on eight RE1 runs. Two unit tests cover it.

The console has a **Threshold** selector in the header:
- **Balanced** (default) uses the new rule.
- **Strict (95 %)** uses the paper protocol.

Full replays through the console API (correct = right type, or NOVEL for an unseen type):

| Scenario | Strict: unseen flagged / known kept / correct | Balanced: unseen flagged / known kept / correct |
|---|---|---|
| RE1 Online Boutique, new type CPU | 3/25 · 38/40 · 39/65 | 9/25 · 32/40 · 41/65 |
| RE1 Train Ticket, new type CPU | 7/25 · 31/40 · 31/65 | 21/25 · 15/40 · 35/65 |
| RE3 Train Ticket, code-level faults | 29/30 · 27/30 · 50/60 | 29/30 · 24/30 · 47/60 |
| RE2 Online Boutique, fold 1 | 10/30 · 18/20 · 24/50 | 25/30 · 14/20 · 37/50 |

The paper's tables still use the strict rule. The balanced rule remains exploratory until it is confirmed on a fresh split or dataset.
