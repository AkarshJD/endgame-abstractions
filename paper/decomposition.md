# Faithfulness Decomposition

## 3.1 Baseline Fidelity and Draw-Boundary Localisation

We evaluate geometric-feature decision tree classifiers (no clock information)
against the Syzygy oracle using 5-fold matched-pair cross-validation. Each fold
retrains the classifier from scratch on the same StratifiedKFold split.

**Per-class fidelity (baseline, KBNK — mean ± std over 5 folds):**

| Class | Fidelity |
|---|---|
| WIN  | 0.9997 ± 0.0001 |
| DRAW | 0.9724 ± 0.0015 |
| LOSS | 0.9954 ± 0.0001 |

*Note: Fidelity = per-class recall. Overall accuracy is not reported; see
Section 2.4 for why per-class recall is the correct metric here.*

**Error localisation:** Every misclassification involves the Draw boundary.
No Win↔Loss transitions are observed across any fold. This follows from the
labels, not from geometry: Syzygy WDL is scored from the side to move and the lone king can never win, so every win has White to move and every loss has Black to move. A tree that splits on side to move cannot
confuse them.

**Ordinal null check:** Under a uniform null over the six directional
mis-transitions (Win→Draw, Win→Loss, Draw→Win, Draw→Loss, Loss→Win, Loss→Draw),
four involve the Draw boundary, giving an expected draw-boundary rate of
4/6 ≈ 0.667. A permutation null (2000 permutations of the predicted labels
within the errors) gives 0.754 for KBNK, against an observed 1.000. Neither null
accounts for the side-to-move encoding above, so this check cannot show that the
concentration is more than a property of the labels. What remains to explain is
why DRAW recall is lower than WIN and LOSS recall.

---

## 3.2 The Leakage Exhibit: Why DTZ-as-Feature Is Circular

Before describing the correct test, we document a methodological failure mode
that produces a spurious result.

**The naive approach:** Add DTZ (Distance-to-Zeroing, a Syzygy-derived value)
as an explicit feature and retrain. Measure what fraction of draw-boundary errors
disappear — call this the "excluded-information share."

**Why this is circular:** WDL and DTZ are both computed from the same Syzygy
tablebase. WDL is functionally determined by the sign and magnitude of DTZ.
Adding DTZ as a feature to predict WDL is structurally equivalent to predicting
a number from a function of that same number. This is oracle leakage.

**The telltale signature:** Running this approach across three structurally
different endgames produces:

| Endgame | Excluded-info share (DTZ-as-feature) |
|---|---|
| KBNK | 1.000 ± 0.000 |
| KRK  | 1.000 ± 0.000 |
| KPK  | 1.000 ± 0.000 |

A flat ceiling at 1.000 across endgames with fundamentally different draw
mechanisms (bishop-knight geometry vs. stalemate vs. pawn blockade) is not a
finding — it is a leakage signal. In KRK, the 50-move rule plays no structural
role in draws (which arise from rook captures and stalemate), yet the "share" is
still 1.000.
The result is consistent regardless of the underlying causal structure because
the test is measuring oracle self-prediction, not information access.

**The correct test** does not feed DTZ or any clock-derived value to the model.
Instead, raw WDL codes are used as a label property after the fact.

---

## 3.3 Cursed-Position Enumeration: The Correct Test

**The mechanism under test:** The 50-move rule creates *cursed wins* (raw
Syzygy WDL = +1): positions that are theoretically winning but require more than
50 moves without a zeroing event to convert. Under tournament play, they are
draws. A model without clock information cannot distinguish them from clean wins
(raw WDL = +2). If draw-boundary errors concentrate on cursed positions, the
cause is the excluded clock state.

**The method:** After training, for every draw-boundary error, probe the raw WDL
code directly from the tablebase (using `probe_wdl()`, not `probe_dtz()`). This
yields ±1 or ±2 codes. Classify errors:

- **Type A:** oracle Win, predicted Draw. Clock-dependent if raw WDL = +1
  (a cursed win).
- **Type B:** oracle Draw, predicted Win or Loss. Never clock-dependent.
- **Type C:** oracle Loss, predicted Draw. Clock-dependent if raw WDL = −1
  (a blessed loss).

DTZ never enters as a model predictor at any point.

**Pre-condition: population cursed rate.** Before examining errors, enumerate
all positions in each endgame to establish the base rate of cursed/blessed
positions. A zero base rate means the mechanism cannot produce errors regardless
of what the model does.

| Endgame | Total positions probed | Cursed (±1) | Base rate |
|---|---|---|---|
| KBNK | 24,536,088 | **0** | 0.000000% |
| KRK  | 399,112    | **0** | 0.000000% |
| KPK  | 331,352    | **0** (DTZ ∈ [−20, 19]) | 0.000000% |

**The 50-move rule does not manifest in any of these three endgames.**

The structural reason: KBNK forced wins require at most ~66 halfmoves; KRK DTZ
never exceeds 32 halfmoves; KPK pawn advances are frequent zeroing
events, keeping DTZ ≤ 20 halfmoves. None of these reach the 100-halfmove
threshold (50 full moves) required for a cursed position.

**Consequence:** The cursed share of draw-boundary errors is exactly zero across
all three endgames and all five folds. All draw-boundary errors are geometric.
The clock hypothesis is falsified.

---

## 3.4 Are Geometric Errors Learnable? (RF Boundary Test)

Ruling out the clock as a cause does not identify the actual cause. Two
possibilities remain:

- **Model-class artifact:** The decision tree with `min_samples_leaf=50`
  underfits the draw-boundary geometry. A stronger learner on the same features
  would recover these positions.

- **Intrinsic boundary sensitivity:** Even a much stronger model class cannot
  learn the boundary from this feature set. The positions are genuinely hard
  under static geometric representation.

We test this by training a RandomForestClassifier (200 trees, same
`min_samples_leaf=50`) under the same matched-pair CV protocol and comparing
DRAW recall.

**Results (5-fold matched-pair CV, KBNK 2M positions):**

| Model | WIN fidelity | DRAW fidelity | LOSS fidelity |
|---|---|---|---|
| DecisionTree | 0.9997 ± 0.0001 | 0.9724 ± 0.0015 | 0.9954 ± 0.0001 |
| RandomForest | 0.9998 ± 0.0000 | 0.9788 ± 0.0007 | 0.9903 ± 0.0004 |
| Delta        | +0.0001         | **+0.0064**     | **−0.0051**     |

**DRAW recall delta (RF − DT): +0.0064** (marginal)

**Calibration shift or boundary learning?** The DRAW improvement of +0.64% is
coupled with a LOSS degradation of −0.51%, which could mean RF only shifts
predictions towards DRAW. If the boundary were learnable from the same features,
a model should improve DRAW without degrading LOSS. A single decision tree with
no leaf-size limit (`min_samples_leaf=1`, same folds) does that:

| Model | WIN fidelity | DRAW fidelity | LOSS fidelity |
|---|---|---|---|
| DecisionTree, `min_samples_leaf=1` | 0.9995 ± 0.0001 | 0.9781 ± 0.0007 | 0.9956 ± 0.0002 |

DRAW recall rises by +0.0058 and LOSS recall does not fall, so part of the
baseline's DRAW error comes from `min_samples_leaf=50`, not from the features.

**Overlap.** Of the baseline tree's DRAW errors, 49% ± 3% are also made by the
forest and 48% ± 2% by the unconstrained tree (mean ± sd over 5 folds). An
earlier draft put this at ~75%, estimated from the two error rates; the
measured overlap is lower.

**KPK** (one-off check, same CV). With all 331,352 positions, the unconstrained tree reaches 0.9986 DRAW
recall (baseline 0.9730) and removes 97% of the baseline tree's errors.

The remaining KBNK DRAW errors (about 2.2%) cannot yet be attributed to the
features: each fold trains on 1.6M of the 24.5M positions.

---

## 3.5 Cross-Endgame Summary

[RESULT: Table of baseline DRAW fidelity for KRK and KPK, once CV runs on those
endgames. Expected pattern: similar draw-boundary concentration, zero cursed
errors in all three, consistent RF delta direction.]
