---
layout: extra
title: "ROC & AUC"
order: 25
description: "Threshold-free evaluation: ROC curves and the AUC that summarizes them."
---

# ROC & AUC

ROC/AUC is a different lens on the same confusion matrix used by precision and recall. It is worth building from zero.

## Thresholds

A model does not output "spam / not spam". It outputs a score, e.g. P(spam) = 0.73. A threshold (say 0.5) then turns that score into a decision:

- score ≥ 0.5 → predict positive
- score < 0.5 → predict negative

Changing the threshold changes precision and recall: a lower threshold flags more, raising recall and lowering precision. Precision and recall describe one threshold; ROC/AUC describes all thresholds at once.

## The two new ingredients

ROC uses two rates, both normalized by the actual class size, which is the important structural difference from precision/recall:

$$
\text{TPR} = \frac{TP}{TP+FN} = \text{Recall} = \text{Sensitivity}
$$

$$
\text{FPR} = \frac{FP}{FP+TN} = 1 - \text{Specificity}
$$

So:

- TPR = "of the real positives, how many were caught?" (recall)
- FPR = "of the real negatives, how many were wrongly flagged?" (the false-alarm rate)

The new ingredient is FPR: it answers "how much collateral damage is done to the negatives?"

## The ROC curve

Plot TPR (y-axis) against FPR (x-axis) while sweeping the threshold from 1.0 down to 0.0.

- Threshold = 1.0 → nothing predicted positive → TPR=0, FPR=0 → bottom-left point.
- Threshold = 0.0 → everything predicted positive → TPR=1, FPR=1 → top-right point.
- Lowering the threshold in between traces a curve from bottom-left to top-right.

```text
TPR
1.0 ┤                    ╭──────
    │                ╭───╯
    │            ╭───╯
    │        ╭───╯
    │    ╭───╯
    │ ╭──╯
0.0 ┼─╯───────────────
    0.0                1.0  FPR
```

How to read it:

- **Top-left corner = perfect** (TPR=1, FPR=0: catch everything, flag nothing wrongly).
- **Diagonal line = random guessing** (TPR = FPR at every threshold, like a coin flip).
- **A curve bowing toward the top-left = good model**: it catches positives without many false alarms.

## AUC: the single number

AUC (area under the curve) is the area under the ROC curve, between 0 and 1.

| AUC | Meaning |
|---|---|
| 1.0 | Perfect separation |
| 0.5 | Random guessing (the diagonal) |
| < 0.5 | Worse than random (labels are flipped, or something is broken) |

The interpretation that makes it click:

> AUC = the probability that a randomly chosen positive gets a higher score than a randomly chosen negative.

AUC is a ranking metric: it asks whether the model ranks positives above negatives, independent of any threshold, which is why it is called threshold-independent. An AUC of 0.9 means that 90% of the time a random positive scores higher than a random negative.

## Why ROC-AUC is optimistic under heavy imbalance

FPR's denominator is TN + FP, i.e. all the negatives. When negatives are 99% of the data, TN is enormous, so even a large number of false positives produces a tiny FPR.

Concrete example: 1000 negatives and 10 positives. The model flags 50 negatives as positive (50 false alarms). FPR = 50/1000 = 0.05, which looks great on the ROC curve. But precision = TP/(TP+FP), and those 50 false positives tank precision if TP is small. The ROC curve cannot see this because it normalizes false positives by the huge negative pool.

Under class imbalance, then:

- ROC-AUC looks high (the FPR axis is compressed by the huge TN count).
- Precision is actually terrible (the FP count is large relative to TP).

That is what "optimistic" means: the ROC curve flatters the model because false positives are divided by a giant number.

## The Precision-Recall curve

Instead of TPR vs. FPR, plot Precision (y) vs. Recall (x) while sweeping the threshold.

Precision's denominator is TP + FP, only what was flagged, so false positives are not diluted by the TN pool. PR curves therefore show the damage from false positives honestly under imbalance.

| | ROC curve | PR curve |
|---|---|---|
| Y-axis | TPR (recall) | Precision |
| X-axis | FPR | Recall |
| Normalized by | Actual positives & actual negatives | Predicted positives (TP+FP) |
| Best for | Balanced classes | Rare positives (imbalance) |
| Baseline | Diagonal (AUC = 0.5) | Horizontal line at positive rate |
| Single number | ROC-AUC | AUC-PR (a.k.a. average precision) |

Rule of thumb:

- Balanced data → ROC-AUC is fine and standard.
- Rare positives (fraud, disease, anomaly, defect detection) → use AUC-PR. ROC-AUC will be misleadingly high.

## Why the PR baseline is not 0.5

The "random guessing" baseline for a PR curve is a horizontal line at the positive class prevalence (e.g. 1% positives → baseline AUC-PR ≈ 0.01), not 0.5. An AUC-PR of 0.3 on a 1%-positive dataset is therefore very good (30× better than random), even though it looks low. AUC-PR is not calibrated like ROC-AUC and should not be compared across datasets with different prevalence.

## Where everything sits

```text
                    ┌─────────────────────────────┐
                    │      Confusion Matrix       │
                    │   TP   FP                   │
                    │   FN   TN                   │
                    └──────────────┬──────────────┘
                                   │
              ┌────────────────────┼────────────────────┐
              ▼                    ▼                    ▼
      Precision & Recall     TPR & FPR            All thresholds
      (one threshold)        (one threshold)       (sweep threshold)
              │                    │                    │
              ▼                    ▼                    ▼
        P = TP/(TP+FP)        TPR = TP/(TP+FN)     ROC curve
        R = TP/(TP+FN)        FPR = FP/(FP+TN)     → ROC-AUC
              │                    │                    │
              └──────────┬─────────┘                    │
                         ▼                              │
                  PR curve → AUC-PR ◄───────────────────┘
                  (use under imbalance)
```

## Self-test

| Question | Answer |
|---|---|
| What does the ROC curve plot? | TPR (y) vs. FPR (x) across all thresholds |
| What is TPR? | Recall / sensitivity = TP/(TP+FN) |
| What is FPR? | FP/(FP+TN) = 1 − specificity |
| AUC in one sentence? | P(random positive scores higher than random negative) |
| AUC = 0.5 means? | Random guessing |
| Why is ROC-AUC optimistic under imbalance? | FPR divides FPs by the huge TN pool → false alarms look tiny |
| What is used instead when positives are rare? | Precision-Recall curve / AUC-PR |
| PR baseline? | The positive-class prevalence, not 0.5 |

## Summary

ROC plots TPR (= recall) against FPR (= FP/(FP+TN)) as the threshold is swept; AUC is the area under it, equal to the probability that a random positive outranks a random negative. It is threshold-independent and well suited to balanced data. When positives are rare, FPR is diluted by the huge negative pool, so ROC-AUC looks optimistically high while precision is actually poor. In that regime the Precision-Recall curve and AUC-PR should be used, with the positive prevalence as their baseline. Balanced → ROC-AUC. Rare positives → AUC-PR.

Three ideas make it click: FPR is the new ingredient, AUC is a ranking probability, and imbalance calls for the PR curve, not ROC.
