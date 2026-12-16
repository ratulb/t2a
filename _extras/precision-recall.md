---
layout: extra
title: "Precision & Recall"
order: 24
description: "The confusion matrix behind precision and recall, and when each matters."
---

# Precision & Recall

The one-line anchor:

- **Precision** = when the model says positive, how often is it right?
- **Recall** = of all the real positives, how many did it catch?

Everything else is elaboration.

## The confusion matrix

| | Actually Positive | Actually Negative |
|---|---|---|
| Predicted Positive | TP (true positive) | FP (false positive) |
| Predicted Negative | FN (false negative) | TN (true negative) |

Every metric is just a ratio of these four cells.

## The formulas

$$
\text{Precision} = \frac{TP}{TP+FP}
\qquad
\text{Recall} = \frac{TP}{TP+FN}
$$

- Precision denominator = everything flagged as positive (predicted positives).
- Recall denominator = everything that was actually positive (true positives + misses).

## The mnemonic

- **Precision** → predicted positives in the denominator: "of what was claimed, how much was real?"
- **Recall** → real positives in the denominator: "of what was real, how much was found?"

If the distinction is forgotten, ask: "Is the denominator what was predicted (precision) or what actually exists (recall)?"

## The mental model: the spam filter

A spam filter is built for an inbox with 100 spam emails. It catches 80 and lets 20 through. It also wrongly flags 10 real emails as spam.

- Precision = TP/(TP+FP) = 80/(80+10) = 0.89 → of the 90 emails flagged as spam, 80 were actually spam.
- Recall = TP/(TP+FN) = 80/(80+20) = 0.80 → of the 100 real spam emails, 80 were caught.

The intuition:

- **High precision, low recall:** only emails that are certainly spam get flagged. Many spam emails are missed, but no real email is wrongly deleted. Conservative.
- **High recall, low precision:** anything suspicious gets flagged. All the spam is caught, but half the real emails are flagged too. Aggressive.

The tradeoff is the whole point. Lowering the threshold flags more items, raising recall and lowering precision; raising it does the reverse. Both cannot be maximized at once, so the choice depends on which mistake is more expensive.

## Which error is worse?

- **Spam filter:** a false positive deletes a real email (bad) → favor precision.
- **Cancer screening:** a false negative misses a cancer (deadly) → favor recall.
- **Fraud detection:** depends on whether a blocked legitimate transaction (FP) or a missed fraud (FN) is worse; typically recall is favored on the first pass, with human review afterward.

The guiding question is: "Is a false positive or a false negative more costly here?" The answer determines which metric to optimize.

## F1: the combined score

$$
F1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}
$$

This is the harmonic mean, not the arithmetic mean: it is pulled toward the smaller of the two, so F1 is high only when both precision and recall are high. It is useful when a single number is needed and the classes are imbalanced, where accuracy is misleading.

## Related metrics

- **Accuracy** = (TP+TN)/everything. Misleading under class imbalance: a 99%-negative dataset gives 99% accuracy by always predicting negative, while recall is 0.
- **Sensitivity** = Recall. **Specificity** = TN/(TN+FP): "of the real negatives, how many were correctly cleared?"
- **Precision-Recall curve / AUC-PR**: better than ROC-AUC when positives are rare.
- **ROC-AUC**: threshold-independent, but optimistic under heavy imbalance.

## Self-test

| Question | Answer |
|---|---|
| Denominator of precision? | Everything predicted positive (TP+FP) |
| Denominator of recall? | Everything actually positive (TP+FN) |
| Cancer screening: optimize? | Recall (don't miss cases) |
| Spam filter: optimize? | Precision (don't delete real mail) |
| F1 uses which mean? | Harmonic (punishes imbalance between P and R) |
| Why is accuracy bad under imbalance? | Majority-class prediction scores high while recall is ~0 |

## Summary

Precision asks "how trustworthy are the positive predictions?" (TP/(TP+FP)). Recall asks "how many real positives were found?" (TP/(TP+FN)). They trade off against each other through the decision threshold, and the choice between them depends on whether a false positive or a false negative hurts more. F1 combines them with a harmonic mean when a single number is needed. Accuracy should never be trusted when classes are imbalanced.
