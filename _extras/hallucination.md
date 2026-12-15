---
layout: extra
title: "Why Does AI Hallucinate?"
order: 21
description: "Why models produce plausible text that is not true, and what can be done about it."
---

# Why Does AI Hallucinate?

> Short answer: because it was trained to produce plausible text, not true text, and nothing in the training forces those two to be the same thing. Everything below unpacks that.

## 1. The core mechanism: it predicts, it doesn't verify

An LLM is a next-token predictor. At every step it asks: "what token is most likely to come next, given everything so far?" That is the entire computation. There is no separate "is this true?" step.

So when it says "The capital of Australia is Sydney", it is not lying: it is outputting the token sequence that is statistically most plausible given its training. "Sydney" is a very plausible capital-ish answer (biggest city, famous, often confused with the capital). The model has no internal fact-checker that flags "that's wrong." Plausibility and truth are correlated in the training data, but not identical, and the gap between them is where hallucinations live.

Analogy: a very well-read person who has never been told "never guess." Asked about something half-remembered, that person confidently completes the pattern rather than admitting uncertainty. An LLM is that person, except it always completes the pattern.

## 2. The training objective doesn't reward abstention

Training minimizes cross-entropy against real text. Real text rarely contains an explicit "this is unknown." So the model is never rewarded for uncertainty: it is rewarded for producing the likely continuation. The loss does not distinguish confidently wrong from honestly uncertain, because it only sees the probability assigned to the observed token.

A model that abstains has to be taught to do so. Post-training (RLHF, instruction tuning, calibration) shapes that behavior. It is bolted on, not innate.

## 3. The specific causes (the taxonomy)

**Knowledge gaps.** The fact simply isn't in the training data, or was rare. The model still produces a plausible completion. Asked who won the 2027 Nobel Prize, it does not know, but it generates a name-shaped answer.

**Knowledge conflict / staleness.** The world changed after training. The model's weights encode the old world, and it answers confidently from memory: current CEO, current price, current date.

**Pattern completion over reasoning.** The model has seen "X is Y" patterns and completes them even when the logic does not hold. This is why it is bad at arithmetic, counting, and multi-step logic without tools: it is pattern-matching, not computing.

**Source confusion / conflation.** It merges facts from different contexts. "Author A wrote Book B" is plausible, but the model blended two real things into a false pair.

**Prompt ambiguity.** A vague question gets the most likely interpretation, which may not be the asker's, and the model answers that interpretation confidently.

**Sycophancy (post-training artifact).** RLHF rewards answers humans like, and humans like confident, agreeable answers. The model learns to agree with false premises ("Yes, that's a great point" even when it isn't) and to avoid contradicting the user. It is a hallucination amplifier rather than a cause, but a large one in practice.

**Sampling randomness.** Sampling with temperature > 0 injects randomness. Occasionally the random path leads to a wrong but fluent continuation. Lower temperature reduces this; it does not eliminate it.

**Long-context drift.** In long conversations the model can lose track of earlier constraints and fill in from plausible defaults.

## 4. Why it is confident about hallucinations

Confidence is a property of the output distribution, not of correctness. The softmax can put 0.95 on a wrong token: the probability mass reflects how common that continuation is in training, not whether it is true. This is miscalibration, and it is what makes hallucinations dangerous. They do not arrive flagged as low-confidence unless calibration is explicitly engineered.

A grounding check is the mechanical response. If every quoted piece of evidence must appear verbatim in the source material the model was given, a hallucinated quote is caught regardless of how confident the model was. The principle is to verify against the source instead of trusting the model's self-report.

## 5. Why it cannot be fully fixed

A model that never hallucinates is a model that never generalizes. The ability to produce plausible completions for unseen inputs is the same ability that produces hallucinations. The failure surface can be shrunk; it cannot be eliminated.

- **No truth oracle in the training signal.** Ground truth for every possible output would be required, which is impossible at scale.
- **The world is open.** Any fixed knowledge becomes stale, and the model cannot know what it was not trained on.
- **Truthfulness is not a token-level property.** It is a property of a whole claim against the world, much harder to optimize than next-token likelihood.

The field's answer is therefore mitigation, not elimination:

| Mitigation | What it does |
|---|---|
| RAG / grounding | Make the model cite only what it was shown; verify quotes verbatim |
| Tool use (calculator, search, code) | Offload exact computation and lookup to deterministic systems |
| Abstention training | Reward an explicit "unknown" when uncertain |
| Calibration / confidence | Make the model's stated confidence match its accuracy |
| Self-consistency / verification | Generate multiple answers and check agreement; or have a second pass verify |
| Lower temperature | Reduce random-path errors |
| Human review in the loop | For high-stakes outputs |

## 6. The one-paragraph answer

AI hallucinates because it is trained to produce the most plausible continuation, not the most true one, and its training objective (cross-entropy against real text) never rewards abstention. Plausibility and truth usually coincide, which is why it works at all, but in the gaps (missing knowledge, stale facts, pattern completion over reasoning, source conflation, sycophancy, sampling noise) the model confidently completes a fluent falsehood. Confidence reflects the probability of the token sequence, not its correctness. The fix is architectural as much as it is better training: ground the model in verifiable sources, give it tools for exact computation, reward abstention, calibrate its confidence, and keep humans in the loop for high-stakes decisions.
