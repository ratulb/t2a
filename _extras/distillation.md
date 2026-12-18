---
layout: extra
title: "LLM Distillation: How a Large Model Teaches a Smaller One"
order: 28
description: "Knowledge distillation for LLMs: soft targets, temperature, KL loss, response-based vs logit-based methods, and limits."
---

# LLM Distillation: How a Large Model Teaches a Smaller One

## The Short Answer

Knowledge distillation trains a smaller **student** model to reproduce the behavior of a larger, more capable **teacher** model. The teacher provides the supervision — generated answers, probability distributions, internal representations, or preferences — and the student updates its own parameters to match. The result is a model that is cheaper and faster to run than the teacher while retaining a useful portion of its capability, especially within the domain covered by the distillation data.

## Part 1: Why Distillation Exists

A large teacher model and a small student model differ mainly in cost:

| | Teacher | Student |
|---|---|---|
| Parameters | Billions (e.g. 70B) | Far fewer (e.g. 3B) |
| Inference cost | High | Low |
| Hardware needed | Substantial | Modest |
| Capability | Stronger reasoning and language ability | Weaker without targeted training |

Training a small model from scratch to match a large one would require large amounts of data, substantial compute, and extensive experimentation. Distillation is an alternative route: the teacher generates learning signals, and the student trains on them. The student is not copying individual answers so much as learning to reproduce the teacher's behavior.

## Part 2: Background — How an LLM Predicts

An LLM predicts the next token. A token is a unit of text: a word, part of a word, punctuation, or another textual unit. At each position the model produces a probability distribution over the vocabulary. For the prefix "The capital of France is", an illustrative distribution is:

| Possible next token | Probability |
|---|---|
| Paris | 0.90 |
| Lyon | 0.03 |
| London | 0.01 |
| Berlin | 0.01 |
| Other tokens | 0.05 |

The model does not store a fact lookup for "Paris". It has learned statistical patterns in language and uses its neural network to produce this distribution; a decoding strategy then selects a token, the context is extended, and generation continues.

The key point for distillation: a teacher provides far more than the token it selects. It provides the entire probability distribution — and that distribution is the foundation of classical knowledge distillation.

## Part 3: Hard Targets Versus Soft Targets

Given the question "What is the capital of France?", a teacher might produce:

| Answer | Teacher probability |
|---|---|
| Paris | 90% |
| Lyon | 5% |
| London | 3% |
| Berlin | 2% |

**Hard targets** keep only the final answer ("Paris") and discard the rest. The student receives a prompt and an expected answer — ordinary supervised learning on a target label. The relative plausibility of the incorrect alternatives is thrown away.

**Soft targets** give the student the full distribution. The student learns that Paris is overwhelmingly likely, Lyon is a plausible French city, and London and Berlin are less plausible alternatives. The teacher is communicating more than the correct answer: information about how alternatives relate to one another. That additional information is called **dark knowledge**, a term popularized by Hinton, Vinyals and Dean in [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) (2015).

## Part 4: Logits, Softmax, and Temperature

Before probabilities, an LLM produces numerical values called **logits** — raw scores assigned to every possible next token. Softmax converts logits $$z_i$$ to probabilities:

$$
P_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

The resulting probabilities sum to 1. In practice the vocabulary exceeds 50,000 tokens, so the teacher produces a distribution over thousands of candidates, not four.

### The temperature trick

A confident teacher distribution is sharp: Paris dominates. Raising the temperature $$T$$ softens it and exposes the relative preferences among alternatives:

$$
P_i^{(T)} = \frac{\exp(z_i/T)}{\sum_j \exp(z_j/T)}
$$

- $$T = 1$$: the original distribution.
- $$T > 1$$: a softer distribution.
- $$T < 1$$: a sharper distribution.

| Token | Original | Higher temperature |
|---|---|---|
| Paris | 90% | 55% |
| Lyon | 5% | 20% |
| London | 3% | 15% |
| Berlin | 2% | 10% |

(Temperature-adjusted figures are illustrative.) The student sees the teacher's relative preferences instead of only the dominant answer. This is a central mechanism in classical knowledge distillation.

## Part 5: The Training Loop

For each training prompt, the teacher produces a target distribution and the student produces its own predicted distribution. The two are compared, a loss measures their difference, and backpropagation updates the student:

1. The student receives a training prompt and performs a forward pass.
2. Logits and probabilities are produced.
3. Predictions are compared with the teacher's targets; a loss is calculated.
4. Gradients flow backward through the student; an optimizer updates its weights.
5. The process repeats over many examples.

The teacher's parameters remain frozen. The teacher does not participate in backpropagation; its role is to provide targets.

### Measuring the difference: KL divergence

The standard measure of difference between two probability distributions is **KL divergence** (Kullback–Leibler):

$$
D_{KL}(P_T \parallel P_S) = \sum_i P_T(i) \log \frac{P_T(i)}{P_S(i)}
$$

where $$P_T$$ is the teacher's distribution and $$P_S$$ is the student's. Training minimizes this difference: the student's predictions are made to resemble the teacher's.

## Part 6: Sequences, Not Single Tokens

Real LLM distillation operates on sequences. The teacher generates a continuation token by token, and at each position supplies a distribution conditioned on the prefix so far; the student learns to reproduce those distributions at successive positions. The process is autoregressive, matching how the student will be used.

The teacher can supply supervision in two forms:

- **Generated text**: the teacher's answer becomes the student's training sequence.
- **Distributions or logits**: the probability distribution (or logits) at each next-token position, which is richer supervision per token.

## Part 7: The Training Objective

A common objective combines two losses:

**Distillation loss** — match the teacher's (usually temperature-softened) distribution:

$$
L_{\text{KD}} = T^2 D_{KL}\left(P_T^{(T)} \parallel P_S^{(T)}\right)
$$

The $$T^2$$ factor compensates for the change in gradient scale caused by temperature.

**Hard-label loss** — learn the expected token with ordinary [cross-entropy]({{ '/extras/crossentropy/' | relative_url }}):

$$
L_{\text{CE}} = -\sum_i y_i \log P_S(i)
$$

where $$y_i$$ marks the correct target token. Combined:

$$
L = \alpha L_{\text{KD}} + (1-\alpha) L_{\text{CE}}
$$

where $$\alpha$$ weights the teacher's distribution against the hard targets. This formulation is common, not mandatory: many LLM distillations use only one of the two terms.

## Part 8: Four Ways to Distill an LLM

### 8.1 Logit-based distillation

The classical form described above: the teacher provides logits or probability distributions, and the student matches them at each position. The student receives richer, token-level supervision than a final answer contains. The constraint is access — logits or full distributions must be available from the teacher, and many commercial APIs do not expose them.

### 8.2 Response-based distillation

The dominant modern form: the teacher generates answers (text only), and the student is trained on prompt–response pairs with ordinary [supervised fine-tuning]({{ '/extras/sft/' | relative_url }}). No logit access is required, which makes the method applicable to API-only teachers.

| | Logit-based | Response-based |
|---|---|---|
| Teacher provides | Distributions | Text |
| Student learns | Probability patterns | To reproduce responses |
| Access required | Logits | Text generation |
| Supervision richness | Richer, token-level | Simpler to implement |

Strictly, response-based distillation is sequence-level or synthetic-data distillation rather than classical soft-target distillation, but it is widely placed under the broader umbrella of LLM knowledge distillation.

### 8.3 Feature-based distillation

Instead of matching outputs, the student's internal representations are matched to the teacher's: layer outputs (hidden states) of one model are aligned with corresponding layers of the other, with additional losses making the representations resemble each other. Teacher and student hidden dimensions often differ, so projection layers may be needed to make representations comparable. The aim is to transfer something about how the teacher processes information, not only its final answers. This requires architectures compatible enough to expose and compare internal representations.

### 8.4 Preference and reasoning distillation

A teacher can also supply comparisons between answers, explanations of why one answer is better, or step-by-step reasoning traces. Preference datasets, ranking objectives, reinforcement learning from AI feedback, and curated reasoning examples all transfer behavior beyond the final answer. When the focus is reasoning behavior, the result is called **reasoning distillation**. A caution applies: generating a convincing reasoning explanation does not guarantee the student has acquired the same underlying capability as the teacher.

## Part 9: A Distillation Pipeline

A complete project proceeds in six stages:

1. **Choose teacher and student.** For illustration, a capable 70B teacher and a 3B student.
2. **Create a prompt dataset.** Prompts representative of the target domain (e.g. "What is a pointer?", "Explain recursion.", "Explain binary search.").
3. **Generate teacher outputs.** Every prompt is sent to the teacher; answers are saved, along with logits where available.
4. **Prepare training data.** Responses are cleaned, deduplicated, checked for correctness, and formatted as prompt–response pairs.
5. **Train the student.** Supervised fine-tuning on the pairs, a logit-based distillation objective, or both. Teacher parameters remain frozen.
6. **Evaluate the student.** Performance is compared against the teacher and against a baseline student trained without distillation.

### What transfers, and what does not

A student distilled on programming explanations may become strong at Python, data structures, algorithms, and machine-learning fundamentals, while remaining weak at advanced mathematics, complex reasoning, unseen programming languages, and any task not represented in the distillation data. Distillation does not transfer everything a teacher knows: what the student retains depends on the training examples, the objective, the student's capacity, and teacher quality.

## Part 10: Architecture Need Not Match

The student does not need the teacher's architecture. Hypothetical configurations illustrate the range:

| Property | Teacher | Student |
|---|---|---|
| Parameters | 70B | 3B |
| Transformer layers | 80 | 28 |
| Hidden dimension | 8192 | 3072 |
| Attention heads | 64 | 24 |

In response-based distillation the student only learns to predict the teacher's generated tokens, so internal architecture is irrelevant — the main source of the method's flexibility. Feature-based and logit-based approaches can impose extra compatibility requirements, depending on implementation.

## Part 11: Benefits and Limitations

| Benefits | Limitations |
|---|---|
| Smaller models are cheaper to run | The student may lose capabilities |
| Faster inference | Teacher generation can be expensive |
| Lower memory requirements | Quality depends on training data |
| Domain specialization | Teacher errors are inherited |
| Useful behavior transfers | Student capacity is limited |

### Inherited errors

A teacher that occasionally produces incorrect code will pass those errors to a student trained blindly on millions of generated answers. Data quality — filtering, verification, expert review — is therefore central to a distillation pipeline.

### Distribution shift

During training the student sees teacher-generated text; during use it generates its own tokens. A small early mistake shifts the context away from the training distribution, and subsequent predictions can deteriorate. Some advanced methods train on student-generated sequences, or use other techniques, to reduce this mismatch (exposure bias).

## Part 12: Distillation Versus Quantization Versus Fine-Tuning

The three techniques solve different problems and are frequently confused:

| Technique | What changes | Same model? |
|---|---|---|
| Knowledge distillation | A new, smaller model learns from a larger model (70B → 3B) | No — a different, smaller model |
| Quantization | Weights of an existing model use lower numerical precision (FP16 → INT8) | Yes — same architecture, compact representation |
| Fine-tuning | An existing model continues training on a more specific dataset | Yes — same size, specialized behavior |

The techniques compose: a 70B model can be distilled into a 3B model, the 3B model fine-tuned on domain data, and the result quantized to INT8 or INT4 for deployment.

## Part 13: Real-World Examples

- **Gemma (Google).** Google has described Gemma as benefiting from the research and technology behind Gemini: capabilities developed in larger models inform smaller ones. Gemma's documentation describes this lineage.
- **DeepSeek-R1 (DeepSeek).** The DeepSeek-R1 research describes transferring reasoning capability into smaller models through generated reasoning data and distillation (see the reasoning-models summary in [Paper Summaries]({{ '/extras/paper-gists/' | relative_url }}#reasoning-models)).
- **Phi (Microsoft).** The Phi research ("Textbooks Are All You Need") demonstrates that carefully curated synthetic and educational data can give relatively small models strong results.

These examples do not all use the same recipe: small-model training can combine synthetic data, distillation, specialized pretraining, and other techniques.

## Part 14: What Is Actually Transferred

A large model's learning is encoded in its parameters, but those parameters are not transferred to a smaller model — dimensions and architecture may differ completely. What is transferred is access to the teacher's **behavior**, exposed through:

- Its answers.
- Its probability distributions.
- Its internal representations.
- Its preferences between competing answers.
- Its generated reasoning examples.

The student learns from these signals by updating its own parameters. Knowledge, in this setting, is not a structure moved from one network to another; it is a supervision signal emitted by one network and absorbed by another.

The full loop is compact: a large teacher, already possessing useful learned capability, generates answers, logits, or other supervision; distillation training updates the student from that behavior via backpropagation; the resulting smaller student retains useful capability at lower computational cost.

## Key Prerequisites

Three concepts underpin the mathematics above:

1. **Logits and softmax** — how raw output scores become probabilities (Part 4).
2. **Cross-entropy and KL divergence** — how differences between predicted and target distributions are measured (Parts 5 and 7; see the [cross-entropy primer]({{ '/extras/crossentropy/' | relative_url }})).
3. **Autoregressive training** — next-token prediction across an entire sequence (Part 6).

A final systems observation: distillation couples two expensive processes with opposite roles — teacher inference to produce supervision, and student training to absorb it. Separating those workloads is a central design problem for an efficient distillation pipeline.

## Sources

* Hinton, Vinyals and Dean, [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) (2015) — soft targets, temperature, and the $$T^2$$ gradient correction.
* DeepSeek-AI, [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025) — reasoning distillation into smaller models; see also the [reasoning-models summary]({{ '/extras/paper-gists/' | relative_url }}#reasoning-models).
