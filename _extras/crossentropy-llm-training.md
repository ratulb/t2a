---
layout: extra
title: "Cross-Entropy Loss in LLM Training"
order: 10
description: "Cross-entropy followed through a real LLM training step, including the numerics."
---

# Cross-Entropy Loss in LLM Training

A language model is trained by one repeated act: show it text, score every possible next token, and penalize the score given to the token that actually came next. The penalty is cross-entropy. This primer follows it from the definition through the Mojo code that computes it and back through the model that depends on it. The code is drawn from three repositories: [mbpe](https://github.com/ratulb/mbpe) (the byte-pair tokenizer), [chargpt](https://github.com/ratulb/chargpt) (a GPT trained on TinyShakespeare), and [tenmo](https://github.com/ratulb/tenmo) (the tensor library providing cross-entropy, autograd, and AdamW).

## 1. The big picture

An LLM is a function from token IDs to scores. Given a sequence of token IDs, it returns one score per vocabulary entry at every position. The vocabulary is fixed by the tokenizer. Training adjusts the model's weights so the score of the true next token rises relative to the others. Cross-entropy turns "rises relative to the others" into a single differentiable number.

The path for one training step:

```text
raw text
   │  mbpe: byte-pair encoding
   ▼
token IDs  (B, T+1)
   │
   ├──────────────► inputs   x = ids[:, 0:T]          (B, T)
   │                targets  y = ids[:, 1:T+1]        (B, T)
   │
   ▼
CharGPT / GPTModel
embeddings → transformer blocks → final norm → head
   │
   ▼
logits (B, T, V)       one score per vocabulary entry, per position
   │
   ▼
CrossEntropyLoss (tenmo)
softmax over V → −log p(true token) → average over B·T
   │
   ▼
scalar loss
   │
   ▼
backward:  dlogits = p − y, then through the whole model
   │
   ▼
AdamW: every weight moves a little against the gradient
```

Each repository owns one part:

| Repository | Role in the pipeline | Relevant code |
|---|---|---|
| mbpe | text ↔ token IDs; its vocabulary size is V | `bpe/tokenizer.mojo`, `main.mojo` |
| chargpt | the GPT model, the shifted dataset, the training loop | `chargpt.mojo` |
| tenmo | tensors, autograd, cross-entropy, AdamW, window loader | `tenmo/crossentropy.mojo`, `tenmo/epochs.mojo`, `tenmo/dataloader.mojo` |

The rest of this document walks that arrow one stage at a time. Section 2 states the theory each stage relies on. Sections 3 through 10 follow the pipeline. Section 11 assembles a full step with real shapes.

## 2. The theory

### 2.1 Surprise assigned to the truth

A model outputs a probability for each possible answer. For the question "what word comes next?" it might output:

| Word | Model's probability |
|------|---------------------|
| cat  | 0.70 |
| dog  | 0.20 |
| fish | 0.10 |

The correct answer is cat. The loss should be one number that is small when the model gave cat a high probability and large when it did not. Cross-entropy is:

$$
L = -\log(p_y)
$$

where $$p_y$$ is the probability assigned to the correct answer.

| Model says $$P(\text{cat})$$ | Loss $$= -\log(P)$$ |
|---------------------------|-------------------|
| 0.99  | 0.01  |
| 0.90  | 0.105 |
| 0.50  | 0.693 |
| 0.10  | 2.303 |
| 0.01  | 4.605 |
| 0.001 | 6.908 |

The loss is always non-negative, is zero only at $$P = 1$$, and grows without bound as $$P \to 0$$. A model that is confident and wrong pays far more than a model that is unsure. That asymmetry is what makes the loss a useful training signal.

### 2.2 The general form and where it comes from

For a target distribution $$y$$ over classes:

$$
L = -\sum_i y_i \log(p_i)
$$

With a one-hot target, every term is zero except the correct class, so the sum collapses to $$-\log(p_{\text{correct}})$$.

The form is not arbitrary. A language model defines a categorical distribution over the vocabulary, $$p_\theta(\text{token} \mid \text{context})$$. Maximum likelihood estimation picks the parameters that maximize the probability of the observed data:

$$
\prod_t p_\theta(y_t \mid x_{\lt t})
$$

Maximizing a product is awkward, and the product underflows quickly. Taking the negative log turns it into a sum that is minimized instead:

$$
-\sum_t \log p_\theta(y_t \mid x_{\lt t})
$$

That is exactly the cross-entropy of the data under the model, averaged or summed over tokens. For categorical outputs, cross-entropy is the maximum-likelihood loss. For regression with Gaussian noise, the same argument produces mean squared error.

### 2.3 Logits, softmax, and log-softmax

The network does not output probabilities. It outputs logits $$z$$, one unbounded score per class. Softmax turns them into a distribution:

$$
p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

The loss needs $$\log p_y$$, so:

$$
\log p_y = z_y - \log \sum_j e^{z_j}
$$

The second term is the log-sum-exp of all logits. The quantity $$z_i - \log \sum_j e^{z_j}$$ is the log-softmax. Cross-entropy is the negative of the log-softmax at the target index.

### 2.4 The gradient is the error

Differentiate $$L = -\log p_y$$ with respect to a logit $$z_i$$:

$$
\frac{\partial L}{\partial z_i} = p_i - \mathbf{1}[i = y]
$$

In words: the gradient for each class is its predicted probability minus one if it is the correct class. For the correct class this is $$p_y - 1$$, which is negative, so gradient descent raises its logit. For every other class it is $$p_i$$, which is positive, so they are pushed down. The softmax Jacobian and the logarithm cancel exactly; no extra factor remains.

This is the signal that flows backward through the whole network. Its cleanliness is the reason cross-entropy, and not a squared error on probabilities, is the standard loss for classification: with MSE the gradient is multiplied by $$p_i(1-p_i)$$, which shrinks to zero exactly when the model is confidently wrong.

### 2.5 Numerical stability

Computing $$e^{z_i}$$ directly overflows for large logits and underflows to zero for very negative ones, and $$\log(0)$$ is negative infinity. Two steps prevent both:

1. Subtract the row maximum before exponentiating. The softmax is unchanged because the same factor cancels in numerator and denominator, and the largest exponent becomes 0.
2. Clamp the sum before taking its log, so an all-underflowed row cannot produce $$\log(0)$$.

$$
\log \text{softmax}(z)_i = z_i - m - \log \sum_j e^{z_j - m},
\qquad m = \max_j z_j
$$

A library should never compute softmax and then take the log. It should compute the log-softmax directly. Sections 7 and 8 show how tenmo does this.

### 2.6 Reductions, masking, smoothing, and perplexity

A batch produces one loss per prediction. How those are combined is part of the loss definition, not an afterthought.

- **Reduction.** `mean` averages over predictions, `sum` adds them, `none` returns the per-prediction vector. Mean is the default because the loss then does not depend on batch size.
- **Masking.** Padding and ignored positions should not contribute. A sentinel target (`ignore_index`, `-100` by default) marks them; their loss is set to zero and their gradient is masked out, and the mean divides by the number of valid predictions only.
- **Label smoothing.** Instead of a one-hot target, use $$y' = (1-\epsilon)y + \epsilon/K$$. This caps how confident the model is pushed to become. Cross-entropy against $$y'$$ equals $$(1-\epsilon)(-\log p_y) - \epsilon \cdot \frac{1}{K}\sum_i \log p_i$$, which is precisely how tenmo's code computes it.
- **Perplexity.** $$e^{L}$$ when $$L$$ is the mean per-token loss. It is the effective number of equally likely tokens the model is choosing among. A uniform model over $$V$$ tokens has loss $$\ln V$$ and perplexity $$V$$.

### 2.7 Why not mean squared error

MSE on probabilities compares $$p$$ with $$y$$ directly and produces the gradient $$(p-y)\cdot p(1-p)$$ through the softmax. The extra $$p(1-p)$$ is largest at $$p=0.5$$ and vanishes at the extremes. A model that is 99% sure of the wrong answer has a tiny gradient and learns slowly, which is the opposite of what is needed. Cross-entropy has no such factor: the gradient magnitude is the error itself.

## 3. The input side: text becomes token IDs (mbpe)

Byte-pair encoding starts from the 256 possible byte values and repeatedly merges the most frequent adjacent pair into a new token. Each merge adds one entry to the vocabulary. Encoding new text applies the learned merges in order. The result is a sequence of integer token IDs.

mbpe implements this in Mojo, generic over a pre-tokenizer. Its README states the guarantees: all 256 bytes are in the base vocabulary, there is no unknown token, and any valid UTF-8 input round-trips exactly. A minimal Mojo example from `main.mojo`:

```mojo
var corpus = List[String]()
corpus.append(String("hello world"))
var tok = BPETokenizer()
tok.train(corpus, 300)

assert_true(len(tok) >= 256)

var ids = tok.encode(String("hello world"))
assert_true(len(ids) > 0)
assert_equal(tok.decode(ids), "hello world")
```

chargpt uses a character-level pre-tokenizer, so every character is one piece before merging, and trains the tokenizer on the same corpus it trains the model on:

```mojo
var tokenizer = BPETokenizer[CharPretokenizer]()
var corpus = Span[String]([text])
tokenizer.train(corpus, 300)
var vocab_size = len(tokenizer)
```

The requested size is 300, but the base vocabulary is the 256 byte values, and `len(tokenizer)` reports 256, as chargpt's own comment notes. That number is not a detail: it is $$V$$, the number of classes in the softmax and the width of every logit vector in the next sections. A larger vocabulary makes each prediction harder and raises the starting loss, which is why losses are only comparable within one tokenizer.

## 4. The targets: shift by one (chargpt, tenmo)

A language model has no separate labels. The text is both input and answer: the target for position $$t$$ is the token at position $$t+1$$. chargpt's dataset draws random windows and returns the shifted pair:

```mojo
var indices = Tensor[INT].rand(
    size_of_batch, high=len(data_src) - size_of_seq
)
# In tenmo, iterating over a Tensor produces coord(s) and value(s).
# We are interested in the values.
var x = Tensor[INT].stack(
    [data_src[idx : idx + size_of_seq] for _, idx in indices]
)
var y = Tensor[INT].stack(
    [data_src[idx + 1 : idx + size_of_seq + 1] for _, idx in indices]
)
return x^, y^
```

Both tensors have shape `(B, T)`. Position `(b, t)` of `x` predicts position `(b, t)` of `y`, which is the next token of the same window.

tenmo's window loader does the same for the GPT path, one `unsafe_memcpy` apart:

```mojo
unsafe_memcpy(
    dest=dst_feat,
    src=src.unsafe_offset(off),
    count=self.seq_length,
)
unsafe_memcpy(
    dest=dst_label,
    src=src.unsafe_offset(off + 1),
    count=self.seq_length,
)
```

Its documentation states the contract directly: `WindowLoader` yields batches "with the shift-by-one relationship (input `[0..T-1]`, target `[1..T]`)". One sequence of length $$T+1$$ therefore produces $$T$$ independent prediction problems, and the loss averages over all of them.

## 5. The model: token IDs become logits (chargpt, tenmo)

The model turns `(B, T)` token IDs into `(B, T, V)` scores. In chargpt, embeddings for tokens and positions are added, passed through transformer blocks, normalized, and projected by a linear head:

```mojo
# Final LayerNorm then linear projection to vocabulary logits.
x = self.final_norm(x)
var logits = self.lm_head(x)  # (B, T, vocab_size)
```

tenmo's `GPTModel` can instead tie the output head to the token-embedding table, reusing the same weights in both directions:

```mojo
if self.tie_weights:
    var wt = self.wte_wpe.wte.weight.transpose[
        track_grad=track_grad
    ](sync=sync)
    var logits = Matmul[Self.dtype].forward[
        track_grad=track_grad
    ](x_act, wt, sync=sync)
    return logits^
else:
    var logits = self.lm_head.value()(x_act, sync=sync)
    return logits^
```

A logit is an unnormalized score. `logits[b, t, :]` holds one score for each of the $$V$$ possible next tokens, given everything up to position $$t$$. Nothing is normalized yet; softmax lives inside the loss.

Attention uses softmax too, but over a different axis, and the distinction is worth keeping straight. In attention, softmax normalizes across earlier positions, producing weights that sum to one over the context:

```mojo
var masked_scores = scaled_attn_scores.masked_fill(
    self.tril[:T, :T] == 0, neg_inf[F32]()
)
# Softmax over the last axis: each row becomes weights over the
# earlier positions that sum to 1.
var attn_weights = masked_scores.softmax(axes=[-1])
```

In cross-entropy, softmax normalizes across the vocabulary at a single position. The same primitive, a different axis and a different purpose: one decides where to look, the other decides what comes next.

## 6. The loss call: shapes meet (chargpt, tenmo)

tenmo's `CrossEntropyLoss` accepts logits of shape `(N, C, d1, ..., dk)` with class targets `(N, d1, ..., dk)`. The class axis is axis 1. For a 2-D input that means logits `(N, C)` and targets `(N,)`. chargpt flattens batch and time into one axis and calls it:

```mojo
# Training: flatten (B,T) -> (B*T) and compute cross-entropy vs targets.
# Cross-entropy is -log(probability given to the true next character),
# averaged over all B*T predictions. Each prediction is a row of
# V scores with one correct answer, hence the flattening.
if targets:
    ref logits_shape = logits.shape()
    var B, T, C = logits_shape[0], logits_shape[1], logits_shape[2]
    loss = self.criterion(
        logits.reshape(B * T, C),
        targets.value().to_dtype[INT64]().reshape(B * T),
    )
```

Every `(b, t)` pair is an independent classification problem with $$C = V$$ classes, so the leading axes can be folded together. Targets are cast to `int64`, which is the loss's default index type.

tenmo's epoch loop reaches the same call from the other layout, where logits are `(B, T, V)`. It permutes the class axis into position 1 and leaves the target `(B, T)`:

```mojo
var logits = model(xb)  # (B, T, V)
var loss = criterion(logits.permute([0, 2, 1]), yb)  # (B, V, T)
```

The loss object itself carries the policy choices from section 2.6:

```mojo
var reduction: Reduction
var ignore_index: Int
var label_smoothing: Scalar[Self.dtype]
var training: Bool
```

with defaults `reduction=0` (mean), `ignore_index=-100`, and `label_smoothing=0`.

## 7. Inside cross-entropy: tenmo's fused forward

The fused forward for class-index targets makes three passes over each row of logits, and each pass corresponds to a term in the theory.

1. **Find the row maximum** for the max-subtraction of section 2.5.
2. **Compute `exp(z - max)` and its sum**, accumulate the raw logit sum when label smoothing is on, and store the raw exponentials for the backward pass.
3. **Normalize the stored exponentials into the softmax** and finalize the loss.

The core of the loss computation:

```mojo
var safe_sum_exp = max(sum_exp, Epsilon[Self.dtype].value())
var log_sum_exp = log(safe_sum_exp)

# Loss (O(1) per row — target lookup)
var is_valid = target_1d.get(row) != Scalar[Self.target_dtype](
    ignore_index
)
var loss = Scalar[Self.dtype](0)
if is_valid:
    var tgt_idx = target_1d.get(row).__int__()
    var logit_tgt = logits_ptr[
        unsafe_offset=row_base + tgt_idx * stride1
    ]
    var log_softmax_tgt = logit_tgt - max_val - log_sum_exp
    loss = -log_softmax_tgt
    if has_ls:
        var inv_C = Scalar[Self.dtype](1) / Scalar[Self.dtype](C)
        var mean_log_softmax = (
            sum_logits * inv_C - max_val - log_sum_exp
        )
        loss = (
            Scalar[Self.dtype](1) - label_smoothing
        ) * loss - label_smoothing * mean_log_softmax
    valid_count += 1
```

Line by line, this is the theory:

- `safe_sum_exp` and `log_sum_exp` implement the clamped log-sum-exp of section 2.5.
- `logit_tgt - max_val - log_sum_exp` is exactly `log p_y`: only the target logit is read, which is the one-hot sum from section 2.2 evaluated at the single nonzero term.
- `loss = -log_softmax_tgt` is the definition in section 2.1.
- The label-smoothing branch computes $$(1-\epsilon)(-\log p_y) - \epsilon \cdot \frac{1}{C}\sum_i \log p_i$$, with `mean_log_softmax` assembled from the running logit sum.
- `valid_count` counts rows that are not ignored; the mean reduction divides by it later.

The probability-target path is the general form of section 2.2 written out. The smoothed target is formed first, then the loss accumulates the full dot product:

```mojo
# log_softmax[c] = logits[c] - max_val - log_sum_exp
var log_sm_vec = (l_vec - max_val) - log_sum_exp

# loss -= sum(smoothed * log_sm)
for i in range(SIMD_WIDTH):
    loss -= smoothed[i] * log_sm_vec[i]
```

The stored softmax is the state the backward pass needs. When gradients are not tracked, the code skips that buffer entirely (`comptime if track_grad`), so evaluation pays for the loss but not for the activations that only training would use.

## 8. Inside cross-entropy: the backward pass

Section 2.4 gives the result: $$\partial L/\partial z_i = p_i - y_i$$. The backward code is that formula plus masking and chain-rule scaling.

For class-index targets, the one-hot is built from the target, smoothed if requested, subtracted from the softmax, masked, and scaled:

```mojo
var onehot = NDBuffer[Self.dtype].onehot(
    target_1d.to_dtype[Self.dtype](),
    C,
    softmax_probs.device(),
    ignore_index=ignore_index,
)
var grad = softmax_probs
var ls = label_smoothing
if ls > Scalar[Self.dtype](0):
    var ls_uniform = ls / Scalar[Self.dtype](C)
    grad = grad.arithmetic_ops[Subtract](
        onehot.scalar_ops[Multiply](Scalar[Self.dtype](1) - ls)
    ).scalar_ops[Subtract](ls_uniform)
else:
    grad = grad.arithmetic_ops[Subtract](onehot)
var ignore_mask = CECommon[
    Self.dtype, Self.target_dtype
].build_ignore_mask(target_1d, ignore_index)
var ignore_mask_2d = ignore_mask.unsqueeze(
    IntArray(-1)
).broadcast_to(Shape(M, C), sync=False)
grad = grad.arithmetic_ops[Multiply](ignore_mask_2d)
return CECommon[Self.dtype].scale_grad_by_upstream(
    grad, upstream, reduction, valid_count, M, C
)
```

The first branch is $$p - [(1-\epsilon)\,\text{onehot} + \epsilon/C]$$, the gradient for a smoothed target. The mask zeroes ignored rows. `scale_grad_by_upstream` applies the chain rule through the reduction: for a mean it divides by `valid_count`, for a sum it multiplies by one, and for no reduction it broadcasts the upstream gradient `(M,)` to `(M, C)`.

The probability-target backward is shorter because the smoothed target was already computed in the forward pass:

```mojo
# grad = softmax - smoothed_target
var grad = softmax_probs.arithmetic_ops[Subtract](smoothed_target)

# Scale by upstream and reduction
var scaled = CECommon[Self.dtype].scale_grad_by_upstream(
    grad,
    upstream,
    reduction,
    valid_count,
    M,
    C,
)
```

Both paths reuse the softmax saved during the forward pass instead of recomputing it. That reuse, plus the single-pass max and sum, is what "fused" means here.

## 9. The training loop: loss to update

chargpt's loop is the whole cycle:

```mojo
var (xb, yb) = dataset.random_batch("train")
var output = model(xb, yb)
ref loss = output[1]
# loss is returned as Optional - hence `value()`
ref loss_inner = loss.value()
# gradients accumulate, so clear the last step's
optimizer.zero_grad()
# how should each weight change to lower loss?
loss_inner.backward()
# nudge every weight a little in that direction
optimizer.step()
```

`zero_grad` clears accumulated gradients, `backward` walks the recorded graph from the scalar loss back to every parameter, and `step` applies AdamW using the gradients. tenmo's epoch loop adds accuracy logging and a schedule around the same three calls:

```mojo
optimizer.zero_grad()
loss.backward()
if use_sched:
    optimizer.set_lr(sched.step())
    global_step += 1
optimizer.step()
```

A single batch's loss is noisy, so both codebases average several batches before reporting:

```mojo
model.eval()
var out = {"train": Float32(0.0), "val": Float32(0.0)}
for mode in ["train", "val"]:
    var losses = Tensor[F32].zeros(eval_iters)
    for k in range(eval_iters):
        var (x, y) = dataset.random_batch(mode)
        var (_, loss) = model(x, y)
        # loss.value() because loss is Optional
        losses[k] = loss.value().item()
    out[mode] = losses.mean().item()
# hand the model back in training mode
model.train()
return out^
```

The two numbers mean different things. Training loss is measured on text whose weights were updated; validation loss on held-out text. Falling together means the model is learning the language's statistics. Validation stalling or rising while training keeps falling means it is memorizing.

The starting value also has a meaning. With $$V = 256$$, a uniform prediction has loss $$\ln 256 \approx 5.55$$. chargpt's comments expect about 6.6 at initialization, because Kaiming-initialized logits are not uniform: their spread makes the model slightly overconfident in random answers, and overconfidence costs more than uniformity. A value far from that range points to a broken initialization or forward pass, which makes the first loss reading a cheap sanity check.

## 10. Generation: the same model without targets

At inference there is no next token to compare against, so no loss is computed. chargpt's `__call__` returns `(logits, None)` when targets are absent. The logits are turned into a distribution and sampled:

```mojo
if temperature != 1.0:
    var scaled = logits.clone() * inv_temp
    probs = scaled.softmax[track_grad=False](axes)
else:
    # temperature == 1 is a no-op; skip the clone and softmax the
    # input directly.
    probs = logits.softmax[track_grad=False](axes)
```

Temperature divides the logits before the softmax: below 1 sharpens the distribution, above 1 flattens it. Top-k masks all but the $$k$$ highest scores with negative infinity before the same softmax, so their probability becomes exactly zero.

Cross-entropy and generation read the same distribution from opposite ends. Training pushes probability mass onto the observed token; sampling draws a token according to the mass that training shaped. Perplexity, $$e^{L}$$, is the bridge between the two: it is the effective number of tokens the model is choosing among.

## 11. One ChatGPT-style step, end to end

With chargpt's defaults, one training batch is $$B = 32$$ windows of $$T = 96$$ characters, and the vocabulary is $$V = 256$$.

1. **Tokenize.** A text window becomes token IDs. The window spans 97 characters: 96 for the input and one more so the targets have a next character to point at.
2. **Shift.** `x = ids[:, :96]` and `y = ids[:, 1:]`, both `(32, 96)`.
3. **Forward.** Embeddings `(32, 96, 240)` pass through six blocks, a final norm, and the head. Output logits: `(32, 96, 256)`, which is 786,432 scores.
4. **Flatten.** Logits become `(3072, 256)` and targets `(3072,)`. Each row is one classification over the vocabulary.
5. **Loss.** For each of the 3072 rows: subtract the row max, exponentiate, sum, take the log, and read the target logit. Average the 3072 negative log-probabilities into one scalar.
6. **Backward.** The scalar produces `dlogits` of shape `(3072, 256)`, each row equal to $$p - y$$. It is reshaped back to `(32, 96, 256)` and propagated through the head, blocks, and embedding tables.
7. **Update.** AdamW adjusts every weight, including the embedding rows of the tokens that appeared and the head rows that scored them.

The target enters the computation at exactly one place: step 5. Everything before it is a function of the input text only. Everything after it is the chain rule applied to that one scalar. The model never sees `y` during the forward pass, only the loss does, and the gradient $$p - y$$ is how the answer reaches the weights.

## 12. Practical notes and failure modes

- **Axis mix-ups.** tenmo's loss expects the class axis at position 1: `(N, C)`. chargpt produces `(B, T, V)` and flattens; tenmo's epoch loop permutes to `(B, V, T)`. Passing `(B, T, V)` where `(B, V, T)` is expected silently trains on the wrong axis when $$T$$ and $$V$$ happen to line up, and fails loudly otherwise.
- **Forgetting the shift.** If `x` and `y` are the same tensor, the model learns the identity and the loss drops without the model learning to predict anything.
- **Target dtype.** Class targets must be integer indices, `int64` by default. Float targets select the probability path instead, where the target must have the same shape as the logits.
- **Wrong mean denominator.** Averaging over all rows when some are ignored dilutes the loss; `valid_count` exists to prevent that.
- **Naive log-softmax.** `log(softmax(z))` loses precision and can produce `-inf`. Use the fused form.
- **Double smoothing.** Smoothing an already-soft target applies the transform twice. The two paths in tenmo smooth once: the index path inside the loss, the probability path when forming `smoothed_target`.
- **Comparing losses across tokenizers.** $$-\log p$$ is measured per token, and token granularity depends on $$V$$. A loss of 3.0 under a 256-token vocabulary and a loss of 3.0 under a 50,000-token vocabulary do not mean the same thing. Compare perplexity only within one tokenizer.
- **Reading only the loss.** Accuracy on the same batch, as tenmo's epoch loop reports it, distinguishes "the model got less surprised" from "the model got more correct".
- **Train/val divergence.** Falling train loss with rising validation loss is overfitting, not a loss bug.

## 13. Summary

The pipeline in one view:

```text
text ──mbpe──► token IDs ──shift by one──► (x, y)
                                            │
                                            ▼
                        CharGPT / GPTModel ──► logits (B, T, V)
                                                   │
                                                   ▼
                CrossEntropyLoss: log_softmax over V, −log p(y)
                                                   │
                                                   ▼
                                            scalar loss
                                                   │
                                     backward: p − y at every logit
                                                   │
                                                   ▼
                                               AdamW step
```

Cross-entropy is the negative log-probability the model assigns to the correct next token. It is the maximum-likelihood loss for a categorical predictor, its gradient with respect to the logits is prediction minus target, and its exponential is perplexity. In an LLM it sits between the head's logits and the optimizer, and it is the only place the target enters the computation.

Three repositories cover the path: mbpe turns text into the token IDs that define the class count, chargpt builds the model and the shifted batches and runs the loop, and tenmo supplies the tensors, the fused cross-entropy forward and backward, the reduction and masking logic, and AdamW. The loss is one scalar per batch; the work is in everything that produces it and everything that consumes it.
