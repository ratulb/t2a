---
layout: extra
title: "Cross-Entropy Loss: A Primer"
order: 9
description: "The standard loss for classification and language modeling, from intuition to mechanics."
---

# Cross-Entropy Loss: A Primer

Cross-entropy is the standard loss for classification and language modeling. This primer moves from intuition to mechanics to the deeper justification behind the loss.

## 1. Intuition

### The problem

A model outputs probabilities for each possible answer. For the question "what word comes next?" it might output:

| Word | Model's probability |
|------|---------------------|
| cat  | 0.70 |
| dog  | 0.20 |
| fish | 0.10 |

The correct answer is cat. What is needed is a single number describing how bad the prediction was, one that can be minimized during training. That number is the loss.

Cross-entropy loss answers one question:

> How surprised was the model by the correct answer?

- If the model gave cat = 0.99, it was barely surprised → small loss.
- If the model gave cat = 0.01, it was very surprised → huge loss.

Everything else is bookkeeping.

### The formula

For one example, with correct answer $$y$$ and the model's probability for that answer $$p_y$$:

$$
L = -\log(p_y)
$$

That is the whole formula: the negative log of the probability the model assigned to the correct answer.

Plugging in numbers:

| Model says $$P(\text{cat})$$ | Loss $$= -\log(P)$$ | Meaning |
|---------------------------|-------------------|---------|
| 0.99  | 0.01  | Almost no penalty |
| 0.90  | 0.105 | Small penalty |
| 0.70  | 0.357 | Moderate |
| 0.50  | 0.693 | A coin flip — bad |
| 0.10  | 2.303 | Very bad |
| 0.01  | 4.605 | Catastrophic |
| 0.001 | 6.908 | Essentially "I'm sure it's not cat" |

Key observations:

- Loss is always $$\ge 0$$: it is impossible to be better than certain.
- Loss is 0 only if $$P = 1$$, which is perfect and impossible in practice.
- As $$P \to 0$$, loss $$\to \infty$$: confidently wrong predictions are punished savagely.
- The curve is steep near 0, which is why a model is pushed hard away from assigning near-zero to the truth.

### Why the log?

The log turns products into sums and punishes overconfidence. A model that is 90% sure and wrong incurs $$-\log(0.1) = 2.3$$; one that is 99.9% sure and wrong incurs $$-\log(0.001) = 6.9$$. The penalty grows without bound, so being both confident and wrong is never cheap.

### Why "cross" entropy?

Entropy is the average surprise of a distribution. Cross-entropy is the surprise of distribution $$P$$ (the truth) measured using distribution $$Q$$ (the model). When the truth is a one-hot vector (100% on the correct class, 0 elsewhere), cross-entropy simplifies to exactly $$-\log(q_{\text{correct}})$$. That is why, for classification, the formula looks so simple.

### The one-hot form

$$
L = -\sum_i y_i \log(p_i)
$$

where $$y_i = 1$$ for the correct class and $$0$$ for all others. Every other term is multiplied by 0, so only $$-\log(p_{\text{correct}})$$ survives. The sum is the same formula in general notation.

### Takeaway

> Cross-entropy loss is $$-\log$$ of the probability the model gives the correct answer. It measures surprise, and minimizing it trains the model to be confident and correct.

## 2. Mechanics

### 2.1 Logits → softmax → loss

A neural network does not output probabilities. It outputs **logits**: raw, unbounded scores, one per class.

```python
logits = [2.0, 1.0, 0.1]   # for [cat, dog, fish]
```

**Step 1: softmax converts logits to probabilities:**

$$
p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

```text
e^2.0 = 7.39, e^1.0 = 2.72, e^0.1 = 1.11
sum = 11.22
p = [0.659, 0.242, 0.099]
```

**Step 2: cross-entropy on the correct class:**

$$
L = -\log(0.659) = 0.417
$$

**Step 3: backpropagation pushes the logits so the correct one grows.**

In practice, softmax and cross-entropy appear as one fused operation (`CrossEntropyLoss` in PyTorch, `SparseCategoricalCrossentropy` in Keras), for numerical stability (see 2.5). Conceptually, they are two steps.

### 2.2 The gradient

The gradient of cross-entropy (after softmax) with respect to the logits $$z$$ is remarkably clean:

$$
\frac{\partial L}{\partial z_i} = p_i - y_i
$$

In words: **gradient = model's probability − truth**.

With truth cat ($$y = [1, 0, 0]$$) and $$p = [0.659, 0.242, 0.099]$$:

```python
gradient = [0.659 - 1, 0.242 - 0, 0.099 - 0]
         = [-0.341, +0.242, +0.099]
```

- Cat receives a negative gradient, so gradient descent increases its logit.
- Dog and fish receive positive gradients, so their logits are pushed down.

This is why cross-entropy is the default for classification: the gradient is exactly the prediction error, with no vanishing term and no odd scaling. The model moves in proportion to how wrong it is on each class. Compare with MSE + softmax, whose gradient is multiplied by $$p_i(1-p_i)$$ and vanishes when the model is confidently wrong, exactly when learning matters most. That is the classic "MSE + softmax learns slowly" problem.

### 2.3 The variants

| Name | Setting | Formula | When |
|------|---------|---------|------|
| Binary cross-entropy (BCE) | 2 classes, one sigmoid output | $$-\left[y\log p + (1-y)\log(1-p)\right]$$ | Multi-label (each label independent), e.g. "is this email spam?" |
| Categorical cross-entropy | $$K$$ classes, softmax, one-hot labels | $$-\sum y_i \log p_i$$ | Standard single-label classification |
| Sparse categorical CE | Same, but labels are integers | $$-\log p_{\text{correct}}$$ | Same as above, less memory (no one-hot) |
| Soft-label CE | Labels are distributions | $$-\sum y_i \log p_i$$ | Label smoothing, knowledge distillation |

The critical distinction:

- **Sigmoid + BCE** → each output is independent (multi-label: an image can be "cat AND dog").
- **Softmax + CE** → outputs compete (single-label: exactly one class is correct).

If the classes are mutually exclusive, use softmax. If they can co-occur, use sigmoid + BCE. Mixing these up is a common bug.

### 2.4 Label smoothing

Instead of one-hot $$[1, 0, 0]$$, use $$[0.9, 0.05, 0.05]$$:

$$
y_{\text{smooth}} = (1 - \epsilon)\cdot y + \epsilon / K
$$

A one-hot target drives the model to push the correct logit to $$+\infty$$ and the others to $$-\infty$$, making it overconfident and poorly calibrated. Label smoothing caps that and improves generalization. It is standard in Transformers (e.g., $$\epsilon = 0.1$$ in the original Transformer paper): a small change with a real effect.

### 2.5 Numerical stability

Computing $$\log(\text{softmax}(z))$$ naively:

```python
p = exp(z) / sum(exp(z))   # overflow if z is large (exp(100) = inf)
loss = -log(p)            # log(0) = -inf if p underflowed
```

The fix is the log-sum-exp trick with the log-softmax identity:

$$
\log \text{softmax}(z)_i = z_i - \log \sum_j e^{z_j}
$$

Subtract $$\max(z)$$ before exponentiating so the largest exponent is 0 and nothing overflows:

```python
m = max(z)
log_softmax = z - m - log(sum(exp(z - m)))
loss = -log_softmax[correct]
```

This is why frameworks fuse softmax and cross-entropy: computing softmax and then taking the log is numerically unsafe.

### 2.6 Cross-entropy vs. alternatives

| Loss | Use case | Why not cross-entropy |
|------|----------|-----------------------|
| MSE | Regression | For classification, gradient vanishes when confidently wrong (via sigmoid/softmax Jacobian); cross-entropy doesn't |
| Hinge / SVM | Margin-based classification | Only cares about margin, not calibrated probability; no probabilistic output |
| Focal loss | Extreme class imbalance | Down-weights easy examples; a modification of cross-entropy |
| KL divergence | Distribution matching | Cross-entropy = entropy + KL; when the target is fixed, minimizing CE ≡ minimizing KL |

The relationship worth knowing:

$$
H(P, Q) = H(P) + D_{KL}(P \,\|\, Q)
$$

Cross-entropy is the entropy of the truth plus the KL divergence from truth to model. Since $$H(P)$$ is constant with respect to the model, minimizing cross-entropy is exactly minimizing KL divergence. That is the deep reason it is the right loss for fitting a distribution.

### 2.7 Perplexity

$$
\text{Perplexity} = e^{\text{cross-entropy}}
$$

Perplexity is the "effective number of equally likely choices" the model is considering. CE = 0.693 gives perplexity 2 (as confused as a fair coin); CE = 4.6 gives perplexity ≈ 100. It is just exponentiated cross-entropy: same information, different scale. Language modeling papers usually report perplexity rather than loss.

### Summary

Cross-entropy is $$-\log P(\text{correct})$$, computed from logits via numerically stable log-softmax. Its gradient is (prediction − target), which is why it trains fast and is the default for classification. Variants: BCE for multi-label, softmax-CE for single-label, label smoothing to prevent overconfidence. It equals KL divergence plus a constant, and its exponential is perplexity.

## 3. Depth

### 3.1 Derivation from maximum likelihood

Why is cross-entropy the correct loss, not merely a convenient one?

**Maximum likelihood estimation (MLE):** assume the data was generated by the model's distribution $$p_\theta$$. The likelihood of the dataset is $$\prod_i p_\theta(y_i \mid x_i)$$. Maximizing it is equivalent to minimizing the negative log-likelihood:

$$
-\sum_i \log p_\theta(y_i \mid x_i)
$$

That is exactly cross-entropy for one-hot targets. Therefore:

> Minimizing cross-entropy = maximizing the likelihood of the observed data under the model.

For any model that outputs a probability distribution over classes, cross-entropy is the MLE loss. For regression with Gaussian noise, MLE gives MSE instead: the same principle with a different distribution.

### 3.2 The gradient, derived

Let $$p_i = \text{softmax}(z)_i$$ and $$L = -\log p_y$$ for correct class $$y$$.

The result:

$$
\frac{\partial L}{\partial z_i} = p_i - \mathbf{1}[i = y]
$$

For the correct class $$y$$:

$$
\frac{\partial L}{\partial z_y}
= -\frac{1}{p_y} \cdot \frac{\partial p_y}{\partial z_y}
= -\frac{1}{p_y} \cdot p_y(1 - p_y)
= -(1 - p_y)
= p_y - 1
$$

For $$i \ne y$$:

$$
\frac{\partial L}{\partial z_i}
= -\frac{1}{p_y} \cdot \frac{\partial p_y}{\partial z_i}
= -\frac{1}{p_y} \cdot (-p_y p_i)
= p_i
$$

Both cases give $$\partial L/\partial z_i = p_i - y_i$$. The softmax Jacobian and the log cancel. This cancellation is why the fused softmax-CE is so clean, and why sigmoid-MSE is not fused: there is no cancellation, and the vanishing factor $$p(1-p)$$ remains.

### 3.3 Why MSE + softmax fails

With MSE on probabilities: $$L = \frac{1}{2}\sum_i (p_i - y_i)^2$$.

$$
\frac{\partial L}{\partial z_i}
= (p_i - y_i) \cdot \underbrace{p_i(1 - p_i)}_{\text{softmax Jacobian}}
$$

The extra $$p_i(1 - p_i)$$ factor is maximal at $$p = 0.5$$ and $$\to 0$$ as $$p \to 0$$ or $$1$$. When the model is confidently wrong (e.g., $$p_{\text{correct}} = 0.01$$), the gradient is tiny and learning stalls. Cross-entropy has no such factor; it learns fastest exactly when the model is confidently wrong. This is a genuine, measurable difference.

### 3.4 Cross-entropy in the Transformer

- **Language modeling.** At each position the model outputs a distribution over the vocabulary (e.g., 50k tokens), and the loss is cross-entropy against the actual next token, averaged over positions.
- **Tokenization.** The vocabulary size sets the softmax dimension. Subword tokenization (BPE) determines the number of classes and therefore the loss landscape: a poor tokenizer yields more tokens, a harder softmax, and different loss dynamics.
- **Label smoothing** ($$\epsilon = 0.1$$) is standard in Transformers.
- **Perplexity** is how language-model papers report results ($$e^{\text{CE}}$$). A perplexity of 20 means "as confused as choosing among 20 equally likely tokens."
- **Backpropagation.** The gradient $$p - y$$ flows back through the entire architecture. Every attention head and FFN weight is updated by a signal that is literally the predicted distribution minus the one-hot truth.

### 3.5 Edge cases and failure modes

1. **Class imbalance.** Cross-entropy treats all classes equally; a 99:1 split means the model can reach 99% accuracy by always predicting the majority. Fixes: class weights (weight the loss), focal loss (down-weight easy examples: $$-(1-p)^\gamma \log p$$), resampling. Vanilla CE is not imbalance-robust.

2. **Confidently wrong / overconfidence.** CE's $$-\log p$$ punishes near-zero $$p$$ brutally, which is good, but with a one-hot target the model can drive logits to $$\pm\infty$$, becoming overconfident and poorly calibrated. Label smoothing and temperature scaling (post-hoc calibration) address this.

3. **Label noise.** If 10% of labels are wrong, CE will happily fit the noise and overfit. Techniques: label smoothing, loss correction, robust losses (e.g., symmetric CE).

4. **Softmax over a huge vocabulary.** The denominator $$\sum_j e^{z_j}$$ over 50k+ tokens is expensive. Common solutions: sampled softmax, hierarchical softmax, fused kernels, vocabulary parallelism.

5. **Temperature.** Dividing logits by $$T$$ before softmax: $$T > 1$$ flattens (more uncertain), $$T < 1$$ sharpens. Used in distillation (a student matches the teacher's soft distribution via CE with soft labels) and in calibration. Cross-entropy with soft labels and temperature is the core of knowledge distillation.

6. **Multi-label vs. multi-class.** Sigmoid + BCE for independent labels (each is its own binary CE), softmax + CE for mutually exclusive classes. Getting this wrong is a silent bug: the loss looks fine but the model is wrong.

### 3.6 The mental map

```text
MLE / negative log-likelihood
        │  (for categorical outputs)
        ▼
Cross-entropy  ──  = H(P) + KL(P‖Q)
        │
        ├── gradient = p − y  (softmax Jacobian cancels the log)
        ├── e^(CE) = perplexity
        ├── soft labels + T = knowledge distillation
        ├── label smoothing = regularized CE
        ├── focal loss = reweighted CE
        └── fused log-softmax = numerically stable CE
```

Being fluent means being able to redraw this map from memory.

## Self-test

1. Model outputs $$P(\text{correct}) = 0.2$$. What is the loss? (≈1.609)
2. What is $$\partial L/\partial z_i$$ for softmax + CE? ($$p_i - y_i$$)
3. Why does MSE + softmax learn slowly when confidently wrong? (extra $$p(1-p)$$ factor → 0)
4. Cross-entropy = KL + what? (entropy of the true distribution, $$H(P)$$)
5. Perplexity of CE = 3.0? ($$e^3 \approx 20.1$$)
6. Sigmoid+BCE or softmax+CE for "tags on a photo" (can be multiple)? (sigmoid+BCE)
7. How is CE computed stably? (log-softmax: $$z - \max - \log \sum \exp(z - \max)$$, then $$-\log p_{\text{correct}}$$)
8. What does label smoothing change and why? (soft targets, prevents overconfidence, better calibration/generalization)

Each question maps to one subsection above; a missed answer points to the section to re-read.

## Summary

Cross-entropy is $$-\log P(\text{correct})$$, its gradient is prediction − target, and it is the maximum-likelihood loss for categorical outputs. Everything else is elaboration.
