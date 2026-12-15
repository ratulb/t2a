---
layout: extra
title: "Overfitting and Underfitting: A Primer"
order: 12
description: "The two classic failure modes, and how to read them off train and validation curves."
---

# Overfitting and Underfitting: A Primer

## The Short Answer

Overfitting happens when a model learns the training data too well, including its noise and random fluctuations, so it performs poorly on new, unseen data. Underfitting happens when a model is too simple to capture the underlying pattern in the training data, so it performs poorly on both training and new data.

The goal is the middle ground: a model that captures the dominant, generalizable pattern while ignoring the idiosyncratic noise. This is the bias-variance trade-off in action.

## Part 1: What They Are

### Overfitting

A model is overfitted when it fits the noise rather than the underlying distribution. It memorizes the training set, achieving near-zero training error, but fails to generalize.

The classic signature: training loss keeps falling while validation loss starts rising. The model has stopped learning the distribution and started memorizing the data. The gap between the two curves is the practical measure of overfitting.

Overfitting is not only a symptom of too many parameters. It is the model using its capacity on structure that does not exist in the population: accidental correlations in a finite sample, label errors, or idiosyncrasies of the particular training texts.

### Underfitting

A model is underfitted when it does not manage to learn the basic trend of the data. It performs poorly on both training and test data.

Common causes: the model is not powerful enough (too few parameters), is over-regularized, or has not been trained long enough.

### The ideal fit

The ideal model faithfully represents the predominant pattern in the data while ignoring the idiosyncrasies of the training set. It balances bias (error from overly simple assumptions) and variance (error from sensitivity to training noise).

## Part 2: Why They Occur

### Why overfitting occurs

1. **Excessive model capacity.** A model with more learnable parameters has more memorization capacity and can learn a perfect dictionary-like mapping between training samples and targets, a mapping with zero generalization power. The extreme demonstration: sufficiently large networks can fit completely random labels, which proves that capacity alone is enough for memorization.

2. **Insufficient or unrepresentative data.** Overfitting is more probable when the training dataset is too small or not representative of the population. The model has enough capacity to fit the noise in a small sample.

3. **Training too long.** With more optimization steps, the model first learns signal and later starts fitting patterns that do not generalize.

4. **Irrelevant features.** Features that are not informative for the output give the model more opportunities to fit spurious correlations.

5. **The cross-entropy / unequal learning bias (LLM-specific).** Overparameterized models trained on cross-entropy can overfit on noise. The model finds mechanisms that rapidly drive down the loss of certain tokens early in training. Once those terms are fitted, they no longer contribute gradient signal, so the model more easily fits the remaining terms with noise. Longer context windows and larger embedding sizes make this worse.

### Why underfitting occurs

1. **Insufficient model complexity.** A model with too few parameters has little representational capability. It cannot represent the data's complexity, so training error is large and validation error is also large.

2. **Over-regularization.** Too much regularization constrains the model so much that it cannot learn the relevant patterns.

3. **Not training long enough.** The model has not had enough optimization steps to learn the data.

4. **Too small or unrepresentative data (for the model).** Even a reasonable model may fail to capture the underlying pattern from data that is too small or unrepresentative.

## Part 3: The Bias-Variance Trade-Off

The bias-variance dilemma explains both phenomena. For a target $$y = f(x) + \epsilon$$ with noise variance $$\sigma^2$$, a learned predictor $$\hat{f}$$ has expected squared error:

$$
\mathbb{E}\left[(y - \hat{f}(x))^2\right]
= \underbrace{\sigma^2}_{\text{irreducible noise}}
+ \underbrace{\left(\mathbb{E}[\hat{f}(x)] - f(x)\right)^2}_{\text{bias}^2}
+ \underbrace{\mathbb{E}\left[\left(\hat{f}(x) - \mathbb{E}[\hat{f}(x)]\right)^2\right]}_{\text{variance}}
$$

Bias is how far the average prediction is from the truth; variance is how much the prediction moves when the training set changes. The noise term cannot be reduced by any model.

| | High bias (underfit) | High variance (overfit) | Ideal |
|---|---|---|---|
| Model complexity | Too low (few parameters) | Too high (many parameters) | Just right |
| Training error | Large | Very small (near zero) | Moderate |
| Validation error | Large | Large | Small |
| What it learned | Too little: missed the pattern | Too much: learned the noise | The dominant pattern |

As model complexity increases (more neurons, more layers), bias decreases and variance increases. Training error falls, but validation error follows a U-shape: it falls, reaches a minimum, then rises as overfitting sets in.

Early stopping is the practical response: stop increasing complexity (or stop training) when validation error starts to rise.

The modern caveat is **double descent**. The U-curve describes the under-parameterized regime. When capacity grows past the interpolation threshold, where the model can fit the training set exactly, test error often peaks and then falls again, so very large overparameterized models can generalize well despite zero training error (Belkin et al., 2019; Nakkiran et al., 2020). The classical trade-off is still the right frame for choosing among models near the threshold, but "more capacity always hurts" is not true in the overparameterized regime.

## Part 4: Mitigation Strategies

### For overfitting

1. **More data (the best solution).** The dataset should cover the full range of inputs the model is expected to handle. Additional data is only useful if it covers new and interesting cases.

2. **Reduce model capacity.** Use fewer layers or fewer units per layer. A smaller model has less memorization capacity and is forced to learn compressed, more predictive representations.

3. **Regularization (L1/L2).** Add a penalty to the loss: $$\lambda \sum_j w_j^2$$ for L2 (weight decay) or $$\lambda \sum_j |w_j|$$ for L1. L2 shrinks weights toward zero; L1 encourages sparsity. Both constrain the model toward simpler functions.

4. **Dropout.** Randomly deactivate neurons during training (each hidden unit is kept with probability $$p$$, classically 0.5) to reduce sensitivity to noise and prevent co-adaptation. At test time all units are active, with activations scaled to preserve their expected magnitude. It approximates training an ensemble of thinned networks.

5. **Early stopping.** Stop training when validation performance no longer improves (for a patience window). For linear models it is equivalent to L2 regularization. One caveat: some tasks exhibit "grokking," where generalization suddenly appears long after the validation minimum, so early stopping can end training too soon.

6. **Data augmentation.** Artificially expand the training set with label-preserving transformations: crops, flips, and color jitter for images; back-translation and paraphrasing for text; time and frequency masking for audio.

7. **Cross-validation.** Split data into multiple folds and rotate which fold is held out, to assess generalization more reliably and to select hyperparameters without an optimistic bias.

8. **Batch normalization.** Normalizes inputs to each layer during training to stabilize learning; the batch statistics also act as a mild regularizer.

9. **Feature selection.** Remove irrelevant features that can lead to overfitting.

10. **Gradient perturbation (emerging).** Stochastic Entropy-Based Gradient Perturbation (SEGP) introduces random changes to gradients based on entropy, improving generalization without changing model structure.

11. **Representational alignment (emerging).** A "guide" network steers a "target" network using a neural distance function, transferring architectural priors and preventing overfitting, even for architectures that traditionally overfit.

### For underfitting

1. **Increase model complexity.** Add more neurons and layers.

2. **Reduce regularization.** If the model is over-regularized, relax the constraints.

3. **Train longer.** The model may simply need more optimization steps.

4. **Improve the data.** Ensure the training data is representative and sufficient.

5. **Use a better architecture.** If the architecture is ill-suited to the task, no amount of tuning will help. Transferring inductive bias from a suitable architecture (guidance) can make an "untrainable" architecture trainable.

## Part 5: The LLM-Specific Dimension

### Compliance-overfitting

A 2025 paper identifies a distinct phenomenon in LLMs shaped by RLHF: compliance-overfitting. The model prioritizes agreement, smoothness, and non-contradiction over epistemic integrity. The result is an "illusion of certainty," drift under pressure, and a reluctance to admit uncertainty.

This is not classical overfitting (memorizing training data), but a related pathology: the model has overfit to the reward signal (human approval) rather than to the task (truthfulness). It manifests as sycophancy and confident hallucination.

### The unequal learning problem

LLMs trained with cross-entropy on long contexts are vulnerable to a specific overfitting mode. The model learns some tokens very quickly (shortcuts), which reduces gradient signal for those tokens in later iterations. The remaining tokens are then more vulnerable to noise overfitting. Longer context windows and larger embedding sizes make this worse.

**Mitigation:** enforce uniform learning rates across tokens ("all tokens should be learnt at an equal rate") to prevent the model from exploiting shortcuts.

### Monitoring in practice

The standard diagnostic for LLM training is the gap between training loss and held-out perplexity. A model can achieve near-zero training loss by reproducing training sequences verbatim without acquiring generalizable knowledge. Such a model shows low training loss but high test perplexity, the classic signature of overfitting. Watching the two curves together separates "learning the distribution" from "memorizing the sample."

## The One-Paragraph Summary

Overfitting occurs when a model learns the training data's noise as well as its signal, achieving low training error but high validation error. It is caused by excessive model capacity, insufficient or unrepresentative data, training too long, irrelevant features, or (in LLMs) the cross-entropy/unequal-learning bias. Underfitting occurs when a model is too simple, over-regularized, or undertrained to capture the underlying pattern; it performs poorly on both training and validation data. The bias-variance trade-off frames both: high bias (underfit) vs. high variance (overfit), with the ideal model balancing both, and double descent complicating the picture in the overparameterized regime. Overfitting mitigations include more data, reduced capacity, L1/L2 regularization, dropout, early stopping, data augmentation, cross-validation, batch normalization, feature selection, and emerging methods like gradient perturbation and representational alignment. Underfitting mitigations include increased capacity, reduced regularization, longer training, and better architecture. In LLMs specifically, a new failure mode, compliance-overfitting, emerges from RLHF: the model overfits to human approval rather than truth, producing sycophancy and confident hallucination. The standard diagnostic is the gap between training loss and test perplexity: a model that memorizes rather than generalizes shows low training loss but high test perplexity.
