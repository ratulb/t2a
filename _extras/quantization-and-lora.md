---
layout: extra
title: "Quantization, LoRA, and the Current Efficiency Frontier"
order: 13
description: "Shrinking weights with quantization and adapting them cheaply with LoRA."
---

# Quantization, LoRA, and the Current Efficiency Frontier

## The Short Answer

Quantization is the process of reducing the numerical precision of a model's weights (and sometimes activations), for example from 16-bit floats to 4-bit integers, to shrink memory footprint and speed up inference, at the cost of some accuracy.

LoRA is not a quantization technique. LoRA (Low-Rank Adaptation) is a parameter-efficient fine-tuning (PEFT) method: it freezes the base model and trains small low-rank adapter matrices. QLoRA is the technique that combines both: it quantizes the frozen base model to 4-bit while training LoRA adapters in higher precision.

The current frontier is moving in three directions: extreme low-bit quantization (1-bit/1.58-bit models like BitNet), dynamic/mixed-precision allocation (different bit-widths per layer or per token), and quantization-integrated PEFT (quantizing the base and the adapters, or using quantization-aware initialization).

## Part 1: What Is Quantization?

### 1.1 The core idea

A neural network stores its weights as floating-point numbers, typically FP16 or BF16 (16 bits each) in modern LLMs. Quantization maps these high-precision values to a smaller set of low-precision values.

The standard affine scheme is:

$$
q = \operatorname{round}\!\left(\frac{x}{s}\right) + z,
\qquad
\hat{x} = s\,(q - z)
$$

where $$s$$ is a scale, $$z$$ a zero-point, $$q$$ the stored low-bit integer, and $$\hat{x}$$ the dequantized approximation. The error $$\hat{x} - x$$ is the quantization error.

The QLoRA paper's tutorial gives a clean example of a non-standard 2-bit type:

```text
Map: {0: -1.0, 1: 0.3, 2: 0.5, 3: 1.0}
Input: [10, -3, 5, 4]
Normalize by absmax: [1, -0.3, 0.5, 0.4]
Round to nearest: [1.0, 0.3, 0.5, 0.5]
Store indices: [3, 1, 2, 2]
```

At inference, values are dequantized (the float value is looked up from the index) before computation.

### 1.2 The two main regimes

| Regime | When it happens | Trade-off |
|---|---|---|
| Post-Training Quantization (PTQ) | After training, no retraining | Fast, cheap, but can lose accuracy at low bits |
| Quantization-Aware Training (QAT) | During training/fine-tuning | Better accuracy at low bits, but expensive |

PTQ is the dominant approach in practice because it is resource-efficient: an existing model is compressed without touching the training pipeline. QAT is used when extreme compression (e.g., binary/1-bit) is required and training can be afforded.

### 1.3 What gets quantized

- **Weights:** the model parameters. The most common target.
- **Activations:** the intermediate outputs during inference. Harder, because activations have outliers.
- **Gradients:** during training. Used in low-bit training (e.g., FP8 training in DeepSeek-V3).

These correspond to different bottlenecks: weights dominate the static memory footprint, the KV cache grows with context length, and activations dominate during batched prefill. Quantizing each targets a different one.

### 1.4 The granularity question

How finely values are quantized matters. Per-tensor quantization uses one scale factor for the whole tensor. Per-channel uses one per output channel. Group-wise uses one per small group of weights.

Finer granularity gives better accuracy but more overhead, since more scale factors must be stored. The QLoRA paper introduced double quantization: quantizing the quantization constants themselves to save even more memory. With 32-bit constants and a block size of 64, the constants cost 0.5 bits per parameter; quantizing them to 8-bit with a block size of 256 reduces that to 0.127 bits, a saving of 0.373 bits per parameter.

### 1.5 The outlier problem

LLMs have activation outliers: a few channels with values much larger than the rest. These break uniform low-bit quantization because a single scale factor must cover both the outliers and the normal values. A per-tensor scale set by a 100× outlier makes every other value round to zero.

The main lines of attack:

- **Mixed precision:** keep outlier channels at higher bits. LLM.int8() detects outlier feature dimensions at runtime and runs them through a small FP16 matmul while the rest go through INT8.
- **Equivalent transformation:** rotate or scale weights to spread outliers. SmoothQuant migrates quantization difficulty from activations into weights with a per-channel scaling that folds into the preceding normalization layer.
- **Protecting salient channels:** AWQ uses activation statistics to identify the small fraction of weight channels that matter and rescales them before quantization.
- **Hadamard transforms:** regularize activation distributions into more Gaussian-like forms before quantization (BitNet v2's H-BitLinear). The transform is orthogonal and costs $$O(n \log n)$$ via the fast Hadamard transform.
- **Second-order error compensation:** GPTQ quantizes weights layer by layer while using the inverse Hessian of the layer's output error to push rounding error into not-yet-quantized columns.

## Part 2: Is LoRA a Quantization Technique?

No. LoRA and quantization are orthogonal techniques that solve different problems.

### 2.1 What LoRA is

LoRA is a parameter-efficient fine-tuning method. The core hypothesis: the weight update induced by fine-tuning has low intrinsic rank.

Instead of learning a full update matrix $$\Delta W$$, LoRA parameterizes it as the product of two thin matrices:

$$
\Delta W = W_{\text{up}} W_{\text{dw}}
$$

where $$W_{\text{up}} \in \mathbb{R}^{m \times r}$$ and $$W_{\text{dw}} \in \mathbb{R}^{r \times n}$$, with rank $$r \ll \min(m, n)$$.

Only these two matrices are trained. The base weights stay frozen. The number of trainable parameters drops by three to four orders of magnitude. In the forward pass the adapter is applied as:

$$
y = W x + \frac{\alpha}{r}\, W_{\text{up}} W_{\text{dw}} x
$$

where $$\alpha$$ is a scaling constant and the rank $$r$$ controls adapter capacity. At inference, the adapter can be merged into the base weight, so there is no latency penalty.

### 2.2 Why LoRA is not quantization

| | Quantization | LoRA |
|---|---|---|
| What it changes | Numerical precision of existing weights | Adds new trainable parameters |
| Goal | Reduce memory/compute for inference | Reduce memory/compute for fine-tuning |
| Base model | Weights are compressed | Weights are frozen, unchanged |
| At inference | Dequantize on the fly | Adapters can be merged back (no latency) |

LoRA does not reduce the bit-width of anything. It adds a small number of parameters. Quantization does reduce bit-width. They are different tools.

### 2.3 QLoRA: where they meet

QLoRA is the combination: quantize the frozen base model to 4-bit, then train LoRA adapters on top.

The memory math from the QLoRA paper:

| Method | Bits per parameter |
|---|---|
| Full fine-tuning | 16 (weights) + 16 (gradients) + 32 (optimizer) ≈ 64+ |
| LoRA | ~17.6 (16-bit base + adapter overhead) |
| QLoRA | ~5.2 (4-bit base + adapter overhead) |

QLoRA's three key innovations:

- **4-bit NormalFloat (NF4):** a data type optimized for normally distributed weights. It is a quantile-quantization type, information-theoretically optimal for zero-centered normal data, with a block size of 64.
- **Double quantization:** quantizing the quantization constants.
- **Paged optimizers:** offloading memory spikes to CPU via unified memory.

The result: the paper reports fine-tuning a 65B model on a single 48GB GPU while preserving 16-bit fine-tuning performance, and 33B on a 24GB GPU with paging. On MMLU, NF4 with double quantization matches BF16 (mean 5-shot accuracy 53.1 vs 53.0), while plain FP4 trails at 52.2.

### 2.4 The LoRA family (beyond QLoRA)

The survey literature documents a growing family:

- **LoftQ:** jointly optimizes quantization and low-rank initialization to close the performance gap at low bit rates.
- **QA-LoRA:** group-wise operators to balance quantized parameters and adaptation parameters.
- **LQ-LoRA:** separates the weight matrix into quantized and low-rank components.
- **LowRA:** enables LoRA fine-tuning down to 1.15 bits per parameter, with 30–50% memory reduction.
- **DoRA:** weight-decomposed variant for higher quality.
- **Sparse LoRA:** prunes adapter parameters after training.

## Part 3: What Else Is Happening Now?

### 3.1 Extreme low-bit: 1-bit and 1.58-bit models

BitNet b1.58 demonstrated that 1.58-bit LLMs (weights in $$\{-1, 0, 1\}$$) can match full-precision performance while drastically reducing inference costs. The name comes from $$\log_2 3 \approx 1.58$$ bits per weight. Weights are quantized by an absmean rule, and the matmul becomes mostly additions and sign operations, so energy and memory bandwidth drop sharply.

BitNet v2 (2026) pushes further: it introduces H-BitLinear, which applies an online Hadamard transform before quantization to regularize activation distributions. It achieves performance comparable to BitNet b1.58 with fully 4-bit activations, reducing computational overhead during batched inference.

The bottleneck has shifted: with weights at 1.58 bits, memory bandwidth is no longer the constraint. Computational cost is.

### 3.2 Dynamic and mixed-precision quantization

Uniform low-bit quantization forces a trade-off: too low loses accuracy, too high wastes resources. The frontier is adaptive allocation.

- **DAIQUIRI (2026):** assigns bit-widths based on per-layer sensitivity. Most layers get 2-bit, sensitive layers get 3-bit. Achieves accuracy close to uniform 3-bit while using significantly fewer hardware resources.
- **APTQ:** extends Hessian-based quantization (GPTQ) to the entire attention mechanism, accounting for interactions between Q, K, V, and O matrices. Allocates 4 bits to the most sensitive projections (notably K matrices), 2 bits to less sensitive components.
- **MPMLC / M2Cache:** uses a pre-trained predictor to dynamically estimate neuron activity. Important neurons run at FP16, less active ones are quantized more aggressively or offloaded to DRAM.

### 3.3 Quantization-integrated PEFT

The line between quantization and fine-tuning is blurring. Recent work treats them as a joint optimization problem.

**LowRA (2025):** quantizes both the base weights and the adapters, using fine-grained per-output-channel quantization and a weighted Lloyd-Max algorithm. Enables fine-tuning at 1.15 bits per parameter.

**LoftQ:** instead of quantizing independently and using zero-initialized adapters (as QLoRA does), LoftQ jointly optimizes quantization and low-rank initialization to minimize the discrepancy between quantized and full-precision weights.

The PEFT survey taxonomy now includes quantization-integrated PEFT as a distinct category, covering methods that optimize memory for edge deployments including KV-cache handling.

### 3.4 The systems layer

Quantization is no longer just an algorithm. It is a hardware-software co-design problem.

The low-bit LLM survey covers:

- New data formats designed for LLMs (not just INT8/INT4).
- System support across hardware platforms.
- Toolkits that integrate quantization algorithms.
- Low-bit training: BF16, FP16, FP8, INT8 training.

DeepSeek-V3's FP8 training architecture (8-bit forward, 16-bit backward) is cited as a milestone where quantization transitioned "from a compression tool to a core driver of real-time, energy-efficient AI."

### 3.5 The open challenges

The literature flags several persistent issues:

- **Residual accuracy gap:** quantized models still lag full precision, especially at extreme low bits.
- **Hyperparameter sensitivity:** rank, target modules, learning rate, and quantization granularity all interact.
- **Adapter-quantization interaction:** how quantization error propagates into adapter training is not fully understood.
- **Multi-adapter serving:** serving many task-specific adapters over one quantized backbone.
- **Outlier handling:** activation outliers remain the primary obstacle to low-bit inference.

## The One-Paragraph Summary

Quantization reduces the numerical precision of model weights (and sometimes activations) to shrink memory and speed inference, typically from 16-bit to 4-bit or lower, via post-training quantization (PTQ) or quantization-aware training (QAT). LoRA is not quantization: it is a parameter-efficient fine-tuning method that freezes the base model and trains small low-rank adapter matrices, reducing trainable parameters by 3–4 orders of magnitude. QLoRA combines both: it quantizes the frozen base to 4-bit (using NF4, double quantization, and paged optimizers) while training LoRA adapters in higher precision, enabling large-model fine-tuning on a single GPU. The current frontier includes extreme low-bit models (BitNet b1.58 at 1.58 bits, BitNet v2 with 4-bit activations), dynamic/mixed-precision allocation (DAIQUIRI, APTQ, M2Cache), and quantization-integrated PEFT (LowRA at 1.15 bits, LoftQ's joint quantization-initialization). The persistent challenges are the residual accuracy gap, outlier handling, and the interaction between quantization error and adapter training.
