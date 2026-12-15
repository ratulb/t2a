---
layout: extra
title: "State Space Models & Mamba: A Primer"
order: 1
description: "Linear-time sequence models with a fixed-size state - the recurrence revived."
---

# State Space Models & Mamba: A Primer

## The Short Answer

State Space Models (SSMs) are a family of sequence models that replace the Transformer's quadratic self-attention with a linear-time recurrence that maintains a fixed-size hidden state. The core trade: SSMs are dramatically more efficient for long sequences, but they cannot exactly retrieve arbitrary tokens from the past, a capability that attention preserves.

Mamba is the most important SSM variant. It introduced selectivity, making the state transition parameters input-dependent, which fixed the expressivity limitations of earlier SSMs like S4. Mamba-2 reformulated the selective recurrence so its core computation is dominated by matrix multiplications, running 2–8× faster than Mamba's original fused scan on modern accelerators.

Subquadratic (subq.ai) is not an SSM company. It uses a different approach called Subquadratic Sparse Attention (SSA), a learned, content-dependent sparse attention mechanism that dynamically selects which token relationships to compute. It claims linear scaling and 4M-token context at dramatically lower cost, but the claims are contested and the technical details are not fully public.

## Part 1: What Is a State Space Model?

### 1.1 The core idea

A State Space Model is a linear recurrent model with a structured state transition. The continuous-time formulation is:

$$
h'(t) = A h(t) + B x(t)
$$

$$
y(t) = C h(t) + D x(t)
$$

where $$h(t)$$ is the hidden state, $$x(t)$$ is the input, $$y(t)$$ is the output, and $$A, B, C, D$$ are parameters. $$A$$ governs how the state evolves on its own, $$B$$ how input enters the state, $$C$$ how the state is read out, and $$D$$ is a skip connection from input to output.

Discretized for real data, this becomes a linear RNN:

$$
h_i = \bar{A} h_{i-1} + \bar{B} x_i
$$

$$
y_i = \bar{C} h_i
$$

The bars denote discretized parameters. With step size $$\Delta$$, the standard zero-order hold gives $$\bar{A} = \exp(\Delta A)$$ and $$\bar{B} = (\Delta A)^{-1}(\exp(\Delta A) - I)\,\Delta B$$. The step size sets the timescale at which the continuous system is sampled.

This is the recurrent representation: at inference time only a fixed-size hidden state is needed, with no KV cache growing with sequence length.

### 1.2 The two representations (the key trick)

SSMs have two equivalent computational forms:

| Representation | Form | When used | Cost |
|---|---|---|---|
| Recurrent | $$h_i = \bar{A} h_{i-1} + \bar{B} x_i$$ | Inference (generation) | $$O(1)$$ per token, fixed memory |
| Convolutional | $$y = \bar{K} * x$$ (global convolution) | Training | Parallelizable across sequence |

The convolutional kernel is $$\bar{K} = (C\bar{B},\, C\bar{A}\bar{B},\, C\bar{A}^2\bar{B},\, \ldots)$$, so the whole sequence can be computed as one convolution when the parameters do not depend on the input. This is the key property: training uses the parallel convolutional form (fast, like a Transformer), while generation uses the recurrent form (fast, like an RNN, with constant memory).

The "structured" in Structured SSMs refers to the parameterization of $$A$$, typically diagonal or diagonal-plus-low-rank, which makes the convolution kernel computable efficiently.

### 1.3 The lineage (S4 → Mamba)

| Model | Key idea | Contribution |
|---|---|---|
| S4 | HiPPO initialization for long-range memory | Made the state-space operator computationally tractable |
| S4D / DSS / S5 | Diagonal formulations | Showed much of S4's machinery could be simplified; S5 restored parallel execution through scan-based computation |
| Mamba | Selectivity: $$(\Delta, A, B, C)$$ become input-dependent | Content-dependent filtering of what to remember and forget |
| Mamba-2 | Structured State Space Duality (SSD) | Matmul-dominated core; 2–8× faster than Mamba's fused scan; supports much larger state sizes |

S4's parameters were time-invariant: the same $$A, B, C$$ for every token. Mamba's selectivity fixed S4's expressivity limitations on content-based reasoning. Mamba-2's SSD framework shows that SSMs and attention are two views of the same structured-matrix computation: the recurrence is a semiseparable matrix, which can be decomposed into blocks. Diagonal blocks are computed attention-style with matmuls, off-diagonal blocks with a shorter recurrence.

### 1.4 What SSMs gain

- **Linear scaling.** Cost grows linearly with sequence length, versus quadratic for attention.
- **Constant inference state.** No KV cache. The decoding state is independent of context length.
- **Long-context capability.** Mamba scales efficiently on genomic sequences, processing >1M tokens with only 74K parameters.
- **Training parallelism.** The convolutional form allows parallel training despite the recurrent inference.

### 1.5 What SSMs lose (the structural failure modes)

- **No exact retrieval.** Everything a state-space layer passes from an earlier position to a later one goes through a fixed-width state of width $$N$$. This imposes a rank bound: it cannot copy or retrieve arbitrary tokens from the past. This is a theorem, not an engineering shortfall: with a state of bounded size, the error on a uniform copy task stays high unless the state grows with sequence length (Jelassi et al., 2024), and constant-size RNNs cannot solve associative recall, index lookup, or counting for long contexts (Arora et al., 2024).
- **Associative recall failure.** SSMs struggle to form induction heads, the mechanisms shown to be important for language modeling. Mechanistic studies find that Transformers store key-value associations at the value token via induction, whereas SSMs such as Mamba perform direct retrieval at the final state; Mamba's short convolution component is what makes it the strongest SSM at associative recall.
- **Content-based reasoning weakness.** Early SSMs (S4) had limited expressive power on content-based reasoning tasks. Mamba's selectivity helps, but the fixed-state bottleneck remains.
- **Vision gap.** SSMs "often fall short of the performance gap with state-of-the-art transformers in certain data modalities, notably in vision tasks."
- **Training ecosystem.** "Training SSMs efficiently at scale is still an open problem compared to Transformer-based architectures, which benefit from a well-established optimization ecosystem."

### 1.6 The verdict from the literature

The most precise statement from the 2026 survey:

> "SSMs are competitive with Transformers and more efficient in specific long-context regimes, whereas attention retains an advantage on tasks dominated by exact retrieval and associative recall."

This is why hybrids are the pragmatic answer. Jamba interleaves Mamba and attention layers at a 7:1 ratio and adds mixture-of-experts layers: 52B total parameters with 12B active, and an 8× smaller KV cache than a vanilla Transformer at long context. Its ablations report that pure Mamba struggles with in-context learning while the hybrid succeeds and acquires induction heads. Other hybrids (Bamba, IBM Granite) fuse SSM efficiency with Transformer accuracy.

## Part 2: Mamba in Detail

### 2.1 The selective mechanism

The core of Mamba is making the SSM parameters input-dependent:

$$
\Delta_i = \text{softplus}\left(\text{Linear}(x_i)\right)
$$

$$
B_i = \text{Linear}(x_i), \qquad C_i = \text{Linear}(x_i)
$$

The state transition $$\bar{A}_i$$ is derived from $$A$$ and $$\Delta_i$$. The selection mechanism "adds back input-dependent dynamics" that prior SSMs lacked due to their time-invariance.

What this buys: the model can learn to selectively remember or ignore information based on content. This is what S4 could not do. A token that looks like the end of a clause can drive $$\Delta$$ up (fast forgetting), while a token that opens a quote can drive it down (long memory).

### 2.2 The architecture

Mamba's core design interleaves SSM and feedforward layers with hardware-aware memory management: the selective scan is computed by a parallel scan on the GPU, keeping the expanded state in fast memory. The Mamba-2 reformulation makes the core computation matrix-multiplication dominated, which is why it runs 2–8× faster on modern accelerators. The SSD implementation crosses over with FlashAttention-2 at sequence length 2K and is 6× faster at 16K.

### 2.3 The variants

| Variant | What it adds |
|---|---|
| Jamba | MoE extension; interleaves Mamba + attention at 7:1 |
| Falcon Mamba 7B | Production-scale Mamba |
| Mamba-2 | Structured SSM, matmul-dominated |
| Mamba-4 | Further speed/capacity gains |
| VIM | Vision adaptation |
| DepMamba | Dependency parsing |

### 2.4 The honest assessment

Mamba is not a Transformer replacement. It is a complementary architecture that excels at:

- Long sequences where exact retrieval is not the dominant requirement.
- Genomic, audio, and time-series data where linear scaling matters.
- Hybrid configurations where attention handles retrieval and the SSM handles efficiency.

It is worse than attention at:

- Associative recall and induction heads.
- Exact copying from long contexts.
- Vision tasks.

## Part 3: What Is Subquadratic (subq.ai) Doing?

### 3.1 The claim

Subquadratic emerged from stealth in May 2026 with $29M seed funding and a model called SubQ. The claim:

- 12M token context window (~9M words, ~120 books).
- Subquadratic Sparse Attention (SSA), linear scaling instead of quadratic.
- 56× faster than dense attention at 1M tokens.
- 62.8% FLOP reduction.
- 95.6% RULER score at 128K context.

### 3.2 The mechanism (what is publicly known)

SSA is a learned, content-dependent sparse attention mechanism:

> "Rather than relying on fixed attention patterns or quadratically expensive selection mechanisms like DSA, SSA dynamically selects which positions to attend to based on content. Both selection and attention scale linearly with sequence length, while retaining the ability to access information from anywhere in the context."

The key differentiator from prior sparse attention: earlier methods used fixed patterns (attend to local neighbors, or every Nth token). SSA learns which relationships matter for each input, dynamically.

The efficiency claim: at 4M tokens, SSA requires 575× fewer FLOPs per attention layer during prefill than dense grouped-query attention. The gap grows from 23× at 128K to 575× at 4M.

### 3.3 The product: SubQ Savant

SubQ Savant (December 2026) is the production model:

| Spec | Value |
|---|---|
| Context window | 4M tokens |
| RULER at 4M | 92.6% |
| AA-LCR (multi-doc reasoning) | 84.5% |
| Pricing | $0.10 input / $0.50 output / $0.01 cached per 1M tokens |
| Time to first token | 45s at 4M, 10.28s at 1M |

The training approach: Subquadratic started from an existing open-weight frontier model, replaced dense attention with SSA, and did ~1 trillion tokens of continued pretraining on long artifacts (books, documents, repository-scale code).

The post-training work: graph-based synthetic data generators for long-context retrieval training, and a technique called competence-anchored calibration to address reasoning loops and hallucination tradeoffs.

### 3.4 The controversy

The claims are contested and the evidence is incomplete.

**What is verified:**

- Appen (a commercial evaluation firm) confirmed SubQ was 56× faster than FlashAttention on a raw speed test and scored 89.7% on a tough coding benchmark.
- The theoretical foundation exists: an arXiv paper (Gupta et al., May 2025) proves complexity bounds for subquadratic attention.

**What is not verified:**

- No public technical paper describing SSA. "The engineering that bridges theory to product does not."
- No model card, no architecture diagram sufficient for reproduction.
- Benchmarks are self-reported, run once, with no seeds and no error bars.
- The "independent verification" was paid: Appen is a commercial partner, not an academic lab, and did not get weights or full visibility.

The precedent: Magic.dev announced a 100M-token context window in August 2024 with similar efficiency claims and raised ~$500M. Eighteen months later: no public usage, no independent replication, no peer-reviewed paper.

The honest assessment from an independent researcher:

> "They may have built something real and useful. But the public evidence does not yet justify the stronger claim that they have solved the quadratic attention bottleneck." — Will Depue, former OpenAI

### 3.5 How SubQ differs from SSMs/Mamba

| | SSMs (Mamba) | SubQ (SSA) |
|---|---|---|
| Core mechanism | Linear recurrence with fixed-size state | Learned sparse attention |
| Retrieval capability | Cannot exactly retrieve arbitrary tokens | Claims to retain access from anywhere |
| Scaling | Linear | Linear (claimed) |
| Training | Convolutional form for parallelism | Sparse attention, natively trainable |
| Maturity | Peer-reviewed, multiple variants, production hybrids | Contested, no public technical paper |

SubQ is not an SSM. It is a sparse attention approach. The name "Subquadratic" refers to the scaling, not the state-space paradigm. SSMs and SubQ are two different paths to sub-quadratic sequence modeling: SSMs via recurrence, SubQ via learned sparsity.

## The One-Paragraph Summary

State Space Models (SSMs) are linear recurrent architectures that replace attention's quadratic cost with a fixed-size hidden state, giving linear scaling and constant inference memory. The lineage runs S4 → S4D/S5 → Mamba → Mamba-2. Mamba's key innovation is selectivity, input-dependent parameters that allow content-based filtering. Mamba-2 reformulated the recurrence to be matmul-dominated, running 2–8× faster on modern accelerators. SSMs are competitive with Transformers in long-context regimes but structurally cannot do exact retrieval or associative recall: everything passes through a fixed-width state. This is why hybrids (Jamba: 7:1 Mamba:attention) are the pragmatic answer. Subquadratic (subq.ai) is not an SSM company. It uses Subquadratic Sparse Attention (SSA), a learned, content-dependent sparse attention that dynamically selects which token relationships to compute. It claims 4M-token context at 575× fewer FLOPs than dense attention, with Appen confirming 56× speedup over FlashAttention. But the technical details are not public, benchmarks are self-reported, and the precedent (Magic.dev) suggests caution. SubQ is a sparse-attention approach, not a state-space one: two different paths to the same sub-quadratic goal.
