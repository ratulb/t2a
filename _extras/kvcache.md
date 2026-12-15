---
layout: extra
title: "KV Cache: The Memory That Makes LLM Inference Possible (and Expensive)"
order: 3
description: "Why generation stores keys and values, and why that memory is what makes inference expensive."
---

# KV Cache: The Memory That Makes LLM Inference Possible (and Expensive)

## The Short Answer

The KV cache is a memory structure that stores the Key and Value vectors computed for every token a model has already processed, so that generating the next token does not require recomputing attention over the entire history from scratch. It converts per-token generation from quadratic cost to linear cost, making autoregressive inference practical.

The problem it solves is redundant computation. The cost it introduces is memory. For a 70-billion-parameter model at 128K context, the KV cache alone can consume over 40 GB of GPU memory, rivaling the model weights themselves. The entire field of KV cache optimization exists to manage this trade-off.

## Part 1: The Problem It Solves

### 1.1 Autoregressive generation without a cache

A decoder-only Transformer generates text one token at a time. To generate token $$t+1$$, it must compute attention over all $$t$$ previous tokens. Without caching, the model would recompute the Key and Value projections for every prior token at every step.

Over a generation of $$n$$ tokens, this produces $$O(n^3)$$ total computation. The cubic term comes from attention: at step $$t$$, every one of the $$t$$ tokens attends to every other, costing $$O(t^2)$$ for a fixed head dimension, and summing $$t^2$$ over $$t = 1 \ldots n$$ gives $$O(n^3)$$. The repeated projections add another large term on top.

### 1.2 The causal insight

In a decoder-only architecture with causal masking, the Key and Value projections for token $$i$$ do not change when generating token $$j > i$$. They depend only on the token itself and its position, never on future tokens.

This is the entire justification for caching: once computed, $$K$$ and $$V$$ can be reused forever. The Query is not cached, because it is consumed at the step it is computed and never referenced again. Two tensors survive per token per layer, which is where the factor of 2 in every KV size formula comes from.

### 1.3 What the cache does

With the KV cache, generating token $$t+1$$ requires only:

1. Computing $$Q_{t+1}, K_{t+1}, V_{t+1}$$ from the new token (linear in dimension).
2. Appending $$K_{t+1}, V_{t+1}$$ to the cache.
3. Computing attention: $$Q_{t+1}$$ against all cached $$K_{1..t+1}$$.

Total generation cost drops from $$O(n^3)$$ to $$O(n^2)$$: quadratic, but with a much smaller constant factor because redundant projections are eliminated.

The cache also splits inference into two phases. **Prefill** processes the prompt in parallel and fills the cache; **decode** generates one token at a time and appends to it. Prefill is compute-bound, while decode is memory-bandwidth-bound, because every generated token must read the entire cache.

### 1.4 The memory cost

The cache grows linearly with sequence length and batch size. The formula:

$$
S_{\text{KV}} = s_{\text{batch}} \times l_{\text{seq}} \times 2
\times n_{\text{layers}} \times s_{\text{hidden}} \times p_{\text{recision}}
$$

where 2 accounts for K and V, and precision is the bytes per element (2 for BF16, 1 for FP8, and so on).

More precisely, with $$h_{kv}$$ Key/Value heads of width $$d_h$$:

$$
S_{\text{KV}} = 2 \cdot b \cdot B \cdot L \cdot T \cdot h_{kv} \cdot d_h \quad \text{bytes}
$$

The hidden-size version is the multi-head case, where $$h_{kv} \cdot d_h = s_{\text{hidden}}$$. Grouped-query attention reduces $$h_{kv}$$, which is exactly why it shrinks the cache.

A concrete anchor: Llama-3-70B in BF16 stores 320 KiB per token, so one 128K sequence is about 40 GB. For a 70B model serving 32 concurrent 128K-context requests, cache memory alone would require ~1.37 TB, far exceeding any single GPU.

This is the memory wall: the KV cache becomes the dominant bottleneck in long-context serving, often exceeding the model weights themselves.

## Part 2: The Architectural Solutions

### 2.1 Multi-query attention (MQA, 2019)

**The idea:** share a single Key and Value head across all Query heads.

**The gain:** dramatic reduction in KV cache size, from $$n_h$$ heads to 1.

**The cost:** significant quality degradation in some settings. MQA is a blunt instrument.

### 2.2 Grouped-query attention (GQA, 2023)

**The idea:** partition Query heads into groups; each group shares one Key and Value head.

**The spectrum:** GQA interpolates between MHA (one group per head: full quality, full cache) and MQA (one group total: maximum compression, lower quality). The number of groups controls a continuous compression-quality trade-off.

**The evidence:** GQA achieves substantial cache compression with less than 1 percentage point of quality degradation (approximately 0.68% on CNN/Daily Mail).

**The migration trick:** retraining from scratch is not required. Averaging the K/V weights within each group of an existing MHA checkpoint, then fine-tuning on a small subset (about 5%) of the original training data, recovers quality. This "uptraining" made GQA cheap to adopt, and it is why most open models use it.

### 2.3 Multi-head latent attention (MLA, DeepSeek 2024)

**The idea:** instead of reducing the number of heads, compress the K and V tensors into a low-rank latent vector.

**The mechanism:** the hidden state is projected into a compressed latent coordinate $$c_t^{KV}$$ of dimension 512, plus a decoupled RoPE key of dimension 64. Total per-token persistent state: 576 scalars per layer:

$$
c_t^{KV} = W^{DKV} h_t, \qquad
k_t^{C} = W^{UK} c_t^{KV}, \qquad
v_t^{C} = W^{UV} c_t^{KV}
$$

The decoupled RoPE key exists because rotary position embeddings are position-sensitive and would otherwise block the absorption trick below.

**The compression:** compared to 32-head MHA (8,192 scalars/token), MLA achieves a 92.97% reduction. Compared to 128-head MHA, 98.24%.

**The memory impact:** 128K-context serving (batch size 8) collapses from 960 GB to 67.5 GB, fitting within a single 80 GB H100.

**The decoding trick:** during autoregressive decoding, the projection matrices $$W^{UK}$$ and $$W^{UV}$$ can be absorbed directly into the active Query and Output projections, eliminating runtime latent decompression.

**The catch:** MLA is incompatible with MQA/GQA-style head reduction; it is a different architectural family.

## Part 3: The Memory Management Revolution

### 3.1 PagedAttention (vLLM, 2023)

**The problem:** traditional KV cache allocation is contiguous and pre-reserved for the maximum sequence length. Profiling found that only 20.4–38.2% of allocated KV memory stored actual token states; the rest was fragmentation and over-reservation, wasting 40–60% of available GPU memory.

**The insight:** this is the same pathology that operating systems solved with virtual memory and paging. Kwon et al. (2023) applied paging concepts directly to KV cache storage.

**The mechanism:** the KV cache for each request is divided into fixed-size blocks (default: 16 tokens). A block table maps logical blocks to non-contiguous physical blocks. The attention kernel is modified to perform block-table lookups during computation.

**The gains:**

- Memory waste reduced from 60.6% to under 6%.
- 2–8× higher batch sizes.
- Copy-on-write semantics for beam search and parallel sampling (shared prefixes).
- Reference counting for deferred deallocation.

**The cost:** custom attention kernels are required. Every new attention implementation (FlashAttention, FlashInfer, xFormers) must be adapted to the paged memory layout.

**The status:** vLLM is now the most widely deployed open-source LLM serving framework, and PagedAttention is its foundation.

### 3.2 RadixAttention (SGLang)

**The idea:** automatically reuse KV cache across requests that share prefixes.

**The mechanism:** token sequences are mapped to their corresponding KV cache entries in a radix tree. When a new request arrives with a shared prefix, the cache is reused instead of recomputed.

**The scope:** applies in multi-GPU environments; each GPU keeps its own shared cache under tensor parallelism.

### 3.3 Prompt caching (commercial)

**The idea:** a large portion of LLM prompts contain frequently reused text: system messages, common instructions, document context.

**The implementations:**

- ChatGPT routes API requests with the same prompt to the same server that previously handled them.
- Claude provides up to four cache breakpoints that split prompts into multiple cacheable segments.
- Ollama, llama.cpp, and TensorRT-LLM all support prompt caching.

**The limitation:** prefix caching accelerates only the prefill phase, not the decode phase. If the bottleneck is long decoding, prefix caching gains are limited.

## Part 4: The Compression Frontier (2025–2026)

### 4.1 Quantization: reducing bit-width

**The idea:** store the KV cache in lower precision (INT8, INT4, or lower) to reduce memory footprint.

**The evidence (2026 benchmark):**

- INT8 cache was indistinguishable from BF16 in retrieval accuracy.
- KIVI INT4 kept every needle (30/30) on both models at under a third of the bytes.
- Qwen3's 2,048-token context cache shrank from 224 MiB to 70 MiB with no measured loss in retrieval and a 1.01% rise in perplexity.

**The critical caveat:** the layout matters more than the bit width. Qwen3's larger cache (8 KV heads of 128 dimensions) tolerated INT4 better than Qwen2.5's smaller cache (2 KV heads of 64 dimensions). More heads give the needle more independent places to survive.

**The warning:** at 32K+ context or on 7B+ models, quantization error accumulates over more tokens.

### 4.2 Eviction: dropping less important tokens

**The idea:** not all cached tokens contribute equally to attention, so drop the least important ones.

**The problem:** most eviction methods are question-agnostic; they decide importance without knowing what the user will ask.

**The evidence (2026 benchmark at 25% budget):**

| Method | Needles retrieved |
|---|---|
| Sliding window | 6 of 30 |
| Attention sinks | 9 of 30 |
| One-shot H2O | 11 of 30 |
| Question-aware SnapKV | 30 of 30 |

**The finding:** every recency-based rule lost needles placed at 5% and 25% depth. A sliding window without sinks raised perplexity 73 to 451 times. A cheap eviction rule can silently break a deployment.

### 4.3 Hybrid compression: quantization + eviction

**HqeKV (ACL 2026):** combines quantization and eviction into a single optimizer that selects the best compression action for each cached element. It uses a joint K–V importance metric for more accurate assessment, and supports flexible conversion across multiple quantization precision levels.

**VerKV (2026):** provides $$(\epsilon, \delta)$$ guarantees for approximating attention on any given query. It maintains a compact set of query-agnostic pivotal tokens on GPU plus a token-level sketch of the full cache, with the complete cache in CPU memory. At inference, it estimates the relative error; if within tolerance, it proceeds without host memory access. Otherwise, it performs query-aware retrieval to fetch additional tokens.

**The result:** near-dense performance (90–100% of dense quality at 32K context) while reducing GPU memory footprint by 8–32× and keeping CPU-to-GPU fetches within 2–23% of the cache per generated token.

### 4.4 Architectural compression: self-pruning Transformers

**Universal Attention (IBM Research, COLM 2026):** a unifying framework for decay mechanisms that captures complex key statistics while preserving expressive RoPE embeddings and softmax attention. The composite decay mechanism acts as a natural, adaptive pruning criterion, removing tokens that contribute least to the attention computation.

**The result:** state-of-the-art compression on natural language and synthetic task data, with superior long-context generalization and 10× compression at length 16K.

### 4.5 Lossy compression: PackKV

**PackKV (IEEE 2026):** lossy compression tailored to KV cache data characteristics, with co-designed compression algorithms and system architecture. It is compatible with the dynamically growing nature of the cache.

**The result:** 153.2% higher memory reduction for the K cache and 179.6% for the V cache compared to state-of-the-art quantization at the same accuracy drop. It delivers 75.7% throughput improvement for K and 171.7% for V compared to cuBLAS matrix-vector multiplication kernels.

### 4.6 Offloading: GPU → CPU

**The idea:** when the cache exceeds GPU HBM, offload it to CPU memory. The bottleneck shifts to CPU-to-GPU data movement.

**GroupKV (2026):** for diffusion LLM inference, it partitions context into contiguous groups and performs coarse-to-fine sparse selection. It exploits cross-layer consistency for predictive prefetching, improving end-to-end inference performance by up to 3.73× in offload-based long-context settings.

## Part 5: Who Is Doing What (The Landscape)

| Organization | Contribution | Status |
|---|---|---|
| vLLM / UC Berkeley | PagedAttention, the foundation of modern serving | Deployed, industry standard |
| DeepSeek | Multi-Head Latent Attention (MLA), 92.97% compression | In production (DeepSeek-V3/R1) |
| SGLang | RadixAttention, automatic prefix reuse | Deployed |
| OpenAI / Anthropic | Prompt caching (commercial) | Production |
| IBM Research | Universal Attention, self-pruning transformers | Research (COLM 2026) |
| Various (HqeKV, VerKV, PackKV, GroupKV) | Hybrid compression, bounded-error retrieval, lossy compression, offloading | Research (2026) |

## The One-Paragraph Summary

The KV cache stores Key and Value vectors for every processed token so that autoregressive generation does not recompute attention over the full history at every step. It reduces generation cost from $$O(n^3)$$ to $$O(n^2)$$, but introduces a memory cost that grows linearly with context length and batch size: over 40 GB for a 70B model at 128K context. The architectural solutions are MQA (share one KV head), GQA (share KV heads within groups, <1% quality loss), and MLA (compress KV into a low-rank latent, 92.97% reduction, used in DeepSeek). The memory management revolution is PagedAttention (vLLM), which applies OS paging concepts to eliminate 40–60% fragmentation waste and enable 2–8× higher batch sizes. The 2026 compression frontier combines quantization (INT4 KIVI keeps 30/30 needles at under a third of the bytes), eviction (question-aware SnapKV retrieves 30/30 vs. 6/30 for a sliding window), hybrid methods (HqeKV, VerKV with bounded-error guarantees), architectural pruning (Universal Attention, 10× compression at 16K), lossy compression (PackKV, 153–179% higher reduction), and offloading (GroupKV, 3.73× speedup for diffusion LLMs). The persistent tension: quantization error accumulates at long context, eviction rules can silently break deployments, and the layout of the cache matters more than the bit width.
