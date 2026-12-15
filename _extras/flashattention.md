---
layout: extra
title: "FlashAttention: The IO-Aware Attention Algorithm"
order: 2
description: "Exact attention that is faster because it counts memory traffic, not just FLOPs."
---

# FlashAttention: The IO-Aware Attention Algorithm

## The Short Answer

FlashAttention is an exact attention algorithm that is faster and more memory-efficient because it is "IO-aware": it accounts for the cost of reading and writing between GPU memory levels, not just the number of floating-point operations.

The problem it solves is memory bandwidth, not compute. Standard attention computes an $$N \times N$$ attention matrix, writes it to GPU High Bandwidth Memory (HBM), and reads it back for softmax. On modern GPUs, compute speed has outpaced memory speed, so attention is memory-bound: the GPU sits idle waiting for data to move. FlashAttention restructures the computation so the attention matrix never leaves the fast on-chip SRAM.

The result: 2–4× wall-clock speedup, linear memory in sequence length, and the ability to train with 16K+ contexts that previously caused out-of-memory errors.

## Part 1: The Problem It Solves

### 1.1 Attention is memory-bound, not compute-bound

Standard self-attention for sequence length $$N$$ and head dimension $$d$$:

1. Compute $$S = QK^{\top}$$ (an $$N \times N$$ matrix).
2. Compute $$P = \text{softmax}(S)$$.
3. Compute $$O = PV$$.

The FLOPs are quadratic in $$N$$, but that is not the real bottleneck. The real bottleneck is HBM traffic: the $$N \times N$$ matrices $$S$$ and $$P$$ must be written to HBM and read back. For long sequences, this dominates runtime.

On modern GPUs, compute speed has outpaced memory speed. An algorithm that reduces FLOPs but still moves the same amount of data may not run faster. FlashAttention's insight is to make the algorithm IO-aware: minimize reads and writes between GPU HBM and on-chip SRAM.

The paper's IO analysis makes this precise. For sequence length $$N$$, head dimension $$d$$, and SRAM size $$M$$:

| Algorithm | HBM accesses |
|---|---|
| Standard attention | $$\Theta(Nd + N^2)$$ |
| FlashAttention | $$\Theta(N^2 d^2 M^{-1})$$ |

For typical values ($$d = 64$$–$$128$$, $$M \approx 100$$ KB), $$d^2$$ is much smaller than $$M$$, so FlashAttention performs many times fewer HBM accesses. The paper also proves a matching lower bound: no exact attention algorithm can asymptotically improve on this for all SRAM sizes.

The concrete effect on GPT-2 medium (sequence 1024, head dim 64, 16 heads, batch 64) on an A100:

| Attention | GFLOPs | HBM read/write (GB) | Runtime (ms) |
|---|---|---|---|
| Standard | 66.6 | 40.3 | 41.7 |
| FlashAttention | 75.2 | 4.4 | 7.3 |

FlashAttention does *more* FLOPs (recomputation in the backward pass) yet runs 5.7× faster, because HBM traffic, not arithmetic, determines runtime.

### 1.2 The memory hierarchy

| Memory level | Size | Speed | Role |
|---|---|---|---|
| HBM (High Bandwidth Memory) | Tens of GB (80 GB on an H100, ~3.35 TB/s) | Slower | Main GPU memory; holds Q, K, V, O |
| SRAM (on-chip) | Hundreds of KB per SM (192 KB on A100, 228 KB on H100) | Much faster | Scratchpad for tiled computation |

Standard attention materializes the full $$N \times N$$ matrix in HBM. FlashAttention computes attention block by block in SRAM, never writing the full matrix to HBM.

## Part 2: The Two Core Techniques

### 2.1 Tiling with online softmax

**The challenge:** softmax requires a global reduction (the sum of exponentials over the entire row). If the input is processed in blocks, the final softmax cannot be computed until all blocks have been seen.

**The solution:** online softmax. Running statistics are maintained, the current maximum $$m$$ and the running sum $$\ell$$, and updated as each block is processed. When a new block has a larger maximum, the accumulated output is rescaled. The final result is mathematically identical to standard softmax.

For a block with scores $$S_{ij}$$, block row max $$\tilde{m}_{ij} = \text{rowmax}(S_{ij})$$, exponentials $$\tilde{P}_{ij} = \exp(S_{ij} - \tilde{m}_{ij})$$, and block row sum $$\tilde{\ell}_{ij} = \text{rowsum}(\tilde{P}_{ij})$$, the update is:

$$
m_i^{\text{new}} = \max(m_i, \tilde{m}_{ij})
$$

$$
\ell_i^{\text{new}}
= e^{m_i - m_i^{\text{new}}}\,\ell_i
+ e^{\tilde{m}_{ij} - m_i^{\text{new}}}\,\tilde{\ell}_{ij}
$$

$$
O_i \leftarrow \text{diag}(\ell_i^{\text{new}})^{-1}
\left(
\text{diag}(\ell_i)\, e^{m_i - m_i^{\text{new}}}\, O_i
+ e^{\tilde{m}_{ij} - m_i^{\text{new}}}\, \tilde{P}_{ij} V_j
\right)
$$

The algorithm:

- Divide $$Q$$ into row blocks, and $$K$$ and $$V$$ into column blocks.
- For each block pair, compute $$S_{ij} = Q_i K_j^{\top}$$ on chip.
- Update the running max $$m$$, running sum $$\ell$$, and output accumulator $$O$$.
- Never write $$S$$ or $$P$$ to HBM.

### 2.2 Recomputation (not storing the attention matrix)

**The challenge:** the backward pass needs the attention weights $$P$$ to compute gradients. Standard attention stores $$P$$ from the forward pass, an $$N \times N$$ matrix in HBM.

**The solution:** do not store $$P$$. Store only the softmax normalization factor (logsumexp, size $$N$$). In the backward pass, recompute the attention blocks on chip from $$Q$$, $$K$$, $$V$$, and the stored statistics.

**The trade-off:** more FLOPs in the backward pass, but dramatically less HBM traffic. Since attention is memory-bound, the trade is favorable. It is selective gradient checkpointing, except that it is faster rather than slower.

## Part 3: The Evolution (FlashAttention 1 → 4)

### 3.1 FlashAttention-1 (2022)

The foundation: tiling, online softmax, and recomputation. Exact attention, with no approximation.

Results:

- 15% end-to-end speedup on BERT-large (seq. 512) vs. the MLPerf 1.1 record.
- 3× speedup on GPT-2 (seq. 1K).
- 2.4× speedup on Long Range Arena (seq. 1K–4K).
- The first Transformer to achieve better-than-chance performance on Path-X (16K) and Path-256 (64K).

### 3.2 FlashAttention-2 (2023)

Better parallelism and work partitioning. FlashAttention-1 reached only 25–40% of theoretical peak FLOPs. Key changes:

- **Parallelize over sequence length** in addition to batch and heads, improving GPU occupancy. In the backward pass this means parallelizing over column blocks with atomic adds for $$dQ$$.
- **Reduce non-matmul FLOPs** by simplifying the online softmax rescaling (a single logsumexp).
- **Split-Q instead of split-K between warps**: each warp owns a slice of the output, so no cross-warp reduction through shared memory is needed.

Results: ~2× speedup over FlashAttention-1, reaching 50–73% of theoretical peak FLOPs on A100, and up to 10× faster than a standard PyTorch attention implementation.

### 3.3 FlashAttention-3 (2024)

Hopper-native optimization (H100), where FlashAttention-2 reached only ~35% utilization. Key techniques:

- **Warp specialization:** different warps handle data loading (producer, via the Tensor Memory Accelerator) versus computation (consumer, via WGMMA), overlapping them.
- **Ping-pong scheduling and interleaved GEMM-softmax pipelining:** the softmax of one warpgroup is overlapped with the matrix multiplies of another, hiding instruction latency. This matters because the exponential runs on special-function units with far lower throughput than tensor cores.
- **Incoherent processing for FP8:** multiply $$Q$$ and $$K$$ by a random orthogonal matrix (implemented as a Hadamard transform with random sign flips) before quantizing. The product $$QK^{\top}$$ is unchanged, but outliers are spread out, reducing quantization error. Combined with block quantization, this is 2.6× more accurate than a baseline FP8 attention.

Results:

- 1.5–2.0× faster than FlashAttention-2 on H100.
- 740 TFLOPs/s in FP16 (75% utilization), up to 840 TFLOPs/s (85% utilization) in some benchmarks.
- Up to 3–16× faster than standard attention.
- Surpasses NVIDIA's closed-source cuDNN library for medium/long sequences (1K+).

### 3.4 FlashAttention-4 (2025–2026)

Blackwell-native optimization (B200, GB200). The hardware shift: tensor core throughput doubled, but shared memory bandwidth and exponential units scaled more slowly, an asymmetric hardware scaling.

Key techniques:

- Redesigned pipelines exploiting fully asynchronous MMA and larger tile sizes.
- Software-emulated exponential via cubic polynomial approximation, moving `exp()` work from limited SFUs to general CUDA cores and reducing the softmax bottleneck.
- Conditional softmax rescaling: rescale only when the new maximum is significantly larger, reducing rescale frequency ~10×.
- Tensor memory and 2-CTA MMA mode to reduce shared memory traffic.

Results:

- Up to 1.3× speedup over cuDNN 9.13 and 2.7× over Triton on B200.
- 1613 TFLOPs/s (71% utilization) in BF16.
- Implemented in CuTe-DSL embedded in Python, with 20–30× faster compile times than C++ template approaches.

Status (late 2026): the forward pass is functional on Blackwell; the backward pass still lacks GQA support and some features. Blackwell support is being merged into official releases.

## Part 4: Where FlashAttention Is Used

FlashAttention is not a model architecture. It is a kernel-level optimization that plugs into existing attention implementations, and its adoption is broad and deep.

### 4.1 Integrated into ML frameworks

| Framework | Integration |
|---|---|
| PyTorch Core | `nn.Transformer` |
| HuggingFace Transformers | Ongoing integration |
| Microsoft DeepSpeed | Inference engine |
| NVIDIA Megatron-LM | Large-scale LLM training |
| MosaicML Composer | Efficient training |
| EleutherAI GPT-NeoX | Research training |
| PaddlePaddle | `paddle.nn.functional.flash_attention` |

### 4.2 MLPerf benchmarks

FlashAttention yielded the fastest BERT training on cloud instances in MLPerf 2.0 and 2.1. NVIDIA used techniques from FlashAttention to speed up its own BERT implementation.

### 4.3 Production LLM training and inference

- PubMedGPT 2.7B (Stanford CRFM): FlashAttention nearly halved total training time.
- Meta's AITemplate: up to 5.3× speedup on BERT inference.
- NVIDIA FasterTransformer: used for GPT inference speedup.
- Kernl: up to 12× speedup for Transformer inference.
- Stable Diffusion (diffusers): integrated, with the fastest Stable Diffusion inference engine via Meta's AITemplate.
- OpenFold / Uni-Fold (protein models): 2.6–3× faster than AlphaFold.

### 4.4 Different implementations

| Implementation | Notes |
|---|---|
| Triton (OpenAI) | Python-based parallel programming language |
| xformers (Meta) | Memory-efficient attention in a similar spirit; dispatches to the fastest available |
| Metal | Port to Apple silicon mobile GPUs |

## The One-Paragraph Summary

FlashAttention is an IO-aware exact attention algorithm that restructures attention computation to minimize reads and writes between GPU HBM and on-chip SRAM. Standard attention is memory-bound: the $$N \times N$$ attention matrix is written to HBM and read back, dominating runtime on long sequences. FlashAttention uses two techniques: tiling with online softmax (compute attention block by block in SRAM, never materializing the full matrix) and recomputation (store only the softmax normalization factor, recompute attention blocks in the backward pass). The result is 2–4× wall-clock speedup, linear memory in sequence length, and the ability to train with 16K+ contexts. The evolution: FlashAttention-1 (tiling + recomputation) → FlashAttention-2 (better parallelism, 2× speedup, 50–73% of A100 peak) → FlashAttention-3 (Hopper-native warp specialization + FP8, 740–840 TFLOPs/s, 75–85% utilization on H100, surpassing cuDNN) → FlashAttention-4 (Blackwell-native, software-emulated exponential, 1613 TFLOPs/s on B200, 20–30× faster compile via CuTe-DSL). It is integrated into PyTorch, HuggingFace, DeepSpeed, and Megatron-LM, and used in production for LLM training (PubMedGPT), inference (FasterTransformer, AITemplate), and protein models (OpenFold).
