---
layout: extra
title: "Mixture of Experts (MoE): A Primer"
order: 8
description: "Sparse mixture of experts: more parameters without more compute per token."
---

# Mixture of Experts (MoE): A Primer

## The Short Answer

MoE is a sparse architecture that decouples a model's total parameter count from its per-token compute cost. Instead of every token passing through one dense feed-forward network (FFN), each MoE layer contains many "expert" FFNs and a learned router that sends each token to only a small subset of them. The result: a model can hold hundreds of billions of parameters while activating only a few billion per token, giving it the capacity of a giant model at the inference cost of a much smaller one.

The defining tension of 2026: MoE is now the default architecture for frontier models, but its economics are shifting from "how to scale" to "how to serve." DeepSeek-V3/R1 (671B total / 37B active), Qwen3 (128 experts, 8 active), and Llama 4 all use fine-grained MoE. Frontier research is no longer about whether to use MoE; it is about expert heterogeneity, dynamic activation, on-device deployment, and the all-to-all communication bottleneck.

## Part 1: How MoE Actually Works

### 1.1 The core mechanism

A standard Transformer block contains two operations: attention and a feed-forward network (FFN). In contemporary models, most parameters live in the FFNs, since the FFN typically widens each token's vector by a factor of several before projecting back. MoE replaces the single FFN with multiple expert FFNs plus a router.

For a token with hidden state $$h(x)$$:

1. **The router computes a score for each expert:**

$$
s_i(x) = W_g^{\top} h(x) + b_i
$$

2. **Select the top-$$k$$ experts** (typically $$k=1$$ or $$k=2$$, but modern fine-grained models use $$k=8$$ out of 128).

3. **Combine expert outputs, weighted by router probabilities:**

$$
y = \sum_{i \in \mathcal{T}} p_i(x)\, E_i(x)
$$

where $$\mathcal{T}$$ is the set of selected experts, $$p_i$$ their normalized gate weights, and $$E_i(x)$$ the output of expert $$i$$.

The router itself is a small learned network. Its job is to decide which experts should process each token. Because only $$k$$ of $$E$$ experts run for a given token, the compute per token scales with $$k$$, while the parameter count scales with $$E$$.

### 1.2 The numbers that define modern MoE

The sparsity ratio is the key economic variable. Different models sit at very different points:

| Model | Total Experts | Active per Token | Activation Ratio | Total / Active Params |
|---|---|---|---|---|
| Mixtral-style | 8 | 2 | 1/4 (25%) | ~8× |
| Qwen3-MoE | 128 | 8 | 1/16 (6.25%) | ~16× |
| DeepSeek-V3/R1 | — | — | — | 671B / 37B (~18×) |

Qwen3's 128-expert, 8-active configuration is fine-grained expert segmentation: many small experts, few activated, high sparsity. This is a substantial shift from Mixtral's coarse 8-expert, 2-active design. Fine-grained segmentation gives the router more combinations to choose from, so it can compose a token's computation more precisely, at the cost of a larger routing and communication problem.

### 1.3 What experts actually specialize in

The naive hypothesis is that experts specialize by topic (a "geography expert," a "code expert").

The experimental evidence says otherwise. A 2026 experiment that deliberately mis-routed tokens at different layers found that MoE layers perform different functions by depth:

| Layer depth | What wrong-routing breaks | What experts actually do |
|---|---|---|
| Early layers | Builds token representation; corruption makes downstream processing meaningless | Representation building |
| Middle layers | Retrieves the fact ("Paris") but then loops it endlessly; cannot organize thoughts | Fact retrieval + thought organization |
| Late layers | Recognizes words should appear but does not generate tokens | Converting internal representation to actual tokens |

The conclusion: experts are not topic specialists. They are computation specialists. Early experts build representations, middle experts retrieve facts and organize reasoning, late experts finalize token choices. This is a fundamentally different mental model from "a geography expert for Eiffel Tower prompts."

## Part 2: What Is Gained (And What It Costs)

### 2.1 The gains

**Capacity without proportional compute.** A 30B-parameter MoE with 3B active per token has the representational capacity of a 30B model but the inference cost of a 3B model. This is the entire point.

**Inference speedup.** MoE conditional computation reduces FLOPs and accelerates inference by 2–4× compared with dense counterparts. On-device MoE (MobileMoE) delivers 1.8–3.8× faster prefill and 2.2–3.4× faster decode than dense baselines at comparable INT4 memory.

**Scalability.** MoE enables models to scale to hundreds of billions or trillions of parameters without proportionally increasing computational overhead. This is why every frontier lab uses it.

**Task-specific performance.** MoE improves task-specific performance and sample efficiency, especially in multitask or multilingual settings.

### 2.2 The costs

**Memory is not sparse.** Even though only 8 of 128 experts activate per token, all 128 experts must be loaded into memory. A typical MoE-LLM like Mixtral 8×7B requires nearly 90 GB of GPU memory; DeepSeek-VL2-L demands over 50 GB. Sparsity saves compute, not memory.

**The all-to-all communication bottleneck.** In distributed training and inference, experts are split across devices. Every token must be dispatched to its assigned experts and its output returned, an all-to-all communication operation that is "a significant bottleneck in MoE layer execution." This is why Wide Expert Parallelism (EP) and communication overlap (DeepEP) are active research areas.

**Load balancing.** If the router sends most tokens to a few experts, those experts saturate (token dropping: each expert has a bounded buffer, so overflow tokens are discarded) while others idle (wasted capacity). The classic fix is an auxiliary load-balancing loss that encourages uniform routing. But the Switch Transformer paper's own analysis shows the claimed loss does not actually guarantee uniformity: the minimal value can be achieved by non-uniform distributions. Modern models (DeepSeek-V3) use aux-loss-free routing to avoid this tension.

**Expert collapse.** If $$k=1$$ (Switch routing), some experts may never activate, a condition called routing collapse. This is why $$k=2$$ (GShard) provides redundancy at the cost of doubling expert computation.

## Part 3: The Frontier Models (Late 2026)

### 3.1 The production landscape

**DeepSeek-V3/R1 (671B total / 37B active).** The canonical fine-grained MoE: Multi-head Latent Attention (MLA) for 5–10× KV compression, aux-loss-free routing, and DeepEP for communication overlap. This is the architecture that demonstrated pure RL reasoning at frontier scale.

**Qwen3-MoE (128 experts, 8 active).** Fine-grained segmentation with no shared experts (unlike Qwen2.5-MoE and DeepSeekMoE). Shared experts are always active and absorb common patterns, freeing the routed experts to specialize. Activation ratio 1/16, substantially sparser than Mixtral-style 1/4.

**Llama 4.** MoE architecture with sparsity economics comparable to DeepSeek.

**Kimi K3 (2.8T total, 104B active).** The current extreme: Kimi Delta Attention (KDA), Attention Residuals (AttnRes), and Stable LatentMoE, claiming ~2.5× scaling efficiency improvement.

### 3.2 The architectural innovations

**Grove MoE (EMNLP 2026): heterogeneous experts.** Inspired by big.LITTLE CPU architecture, Grove MoE uses experts of varying sizes with adjugate experts and dynamic activation. Instead of activating a fixed number of parameters per token, it activates 3.14–3.28B parameters dynamically based on token complexity. Built by upcycling Qwen3-30B-A3B (turning a dense model into an MoE by replicating its FFN into multiple experts), it matches state-of-the-art open-source models of similar or larger size.

**AnyExperts (IEEE 2026): on-demand allocation for multimodal.** Replaces rigid top-$$k$$ routing with importance-driven expert allocation: semantically rich tokens get more real experts, while redundant tokens use "virtual experts." On general image/video tasks it achieves comparable accuracy with 40% fewer real expert activations; on text-dense tasks it maintains performance with 10% fewer real experts.

**MobileMoE (NeurIPS 2026): on-device MoE.** Sub-billion active parameters (0.3–0.9B active, 1.3–5.3B total). It establishes a Pareto frontier for on-device LLMs: matches or exceeds leading on-device dense LLMs with 2–4× fewer inference FLOPs, and matches the state-of-the-art MoE OLMoE-1B-7B with up to 60% fewer parameters.

**MC# (IEEE 2026): aggressive compression.** Combines static quantization (Pre-Loading Mixed-Precision Quantization) with dynamic expert pruning (Online Top-any Pruning). On DeepSeek-VL2 it achieves 6.2× weight reduction at an average of 2.57 bits with only a 1.7% accuracy drop. OTP further reduces expert activation by 20% with less than 1% performance loss.

**DynMoE / XMoE / AdapMoE: dynamic activation.** Rather than fixed top-$$k$$, these methods let each token dynamically select how many experts to activate based on complexity. DynMoE achieves 1.37× speedup with 9% sparsity; XMoE uses smaller, more numerous experts with threshold-based activation.

### 3.3 The serving revolution

The bottleneck for MoE in production is no longer the model; it is the serving infrastructure. Serving splits into prefill (the prompt processed in parallel) and decode (tokens generated one at a time); inter-token latency (ITL) is the delay between successive decoded tokens, which determines perceived responsiveness.

**Wide Expert Parallelism (Wide-EP).** Replaces naive tensor-parallel slicing with Expert Parallelism (EP) plus Data-Parallel attention, paired with NIXL RDMA Prefill-Decode disaggregation (NVIDIA Dynamo, vLLM V1, SGLang).

**DeepEP overlap.** Hides NVLink 5.0 / Ultra Ethernet RDMA all-to-all dispatch behind dual-microbatch compute. Dynamic EPLB live-replicates hot experts via symmetric memory to hold skew ≤ 1.18×.

**Blast-radius governance.** Enforces interconnect utilization ceilings (≤ 82%), expert-skew ceilings, and warm EP=16 standby failover on GPU XID faults, rather than optimizing aggregate throughput alone.

The modeled target for a 64-GPU FP8 MoE platform: 2.85× throughput at 1,420 tok/s/GPU, −58.2% P99 ITL to 36 ms, and −64.9% output cost from USD 1.17 to USD 0.41 per 1M tokens.

## Part 4: The Open Challenges

1. **Memory wall.** Sparsity saves compute, not memory. All experts must be resident. Compression (MC#) and offloading (expert cache policies) are active workarounds, not solutions.
2. **Communication bottleneck.** All-to-all dispatch is the dominant latency source. Hierarchical communication (intra-node gather → inter-node) and RDMA overlap are mitigations.
3. **Load balancing vs. specialization.** Uniform routing wastes capacity on irrelevant experts; specialized routing risks collapse. The aux-loss-free approach (DeepSeek-V3) is the current compromise.
4. **Expert diversity and calibration.** The survey literature flags "ensuring expert diversity, accurate calibration, and reliable inference aggregation" as essential but unsolved.
5. **The router's opacity.** The router selects experts, but why it selects one over another for a given token is not known. The layer-depth experiment is one of the few mechanistic probes; most routing behavior remains a black box.

## The One-Paragraph Summary

MoE replaces each dense FFN with many expert FFNs plus a learned router that sends each token to a small subset (typically 1–8 of 8–128 experts). This decouples total parameter count from per-token compute: DeepSeek-V3 holds 671B parameters but activates 37B; Qwen3 holds 128 experts but activates 8. Experts are not topic specialists; they are computation specialists by depth: early experts build representations, middle experts retrieve facts and organize thoughts, late experts convert representations to tokens. The gains are 2–4× inference speedup and scalable capacity; the costs are that all experts must be loaded in memory (sparsity saves compute, not memory), all-to-all communication is a bottleneck, and load balancing is fragile. The 2026 frontier is heterogeneous experts (Grove MoE), on-demand allocation (AnyExperts), on-device MoE (MobileMoE), aggressive compression (MC#: 6.2× weight reduction with 1.7% accuracy drop), and serving infrastructure (Wide-EP, DeepEP overlap, NIXL RDMA). The persistent challenges are the memory wall, the communication bottleneck, and the router's opacity.
