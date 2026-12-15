---
layout: extra
title: "The Evolution of Language Models: From n-grams to the Post-Scaling Frontier"
order: 16
description: "Four generations of language models, from n-grams to the post-scaling frontier."
---

# The Evolution of Language Models: From n-grams to the Post-Scaling Frontier

## The Short Answer

Language models have evolved through four distinct generations: statistical n-gram models (1990s), neural language models (2000s–2013), pre-trained transformers (2017–2020), and large language models (2020–present). The Transformer architecture (2017) was the pivotal break, replacing sequential recurrence with parallel self-attention and enabling scale.

The current state (late 2026) is defined by three simultaneous shifts:

1. **The scaling hypothesis is being challenged.** Tiny Recursive Models (TRMs) with as few as 7 million parameters outperform GPT-4-class models on complex reasoning benchmarks like ARC-AGI-2, using ~300× less energy. "Algorithmic depth" is emerging as an alternative to architectural width.
2. **Architecture is diversifying.** The pure Transformer is being hybridized: Mamba-style state-space models, linear attention, Mixture-of-Block Attention (MoBA), and Mixture-of-Value Attention (MoVA) are all in production.
3. **Open-weight Chinese models are setting the pace.** Kimi K3 (2.8T params, 1M context), DeepSeek's MoE innovations, and Qwen are now benchmarks that Western labs measure against.

## Part 1: The Four Generations

### Generation 1: Statistical language models (1990s)

**The mechanism:** n-gram models estimate the probability of a word given the previous *n* words by counting occurrences in a corpus:

$$
P(w_t \mid w_{t-n+1}, \ldots, w_{t-1})
= \frac{\text{count}(w_{t-n+1}, \ldots, w_t)}
       {\text{count}(w_{t-n+1}, \ldots, w_{t-1})}
$$

**The fatal limitations:**

- Storage grows exponentially with *n*, which restricts *n* to 2 or 3.
- Rare or unseen sequences get zero probability, causing overfitting (smoothing only partially patches this).
- No generalization: "the cat sat" and "the dog sat" are unrelated counts.

**The takeaway:** statistical models could only see a tiny window of context and had no notion of semantic similarity.

### Generation 2: Neural language models (2000s–2013)

**The break:** instead of counting, use neural networks to learn dense vector representations of tokens.

**The progression:**

- MLPs (Bengio et al., 2003) learned word embeddings but were limited to very short contexts.
- RNNs and LSTMs captured sequential dependencies and longer context.
- Word2Vec and GloVe provided distributed semantic structure: similar words got similar vectors.

**The remaining bottleneck:** RNNs process tokens sequentially. Computation cannot be parallelized across a sequence, and long-range dependencies still degrade through vanishing gradients.

### Generation 3: Pre-trained Transformers (2017–2020)

**The pivotal break:** the Transformer (Vaswani et al., 2017) replaced recurrence with self-attention.

**What changed:**

- Every token can attend to every other token in parallel, with no sequential loop.
- Training efficiency improved dramatically because computation is parallelizable.
- Long-range dependencies are captured directly, not through a compressed hidden state.

**Two divergent paths emerged:**

| Model | Architecture | Objective | Strength |
|---|---|---|---|
| BERT (2018) | Encoder-only | Masked language modeling | Understanding: QA, inference |
| GPT (2018–) | Decoder-only | Autoregressive next-token prediction | Generation: coherent long text |

**The paradigm that followed:** pre-train on massive unlabeled corpora, then fine-tune on downstream tasks.

### Generation 4: Large language models (2020–present)

**The break:** scale itself produced emergent abilities not present in smaller models: in-context learning, few-shot reasoning, complex generation.

**The milestones:**

- GPT-3 (175B parameters, 2020): demonstrated few-shot learning through in-context examples.
- InstructGPT / RLHF (2022): aligned models to follow instructions.
- ChatGPT (2022): brought LLMs to the public.
- GPT-4, Claude, Gemini: multimodal, long-context, agentic.

**The defining characteristic of this generation:** the shift from "language modeling" to "general-purpose task solving."

## Part 2: The Current State of Affairs (Late 2026)

### 2.1 The scaling hypothesis under pressure

For years, the field operated on a simple premise: more parameters plus more data equals more capability. That premise is now being questioned from two directions.

**Direction 1: the efficiency wall.** Training and deploying frontier models is "extremely costly and slow," with energy consumption a growing concern. The quadratic cost of attention over long contexts is a "prohibitive overhead."

**Direction 2: the reasoning gap.** The "Recursion Renaissance" review (2026) documents a strategic shift between late 2025 and early 2026: large foundational models hit an "Efficiency Wall" and a "Reasoning Gap."

**The alternative: Tiny Recursive Models (TRMs).** Developed by Samsung SAIL Montréal, TRMs use as few as 7 million parameters to outperform state-of-the-art LLMs on complex reasoning tasks. The mechanism is iterative self-correction and a single-network loop used for both latent reasoning and solution refinement. On ARC-AGI-2, Sudoku-Extreme, and Maze-Hard, TRMs consume approximately 300× less energy than comparable GPT-4-class models.

**What this means:** "algorithmic depth," the number of iterative reasoning steps a model can perform, may matter more than "architectural width" (parameter count). This is a fundamental reframing of what "scale" means.

### 2.2 Architectural diversification: the hybrid era

The pure Transformer is no longer the only option. Multiple architectural families are in production, each addressing a specific Transformer weakness.

**The long-context problem.** Standard self-attention has quadratic complexity in sequence length. For 1M-token contexts this is prohibitive. Three competing solutions:

| Approach | Mechanism | Trade-off |
|---|---|---|
| Sparse attention (Longformer, etc.) | Predefined patterns (window, sink) | Strong structural bias; task-specific |
| Linear attention / SSMs (Mamba, RWKV) | Recurrent state with linear scaling | State transitions are diagonal/approximate; weaker state interaction |
| MoBA (Mixture of Block Attention) | MoE principles applied to attention; model decides where to attend | "Less structure" principle: no predefined bias |

MoBA (Moonshot AI, NeurIPS 2026) is notable because it applies Mixture-of-Experts to the attention mechanism itself: the model autonomously determines which blocks to attend to rather than following a fixed pattern. It can transition between full and sparse attention, and it is already deployed in production.

Motif-Mamba (CAS, NeurIPS 2026) addresses Mamba's structural gap: state transitions are diagonal, so different state dimensions lack "direct, sufficient recurrent interaction." The fix adds a low-rank recurrent coupling path that compresses high-dimensional hidden states into a latent space for interaction, then feeds back, plus network motif priors (three-node connection patterns) as learnable structural constraints. Across 130M–1.4B parameter scales, Motif-Mamba improves average accuracy over Mamba by 0.4–1.1 percentage points on LAMBADA, HellaSwag, PIQA, ARC, and WinoGrande.

Kimi K3 (2.8T parameters, 104B activated) is the current extreme of the hybrid approach: Kimi Delta Attention (KDA), Attention Residuals (AttnRes), and Stable LatentMoE, claiming a ~2.5× improvement in scaling efficiency over its predecessor. It has a one-million-token context window and native multimodal vision.

K2-Horizon (2026) introduces Mixture-of-Value Attention (MoVA), applying MoE to attention value projections, plus softplus attention gating. Its 36B-A4B model nearly matches a 32B dense model trained on the same data with one-seventh the active parameters.

### 2.3 The open-weight ecosystem: China leads

The open-weight landscape has shifted decisively. Chinese labs now release models that serve as benchmarks for Western labs.

**The evidence:**

- Chinese open-source AI models have surpassed 10 billion cumulative downloads globally.
- Kimi K3.1 Pro released full model weights, described as the "world's largest parameter-scale open-source model."
- DeepSeek's MoE innovations "became a direction the global AI field collectively explored."
- Kimi K3 proposed its own "hybrid linear attention mechanism" for "more economical ultra-long text computation, more stable ultra-large model training."
- Meituan trained a trillion-parameter model entirely on domestic Chinese compute (June 2026), then released LongCat-2.5 (November 2026).

**The architectural implication:** Chinese labs are systematically more aggressive on hybrid attention (linear + full), sparse MoE, and domestic compute adaptation. The Kimi K3 review notes that the model claims "sovereign open-weight deployment" as a strategic goal.

### 2.4 The benchmark reality: what models actually score

The China Academy of Information and Communications Technology (CAICT) "FactTesting" benchmark (December 2026) evaluated 30+ models across 132 systematic assessments.

**The top of the leaderboard:**

- Anthropic Claude Fable 5.2 (capability #1)
- OpenAI GPT-6.2 Astra (#2)
- MiniMax M4 (#10, the only Chinese model in the top 10)

**The reasoning stratification (representative scores):**

| Reasoning level | Representative score | Interpretation |
|---|---|---|
| Basic (school/university) | 98.2% | Saturated |
| Advanced (Olympiad/PhD-level) | 89.5% | Strong |
| Research-grade (complex proofs, theory) | 54.8% | Moderate |
| Frontier (Riemann hypothesis, original theory) | 3% | Weak |

**The code capability picture:**

- Strong: local code completion, independent function generation, small-project cross-language conversion.
- Moderate: incremental development, cross-system bug fixing, unit test generation.
- Weak: multi-constraint feature implementation, large codebase migration, legacy refactoring.

**The agent capability picture:**

- Memory and tool calling are "generally available."
- Single-capability high scores no longer equal overall advantage on complex tasks.
- In industry scenarios, task completion rates remain "relatively low."

**Critical finding:** the same model paired with different frameworks produces score differences of up to 14.5 points (five frameworks averaged 70.2, 68.7, 64.2, 63.1, 55.7).

**What this means:** the model is no longer the only variable. The harness or framework around the model is a first-order determinant of performance, which is the "context engineering" shift applied to agentic systems.

## Part 3: How the Architectures Differ

| Dimension | Pure Transformer | Hybrid (Kimi K3, K2-Horizon) | SSM/Mamba-based | TRM (Recursive) |
|---|---|---|---|---|
| Core mechanism | Self-attention (quadratic) | Attention + linear/sparse hybrid | Recurrent state (linear) | Iterative self-correction loop |
| Context scaling | Quadratic cost | Sub-quadratic via hybrid | Linear | Not context-bound |
| Parameter efficiency | Baseline | MoE sparse activation | Dense or sparse | Extreme (7M params) |
| Strength | General purpose, proven | Long context, agentic | Long sequences, efficiency | Complex reasoning, energy |
| Weakness | Cost at scale | Complexity, tuning | Weaker state interaction | Narrow domain, not general |
| Representative | GPT-4, Claude | Kimi K3, K2-Horizon | Mamba, RWKV | TRM |

The key architectural insight of 2026: the field is moving from "one architecture to rule them all" to a portfolio approach. Different architectures excel on different axes (context length, parameter efficiency, reasoning depth, energy), and the winning systems will route between them or hybridize them.

## Part 4: The Novel Innovations

### 4.1 Mixture-of-Block Attention (MoBA)

**The problem:** long-context attention is quadratic. Existing fixes impose strong structural biases (window attention, sink attention) that are task-specific, or replace attention with linear approximations whose reasoning performance is "inadequately explored."

**The innovation:** apply MoE principles to attention itself. The model learns where to attend rather than following a predefined pattern, and it can transition between full and sparse attention. Deployed in production.

**Why it matters:** it preserves the "less structure" principle (no imposed bias) while achieving efficiency, a more principled approach than hand-designed sparsity patterns.

### 4.2 Mixture-of-Value Attention (MoVA)

**The innovation:** apply MoE not to the attention weights (which tokens to attend to) but to the attention value projections (what information to extract from attended tokens), plus softplus attention gating, a more flexible, theoretically motivated gate.

**The result:** a 36B-A4B model (4B active parameters) nearly matches a 32B dense model trained on the same data. One-seventh the active parameters for comparable performance.

### 4.3 Tiny Recursive Models (TRMs)

**The innovation:** instead of scaling width (parameters) or depth (layers), scale iterative reasoning steps. A single network loops, using its own output as input, refining its solution through self-correction.

**The result:** 7M parameters outperform GPT-4-class models on ARC-AGI-2, Sudoku-Extreme, and Maze-Hard, with ~300× less energy.

**The caveat:** TRMs are specialized for reasoning tasks. They are not general-purpose language models. But they demonstrate that algorithmic depth is a viable scaling axis, one the field had largely ignored.

### 4.4 Motif-Mamba (network motif priors)

**The innovation:** instead of letting a low-rank coupling path learn arbitrary connections, impose network motif structure (three-node connection patterns: convergence, reciprocity, cycles) as a learnable prior. Motif statistics are extracted from the coupling matrix via differentiable approximation and jointly optimized with the language modeling objective.

**Why it matters:** it answers not just "can state dimensions interact?" but "how should they interact?", a deeper question than pure low-rank parameter additions address.

### 4.5 Lossless Diffusion Adapters (Uno)

**The innovation:** K2-Horizon introduces "Uno," lossless diffusion adapters that speed up decoding by up to 2.2× without a separate draft model.

**Why it matters:** speculative decoding typically requires a separate smaller draft model. Uno achieves the speedup within the same model, reducing memory overhead.

### 4.6 Synthetic data at pre-training scale

**The finding:** K2-Horizon's pipelines produced ~10 trillion synthetic pre-training tokens, showing that synthetic data can be a major pre-training ingredient at scale, not just a fine-tuning tool.

**The implication:** the data wall may be more porous than assumed. If synthetic data can be generated at 10T-token scale and refined effectively, the constraint shifts from "collect more human text" to "generate and filter better synthetic text."

## Part 5: What Has Not Changed

The Royal Society review (2026) identifies four challenges that remain fundamental:

1. **Computational complexity and resource requirements.** Training and deploying large models is "extremely costly and slow," and energy consumption is a concern. TRMs and MoBA/Mamba hybrids attack this, but it is not solved.
2. **Long-sequence understanding and dependencies.** Even with enhancements, models "struggle with very long-range dependencies or context lengths beyond their window." This reflects a "more fundamental absence of continual learning": the model cannot update its weights from experience.
3. **Interpretability and bias.** "It remains difficult to interpret why a model produces a given output," and models "can inadvertently amplify biases present in training data."
4. **Optimization challenges.** Fine-tuning without overfitting or losing generality, and efficient inference for real-time applications.

The honest assessment: the architectural innovations of 2025–2026 address efficiency and context length far more than they address interpretability, continual learning, or bias. Those remain open.

## Part 6: The Trajectory

1. **From "scale" to "depth."** The TRM result (7M parameters beating GPT-4-class models on reasoning) is the most provocative data point of 2026. If algorithmic depth can substitute for parameter count on reasoning tasks, the economics of AI change fundamentally. The "Recursion Renaissance" framing suggests this is not a one-off but a recognized paradigm shift.
2. **From "Transformer" to "hybrid portfolio."** Kimi K3's 2.8T-parameter MoE with linear attention hybrids, K2-Horizon's MoVA, MoBA's MoE-attention, and Motif-Mamba's motif priors are all variations on a theme: the pure Transformer is not optimal for every axis. The future is routing between architectures or hybridizing them within one model.
3. **From "model" to "model + framework."** The CAICT finding that the same model scores 14.5 points differently across frameworks is the clearest evidence that the harness is a first-class determinant of capability. Agentic performance depends on memory, tool calling, planning, and state management, none of which are purely model properties.
4. **From "closed frontier" to "open frontier."** The open-weight ecosystem (Kimi, DeepSeek, Qwen, K2-Horizon) is now competitive with closed models on many axes. The "open frontier intelligence" framing suggests a future where sovereign, inspectable, reproducible models are a viable alternative to API-only access.
5. **From "reasoning" to "research-grade reasoning."** The CAICT stratification is sobering: 98.2% on basic reasoning, 89.5% on advanced, 54.8% on research-grade, and 3% on frontier. The gap between "PhD-level problem solving" and "original theory construction" is enormous. The next capability frontier is not better chat; it is genuine scientific reasoning.

## The One-Paragraph Summary

Language models evolved from statistical n-grams (1990s) to neural LMs (2000s) to pre-trained Transformers (2017) to LLMs (2020–present), with the Transformer's parallel self-attention as the pivotal break that enabled scale. The current state (late 2026) is defined by three simultaneous shifts: the scaling hypothesis is being challenged by Tiny Recursive Models (7M parameters beating GPT-4-class models on reasoning with ~300× less energy); architecture is diversifying into hybrids (Kimi K3's 2.8T MoE with linear attention, K2-Horizon's MoVA, MoBA's MoE-attention, Motif-Mamba's structural priors); and open-weight Chinese models (Kimi, DeepSeek, Qwen) are setting the pace, with 10B+ cumulative downloads. The CAICT benchmark shows Claude Fable 5.2 and GPT-6.2 Astra leading, with reasoning stratified from 98.2% (basic) to 3% (frontier). The persistent challenges (computational cost, long-range dependencies, interpretability, continual learning) remain unsolved. The trajectory runs from "scale" to "depth," from "Transformer" to "hybrid portfolio," from "model" to "model + framework," and from "reasoning" to "research-grade reasoning."
