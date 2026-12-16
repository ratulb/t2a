---
layout: default
title: From Tokens to Agents
---


An evolving guide to modern AI systems: how text becomes tokens, how tokens become Transformers, and how Transformers became agents.

The goal is the narrative that connects the pieces. Each idea exists because the previous one hit a wall.

{% include chapter_list.html %}

{:.cta}
[Start reading → Chapter 2]({{ '/sequence-models/' | relative_url }})

Appendix: [Companion primers]({{ '/appendix/' | relative_url }}) - deeper dives on BERT, MoE, SSMs, training, RLHF and more.

---

## 1. The Big Picture

### The story in one paragraph

Text becomes numbers (§3). Early models read those numbers in order, carrying a running summary (§2). The summary forgot, could not be computed in parallel, and squeezed whole sentences through one vector. **Attention** fixed that: every token looks at every other token directly (§5). Stacked into a repeatable block with positions, several heads, feed-forward layers and residual connections, it became the **Transformer** (§6), a recipe that scales. Images and audio have no natural "next token", so a sibling recipe, **diffusion**, refines them out of noise (§7). Wrap a Transformer in a loop with tools and memory and it can act: an **agent** (§8). Once something acts, you must watch it, bound it and pay for it. That is **Ops** (§9).

Every step is a response to the wall the previous step hit. If you can name the wall, you can reconstruct the design.

**Three questions to ask of any idea in this guide:**

1. What wall did the previous idea hit?
2. What did this one change?
3. What did it cost?

### The map

<div class="fig"><svg viewBox="0 0 880 350" role="img" aria-label="Map of the guide: each idea answers the wall that the previous one hit"><defs><marker id="f11a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker><marker id="f11d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker></defs><rect x="10" y="70" width="150" height="56" rx="8" class="d-box"/><text x="85.0" y="95.0" text-anchor="middle" class="d-t">RNN / LSTM</text><text x="85.0" y="112.0" text-anchor="middle" class="d-ts">§2 · read in order</text><line x1="162" y1="98" x2="197" y2="98" class="d-line" marker-end="url(#f11a)"/><rect x="200" y="70" width="150" height="56" rx="8" class="d-box"/><text x="275.0" y="95.0" text-anchor="middle" class="d-t">Attention</text><text x="275.0" y="112.0" text-anchor="middle" class="d-ts">§5 · look at everything</text><line x1="352" y1="98" x2="387" y2="98" class="d-line" marker-end="url(#f11a)"/><rect x="390" y="70" width="150" height="56" rx="8" class="d-hi"/><text x="465.0" y="95.0" text-anchor="middle" class="d-t">Transformer</text><text x="465.0" y="112.0" text-anchor="middle" class="d-ts">§6 · a stackable block</text><line x1="542" y1="98" x2="577" y2="98" class="d-line" marker-end="url(#f11a)"/><rect x="580" y="70" width="130" height="56" rx="8" class="d-box"/><text x="645.0" y="95.0" text-anchor="middle" class="d-t">Agents</text><text x="645.0" y="112.0" text-anchor="middle" class="d-ts">§8 · act with tools</text><line x1="712" y1="98" x2="747" y2="98" class="d-line" marker-end="url(#f11a)"/><rect x="750" y="70" width="120" height="56" rx="8" class="d-box"/><text x="810.0" y="95.0" text-anchor="middle" class="d-t">Ops</text><text x="810.0" y="112.0" text-anchor="middle" class="d-ts">§9 · keep it alive</text><text x="180" y="36" text-anchor="middle" class="d-wall">wall: sequential, forgets,</text><text x="180" y="51" text-anchor="middle" class="d-wall">one-vector bottleneck</text><text x="370" y="36" text-anchor="middle" class="d-wall">wall: order-blind, one view,</text><text x="370" y="51" text-anchor="middle" class="d-wall">no per-token compute</text><text x="560" y="36" text-anchor="middle" class="d-wall">wall: it only talks,</text><text x="560" y="51" text-anchor="middle" class="d-wall">it never acts</text><text x="730" y="36" text-anchor="middle" class="d-wall">wall: cost, drift, runaway</text><text x="730" y="51" text-anchor="middle" class="d-wall">loops, prompt injection</text><rect x="390" y="180" width="150" height="56" rx="8" class="d-box"/><text x="465.0" y="205.0" text-anchor="middle" class="d-t">Diffusion</text><text x="465.0" y="222.0" text-anchor="middle" class="d-ts">§7 · refine from noise</text><line x1="465" y1="128" x2="465" y2="178" class="d-line" marker-end="url(#f11a)"/><text x="477" y="158" text-anchor="start" class="d-ts">same blocks, a different recipe</text><rect x="10" y="292" width="430" height="46" rx="8" class="d-box"/><text x="225.0" y="312.0" text-anchor="middle" class="d-t">Tokenization · §3</text><text x="225.0" y="329.0" text-anchor="middle" class="d-ts">text → token IDs</text><rect x="450" y="292" width="420" height="46" rx="8" class="d-box"/><text x="660.0" y="312.0" text-anchor="middle" class="d-t">Embeddings · §4</text><text x="660.0" y="329.0" text-anchor="middle" class="d-ts">IDs → vectors. Images get patches or latents instead.</text><line x1="85" y1="290" x2="85" y2="128" class="d-dashl" marker-end="url(#f11d)"/><line x1="275" y1="290" x2="275" y2="128" class="d-dashl" marker-end="url(#f11d)"/><line x1="465" y1="290" x2="465" y2="238" class="d-dashl" marker-end="url(#f11d)"/></svg><div class="figcap">Figure 1.1: The guide on one page. Each idea is a response to the wall the previous one hit. Tokenization and embeddings feed all of them.</div></div>

Read the orange text as the problem and the next box as the answer.

The order of sections follows the story, not the pipeline. A request actually flows the other way: tokenizer first, then the model, then the loop around it. §3 sits after §2 because the history makes more sense that way: you see what the sequence models struggled with before you meet the units they struggled over.

### At a glance

| Layer | Section | Picture it as | Core point |
|---|---|---|---|
| **Tokenization** | §3 | `unbelievable` → `un` `believ` `able` → IDs | The model sees IDs, not text. A tokenizer is a frozen statistical summary of its training corpus |
| **Sequences (RNN, LSTM)** | §2 | Chain: x1 → h1 → x2 → h2 ... | One small state carried forward. Slow, forgetful, and a bottleneck. Gates helped, but the loop stayed |
| **Embeddings** | §4 | Token ID → one row of table E → vector | word2vec proved vectors carry meaning. In an LLM the table is learned end to end, not fitted separately |
| **Attention** | §5 | Every token reading every other | Direct paths, computed in parallel, at a cost that grows as *n*² |
| **Transformer** | §6 | Attention → Add & Norm → Feed-forward → Add & Norm, repeated | Communicate, then compute. Training is parallel. Generation is one token at a time |
| **Diffusion** | §7 | Noisy → network → slightly cleaner, repeated | Refine the whole output from noise. Predicts noise or velocity, not the next token |
| **Agents** | §8 | Goal → LLM → tool → observation → LLM ... | The model chooses, the harness acts. Reliability multiplies across steps |
| **Ops** | §9 | Staircase: DevOps → DataOps → MLOps → LLMOps → AgentOps | Each layer contains more uncertainty. Detect it, bound it, recover from it |

### A timeline

<div class="fig"><svg viewBox="0 0 880 205" role="img" aria-label="Timeline of milestones from the LSTM to MCP, equally spaced"><line x1="20" y1="104" x2="860" y2="104" class="d-acc"/><circle cx="80" cy="104" r="5" class="d-dot"/><line x1="80" y1="98" x2="80" y2="66" class="d-axis"/><text x="80" y="58" text-anchor="middle" class="d-h">1997</text><text x="80" y="26" text-anchor="middle" class="d-ts">LSTM: gates and a</text><text x="80" y="40" text-anchor="middle" class="d-ts">protected memory cell</text><circle cx="160" cy="104" r="5" class="d-dot"/><line x1="160" y1="110" x2="160" y2="132" class="d-axis"/><text x="160" y="148" text-anchor="middle" class="d-h">2014</text><text x="160" y="168" text-anchor="middle" class="d-ts">Attention added to</text><text x="160" y="182" text-anchor="middle" class="d-ts">RNN translation</text><circle cx="240" cy="104" r="5" class="d-dot"/><line x1="240" y1="98" x2="240" y2="66" class="d-axis"/><text x="240" y="58" text-anchor="middle" class="d-h">2017</text><text x="240" y="26" text-anchor="middle" class="d-ts">The Transformer</text><text x="240" y="40" text-anchor="middle" class="d-ts">replaces recurrence</text><circle cx="320" cy="104" r="5" class="d-dot"/><line x1="320" y1="110" x2="320" y2="132" class="d-axis"/><text x="320" y="148" text-anchor="middle" class="d-h">2018–19</text><text x="320" y="168" text-anchor="middle" class="d-ts">BERT and GPT-2:</text><text x="320" y="182" text-anchor="middle" class="d-ts">encoder, decoder-only</text><circle cx="400" cy="104" r="5" class="d-dot"/><line x1="400" y1="98" x2="400" y2="66" class="d-axis"/><text x="400" y="58" text-anchor="middle" class="d-h">2020</text><text x="400" y="26" text-anchor="middle" class="d-ts">DDPM: diffusion for</text><text x="400" y="40" text-anchor="middle" class="d-ts">high-quality images</text><circle cx="480" cy="104" r="5" class="d-dot"/><line x1="480" y1="110" x2="480" y2="132" class="d-axis"/><text x="480" y="148" text-anchor="middle" class="d-h">2021</text><text x="480" y="168" text-anchor="middle" class="d-ts">Latent diffusion:</text><text x="480" y="182" text-anchor="middle" class="d-ts">denoise in a latent</text><circle cx="560" cy="104" r="5" class="d-dot"/><line x1="560" y1="98" x2="560" y2="66" class="d-axis"/><text x="560" y="58" text-anchor="middle" class="d-h">2022</text><text x="560" y="26" text-anchor="middle" class="d-ts">ReAct: reasoning</text><text x="560" y="40" text-anchor="middle" class="d-ts">interleaved with acting</text><circle cx="640" cy="104" r="5" class="d-dot"/><line x1="640" y1="110" x2="640" y2="132" class="d-axis"/><text x="640" y="148" text-anchor="middle" class="d-h">2023</text><text x="640" y="168" text-anchor="middle" class="d-ts">Mamba: recurrence</text><text x="640" y="182" text-anchor="middle" class="d-ts">revived for long inputs</text><circle cx="720" cy="104" r="5" class="d-dot"/><line x1="720" y1="98" x2="720" y2="66" class="d-axis"/><text x="720" y="58" text-anchor="middle" class="d-h">2024</text><text x="720" y="26" text-anchor="middle" class="d-ts">MCP: an open tool</text><text x="720" y="40" text-anchor="middle" class="d-ts">protocol for agents</text><circle cx="800" cy="104" r="5" class="d-dot"/><line x1="800" y1="110" x2="800" y2="132" class="d-axis"/><text x="800" y="148" text-anchor="middle" class="d-h">2025</text><text x="800" y="168" text-anchor="middle" class="d-ts">MCP moves to the</text><text x="800" y="182" text-anchor="middle" class="d-ts">Linux Foundation</text></svg><div class="figcap">Figure 1.2: Milestones, in order. Equal spacing, not to scale. The recipes are older than they look, and the tooling is newer.</div></div>

Two things stand out. The core ideas (gates, attention, the Transformer, diffusion) are from 1997 to 2022. The tooling around agents (tool protocols, tracing standards, evaluation practice) is from the last two or three years, and is still moving. When a detail in §8 or §9 looks dated, check the current spec. The *concepts* will hold.

### Eight ideas that recur

The same patterns show up in different costumes. Spotting them is the fastest way to connect the sections.

| Idea | In one line | Where it appears |
|---|---|---|
| **Loops** | Call a network repeatedly. Cost is calls × cost per call | RNN steps (§2), token generation (§6), denoising steps (§7), the agent loop (§8) |
| **Repeated multiplication** | A factor below 1 shrinks to nothing. Above 1 it explodes. Only about 1.0 survives | Gradients through time (§2), agent reliability over many steps (§8) |
| **Additive paths** | Add a correction instead of overwriting | The LSTM cell (§2), residual connections (§6) |
| **The cost of looking at everything** | Comparing all pairs grows as *n*² | The attention grid (§5), context length (§6), image patches (§7), agent histories (§8), the KV cache (§9) |
| **Compress, then work** | Do the heavy work in a smaller space | Tokens and embeddings (§3), VAE latents (§7), context compaction (§8) |
| **Build one part, freeze it, build on top** | A fixed front end, a learned back end | The tokenizer (§3), the VAE (§7), pinned model versions and release bundles (§9) |
| **Three kinds of memory** | A fixed state, a full visible context, or external text | RNN hidden state (§2), attention and the KV cache (§5, §6, §9), agent memory and RAG (§8) |
| **Uncertainty grows up the stack** | From deterministic code to systems that choose their own path | Ops, layer by layer (§9) |

### Numbers worth remembering

Each of these is derived in its section. Together they give a feel for the scale.

| Quantity | Value | Section |
|---|---|---|
| GPT-2 small | width *d* = 768, 12 blocks, vocabulary 50,257, about 124 million parameters | §6 |
| One Transformer block | about 12*d*² parameters | §6 |
| GPT-2's vocabulary | 256 bytes + 50,000 merges + 1 end-of-text token | §3 |
| Attention score grid | 1,000 tokens → 1 million scores. 100,000 tokens → 10 billion | §5 |
| Repeated multiplication | 0.9 per step over 100 steps ≈ 0.00003. 0.99 per step ≈ 0.37 | §2 |
| Latent compression | 786,432 pixel values → 16,384 latent values, 48 times fewer | §7 |
| Diffusion cost | 50 steps with guidance = 100 network passes per image | §7 |
| Agent reliability | 95% per step over 20 steps ≈ 36% | §8 |
| Agent token reads | A 10-step run reads 42,500 tokens to build a 6,500-token context | §8 |
| KV cache, 7B model | about 0.5 MB per token, about 2.1 GB per 4,096-token request, about 30 requests on an 80 GB GPU | §9 |
| Decode speed ceiling | 14 GB of weights at 2 TB/s → about 140 tokens per second per request | §9 |

### Notation used throughout

| Symbol | Meaning | Section |
|---|---|---|
| *n* | Number of tokens in the context | §5 |
| *d* | Width of an embedding or hidden vector | §3, §6 |
| *V* | Vocabulary size | §3, §6 |
| *h*, `d_k` | Number of attention heads, and the width per head (*d / h*) | §6 |
| *N* | Number of stacked blocks | §6 |
| Q, K, V | Queries, keys and values | §5 |
| *x*(t), *h*(t) | Input and hidden state at step *t* of an RNN | §2 |
| *T*, *t*, ᾱ | Diffusion steps, the current step, and the share of signal left | §7 |
| *p* | Per-step reliability of an agent | §8 |

Two clashes to watch. *V* means vocabulary size in §3 and §6, and V means the value matrix in §5. Context makes it clear. And *t* is a position in a sequence in §2, but a noise level in §7.

### How to read this guide

| If you want... | Read |
|---|---|
| The 15-minute tour | §1, then §5, §6, §8 |
| To see why Transformers exist | §2, §5, §6 |
| To see how text enters a model | §3, then §6 |
| To build or run LLM applications | §6, §8, §9 |
| To understand image and video generation | §5 and §6 first, then §7 |

Every section ends the same way: a **Connecting the dots** table that links it to its neighbors, and a **Try it** block with code you can run and questions to answer without looking back.

### Not covered yet

This guide follows the thread from tokens to agents. It leaves out several large topics that a complete picture would include:

* **Pretraining at scale:** data pipelines, scaling laws, and how training is distributed over many GPUs.
* **Post-training:** how a base model becomes an assistant (instruction tuning, reinforcement learning from human feedback and its successors).
* **Efficiency:** mixture-of-experts, quantization, parameter-efficient fine-tuning, speculative decoding.
* **Multimodal language models:** models that read images and audio as well as text.
* **Evaluation in depth:** benchmarks, contamination, and judging model quality.

Each could become a section. They fit between §6 and §8.

### Where to start reading the sources

* Hochreiter and Schmidhuber, *Long Short-Term Memory* (1997)
* Bahdanau, Cho and Bengio, [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) (2014) [Gist →]({{ '/extras/paper-gists/' | relative_url }}#bahdanau2014)
* Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017) [Gist →]({{ '/extras/paper-gists/' | relative_url }}#vaswani2017)
* Ho, Jain and Abbeel, [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) (2020) [Gist →]({{ '/extras/paper-gists/' | relative_url }}#ho2020)
* Yao et al., [ReAct](https://arxiv.org/abs/2210.03629) (2022) [Gist →]({{ '/extras/paper-gists/' | relative_url }}#yao2022)
* Anthropic, [Building effective agents](https://www.anthropic.com/research/building-effective-agents)

Each section lists its own further reading where it has one.

---

---


Sections get deepened one at a time. Add dated notes here.

* 2026-12-14: **§5 Attention** expanded: bridge from §2 and §3, step-by-step mechanism, worked numeric example, self/cross/causal variants, limits, links to later sections, runnable code.
* 2026-12-14: **§6 The Transformer** expanded: limits of bare attention, block and full-model diagram, positional encoding with worked table, multi-head, FFN/residual/layer-norm, encoder/decoder families, training vs generation with KV cache, parameter-count check against GPT-2 small, runnable code.
* 2026-12-14: **§3 Tokenization** expanded: pipeline, choice of unit, how tokenizers are trained (decisions, BPE algorithm with worked example, WordPiece and Unigram), vocabulary-size trade-off, embedding lookup, special tokens, quirks, runnable BPE trainer.
* 2026-12-14: **§2 RNN and LSTM** expanded: recurrence and BPTT, worked forgetting example, vanishing/exploding gradients with chart, sequential and bottleneck limits, LSTM gates with a numeric step, GRU and variants, side-by-side comparison with Transformers, runnable code.
* 2026-12-14: **§8 Agents** expanded: workflow-vs-agent spectrum, the agent loop, tool calling and MCP, cost of the loop, memory and RAG, workflow patterns and multi-agent, compounding failures, prompt injection and the lethal trifecta, evaluation, runnable agent loop.
* 2026-12-14: **§9 The Ops Landscape** expanded: one-problem-per-layer stack with a terminology caution, drift with a worked PSI, serving budget (weights, KV cache, decode speed), agent traces and metrics, cost per success, evaluation and release pipeline, production worked example, runnable code.
* 2026-12-15: **§2 RNN and LSTM** expanded: `tanh` worked in full - formula and equivalent forms, squashing range, derivative `1 - h²`, and the per-step gradient factors in the tiny-RNN example, with every number reproducible by the section's code.
* 2026-12-15: **§2 RNN and LSTM** enriched from Olah and Karpathy: the long-term dependency gap with worked sentences, what trained RNNs learn (balanced quotes, nested brackets, interpretable units), a further-reading list, and CMU Serif as the site's body font.
* 2026-12-15: **Appendix** added: the 24 standalone primers moved into an ordered `extras` collection with its own landing page and prev/next chain, linked from the cover and from the last chapter.
* 2026-12-15: **§4 From word2vec to Contextual Embeddings** added: word2vec's gist and limits, tokenizer vs embedding layer, where the influence lives, how random embedding rows are trained, and why random init works. Later sections renumbered (§5-§10) and every cross-reference updated.
* 2026-12-15: **§5 Attention** expanded: real-code pointers - verbatim chargpt excerpts for the embedding lookup and the multi-head causal forward pass, mapped onto the five steps, plus a link to tenmo's reusable SelfAttention.
* 2026-12-15: **§7 Diffusion Models** replaced with the expanded version from the source notes: forward process and noise schedule, training by noise prediction, sampling, the denoiser, latent diffusion, classifier-free guidance, flow matching, cost counting, comparison with autoregressive models, limits, worked examples, further reading. Cross-references shifted to the new numbering.
* 2026-12-15: **§7 Diffusion Models** expanded: a section on cutting the quadratic attention cost - training-free sparse attention (Sparse VideoGen), trainable sparsity (VSA), sparse-linear mixtures (SLA), hierarchical selection (LLSA), and KV caching plus parallel decoding for diffusion language models.
* 2026-12-15: **§1 The Big Picture** rewritten from the source notes: story in one paragraph, the map figure, timeline, eight recurring ideas, numbers worth remembering, notation, how to read the guide, and not-covered-yet. Section references remapped to the current chapter order, with an Embeddings row added for §4.
* 2026-12-15: **Paper Gists** added: one short gist per linked paper, with anchored sections; every chapter citation now links to its gist. Also fixed the word2vec further-reading citation: arXiv 1310.4546 is *Distributed Representations of Words and Phrases*, not *Linguistic Regularities*.
* 2026-12-15: **Agents guide** added: the interview study notes rewritten as a neutral comprehensive guide (Parts 1-14: concepts, evolution, patterns, tools, protocols, RAG, memory, planning, frameworks, landscape, evaluation, production, Q&A, quick reference), with every first/second-person and interview reference removed. Linked from Chapter 8's title as "Go deeper".
* 2026-12-15: **Agents guide** expanded: a plain-English note under Part 9 on what DSPy optimisers tune - demonstrations, instructions and weights - including the BootstrapFinetune loop, GRPO, BetterTogether and when weight tuning is worth it.
* 2026-12-15: **Ops guide** added: the Ops Universe study notes rewritten as a neutral guide (Parts 1-11: the Ops family tree, DevOps, DevSecOps/GitOps/SRE/Platform/FinOps, DataOps/MLOps, LLMOps, AgentOps, AIOps, a whole-system story, comparison tables, Q&A and quick reference), with all first/second person and interview references removed. Linked from Chapter 9's title as "Go deeper".

