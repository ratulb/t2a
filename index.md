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

Think of it as a stack:

**Tokenization → Sequence models → Attention / Transformers → Agents → Ops**

Diffusion sits beside the stack as a different generative paradigm.

Every layer is a response to a limitation in the one before it. Keep asking *why this step happened*.

### At a glance

| Layer | Picture it as | Core point |
|---|---|---|
| Sequences (RNN / LSTM) | Unrolled chain: x1 → h1 → x2 → h2 ... | Sequential means slow, and long context is forgotten |
| Tokenization | `unbelievable` → `["un", "believ", "able"]` → IDs | The model sees IDs, not text. Subwords balance vocabulary size and unseen words |
| Transformer | Multi-Head Attention → Add & Norm → Feed Forward | Attention replaced recurrence, unlocking parallelism and scale |
| Diffusion | Noisy image → neural net → clean image | Predicts the noise to remove, not the next token |
| The agentic shift | Goal → LLM (reason) → tool call → observation → ... → answer | From describing the world to acting on it |
| Agent architecture | Three pillars: Planning, Memory, Tools | An agent is only as good as its tools and memory |
| Operational stack | Staircase: DevOps → MLOps → LLMOps → AgentOps | Each layer contains more uncertainty than the last |
| Where it is heading | Stack diagram | More autonomy, less manual prompting. Longer context supports memory, better reasoning supports planning |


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

