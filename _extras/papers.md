---
layout: extra
title: "Seminal Papers That Built Modern AI: A Chronological Primer"
order: 17
description: "The chronological shortlist of papers that built modern AI."
---

# Seminal Papers That Built Modern AI: A Chronological Primer

## The Short Answer

Modern AI rests on a small set of architectural and methodological breakthroughs between 2012 and 2022. AlexNet (2012) proved deep learning works at scale. GANs (2014) introduced adversarial generation. ResNet (2015) made very deep networks trainable. The Transformer (2017) replaced recurrence with parallel attention. BERT (2018) established bidirectional pre-training. GPT-3 (2020) revealed few-shot learning as an emergent capability. DDPM (2020) opened a parallel generative track with diffusion. InstructGPT (2022) aligned models to human intent via RLHF. Everything today, from frontier LLMs to agents and multimodal systems, is an extension or combination of these foundations.

## Part 1: The Chronological Lineage

### 1. AlexNet (2012): deep learning's proof of concept

**Paper:** *ImageNet Classification with Deep Convolutional Neural Networks* (Krizhevsky, Sutskever, Hinton).

**The contribution:** a 60-million-parameter convolutional neural network trained on 1.2 million ImageNet images, achieving 15.3% top-5 error versus 26.2% for the second-best entry. The 15.3% came from averaging several CNNs; a single model reached 18.2% on validation, still far ahead of the hand-engineered-feature entries. It used ReLU activations, dropout for regularization, and a GPU implementation of convolution across two GTX 580 cards, all now standard.

**Why it mattered:** it settled the debate. Hand-engineered features were dead; deep learning with enough data and compute was the path forward. The GPU training paradigm it demonstrated became the default.

### 2. GANs (2014): adversarial generation

**Paper:** *Generative Adversarial Nets* (Goodfellow et al.).

**The contribution:** a minimax game between a generator (producing fake samples) and a discriminator (distinguishing real from fake):

$$
\min_G \max_D \;
\mathbb{E}_{x \sim p_{\text{data}}}\left[\log D(x)\right]
+ \mathbb{E}_{z \sim p_z}\left[\log\left(1 - D(G(z))\right)\right]
$$

The generator learns to fool the discriminator; the discriminator learns to catch fakes. At equilibrium, the generator produces samples indistinguishable from real data.

**Why it mattered:** it introduced adversarial training as a generative paradigm. GANs dominated image generation for years (StyleGAN, etc.) before diffusion models overtook them. Training instability and mode collapse were persistent problems. The adversarial principle also influenced later work on robustness and alignment.

### 3. ResNet (2015): making depth trainable

**Paper:** *Deep Residual Learning for Image Recognition* (He, Zhang, Ren, Sun).

**The contribution:** residual connections, reformulating layers to learn $$F(x) = H(x) - x$$ instead of $$H(x)$$ directly, with shortcut connections that add the input back:

$$
y = F(x) + x
$$

This solved the "degradation problem": deeper plain networks had higher training error than shallower ones, not because of overfitting but because optimization failed. The identity shortcut gives the optimizer an easy default: if a deeper layer is unnecessary, it can drive $$F$$ toward zero.

**The result:** 152-layer networks trained successfully, achieving 3.57% error on ImageNet (an ensemble; a single 152-layer model reached 4.49% top-5) and winning ILSVRC 2015.

**Why it mattered:** residual connections are now universal in deep learning. Every Transformer block, every modern LLM, uses them. Deep Transformers could not be trained without them.

### 4. The Transformer (2017): the architectural pivot

**Paper:** *Attention Is All You Need* (Vaswani et al.).

**The contribution:** replaced recurrence entirely with self-attention:

$$
\text{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right) V
$$

Every token attends to every other token in parallel, computing Query-Key-Value weighted sums. Multi-head attention runs several attention mechanisms in parallel to capture different relationship types. Positional encodings inject sequence order without recurrence.

**Why it mattered:** RNNs processed sequentially, which meant slow training, vanishing gradients, and limited parallelization. The Transformer made sequence processing embarrassingly parallel, unlocking GPU-scale training and enabling the pre-training paradigm. Every modern LLM is a Transformer: GPT, BERT, Claude, Gemini, Llama all descend from this paper.

### 5. BERT (2018): bidirectional pre-training

**Paper:** *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* (Devlin et al.).

**The contribution:** masked language modeling, randomly masking tokens (about 15%) and predicting them from both left and right context. This enabled deep bidirectionality, which prior models (GPT-1, ELMo) could not achieve. It also introduced next-sentence prediction for sentence-level relationships.

**The result:** state of the art on 11 NLP tasks, including GLUE (80.5%), SQuAD v1.1 (93.2 F1), and MultiNLI (86.7%).

**Why it mattered:** it established the pre-train → fine-tune paradigm for NLP. BERT proved that a single pre-trained model could be adapted to diverse tasks with minimal architecture changes. It is the encoder-only branch of the Transformer family.

### 6. GPT-3 (2020): few-shot learning as emergence

**Paper:** *Language Models are Few-Shot Learners* (Brown et al.).

**The contribution:** a 175B-parameter autoregressive Transformer trained on 300B tokens. The key finding: few-shot learning emerges from scale. Without any gradient updates, GPT-3 could perform tasks from a prompt or a few examples. The paper formalized the zero-shot, one-shot, and few-shot settings as increasingly informative prompts.

**Why it mattered:** it shifted the paradigm from fine-tuning (BERT-style) to in-context learning (prompting). One model, many tasks, no task-specific weights. This is the conceptual foundation of the API economy: one model, many applications. It also demonstrated the scaling hypothesis: capability improves predictably with parameters and data.

### 7. DDPM (2020): diffusion models

**Paper:** *Denoising Diffusion Probabilistic Models* (Ho, Jain, Abbeel).

**The contribution:** a generative model that learns to reverse a noise process. The forward process gradually adds Gaussian noise:

$$
q(x_t \mid x_{t-1}) = \mathcal{N}\left(\sqrt{1-\beta_t}\, x_{t-1},\; \beta_t I\right)
$$

The reverse process trains a network to predict and remove noise step by step. The training objective reduces to a simple denoising regression:

$$
L_{\text{simple}} = \mathbb{E}_{t,\, x_0,\, \epsilon}
\left[\left\| \epsilon - \epsilon_\theta(x_t, t) \right\|^2\right]
$$

which is a weighted variational bound connected to denoising score matching.

**Why it mattered:** diffusion models overtook GANs for image generation (Stable Diffusion, DALL-E 2/3, Midjourney). They offer more stable training, better mode coverage, and higher sample quality. The diffusion paradigm is now expanding to video, audio, and 3D.

### 8. InstructGPT (2022): alignment via human feedback

**Paper:** *Training Language Models to Follow Instructions with Human Feedback* (Ouyang et al.).

**The contribution:** the RLHF pipeline: supervised fine-tuning on demonstrations → reward modeling from human rankings → RL (PPO) against the reward model. The data: about 13k SFT prompts, 33k comparison prompts for the reward model, and 31k prompts for PPO. The result: InstructGPT-1.3B was preferred to GPT-3-175B despite 100× fewer parameters.

**Why it mattered:** it proved that alignment is a separate capability from raw scale. A smaller aligned model beats a larger unaligned one. This is the foundation of ChatGPT and every instruction-following model since, and it established the three-stage post-training pipeline (SFT → RM → RL) that remains standard. The paper also named and addressed the "alignment tax": regressions on public NLP benchmarks were mitigated by mixing pretraining gradients into the PPO updates (PPO-ptx).

## Part 2: Where Things Stand Today (Late 2026)

### The architectural landscape

The Transformer remains dominant, but hybridization is the frontier:

| Architecture family | Status | Representative |
|---|---|---|
| Dense Transformer | Still standard for many models | GPT-6, Claude |
| Mixture-of-Experts | Default for frontier scale | DeepSeek-V3 (671B/37B), Qwen3 (128 experts) |
| State Space Models | Complementary, not replacement | Mamba-2, Jamba (7:1 hybrid) |
| Sparse Attention | Emerging, contested | SubQ (SSA) |

The pure Transformer is no longer the only answer. MoE decouples capacity from compute. SSMs offer linear scaling for long sequences. Hybrids (Jamba) combine both. The field has moved from "one architecture" to a portfolio approach.

### The scaling hypothesis under pressure

The 2020–2024 consensus, "more parameters + more data = more capability," is being questioned:

- Tiny Recursive Models (TRMs) with 7M parameters outperform GPT-4-class models on reasoning benchmarks with ~300× less energy.
- Algorithmic depth (iterative reasoning steps) is emerging as an alternative scaling axis to architectural width (parameters).
- The "Recursion Renaissance" framing suggests this is a recognized paradigm shift, not a one-off.

### Post-training has become the capability frontier

The InstructGPT pipeline (SFT → RM → RL) has evolved:

- GRPO (DeepSeek) replaced PPO's critic with a group-mean baseline, which is cheaper and enabled reasoning RL at scale.
- RLVR (verifiable rewards) for math and code: rule-based rewards scale cheaply.
- DPO (Direct Preference Optimization): a simpler alternative to RLHF, conditionally equivalent.
- RL-first post-training: RL as the primary capability-shaping mechanism, SFT as warm-start.

The frontier is agentic RL: long-horizon planning, tool use, self-correction.

### The open-weight ecosystem

Chinese labs now set the pace:

- Kimi K3 (2.8T total, 104B active) with hybrid linear attention.
- DeepSeek-V3/R1, the canonical fine-grained MoE.
- Qwen3, with 128 experts and 8 active.
- 10B+ cumulative downloads globally.

The open-weight frontier is competitive with closed models on many axes.

### The persistent challenges

The Royal Society review identifies four unsolved problems:

- **Computational cost:** training and deploying frontier models remains extremely expensive.
- **Long-range dependencies:** models still struggle beyond their context window, with no continual learning.
- **Interpretability:** why a model produces a given output remains opaque.
- **Bias:** models amplify training data biases.

The CAICT benchmark (December 2026) stratifies reasoning capability: 98.2% on basic tasks, 89.5% on advanced, 54.8% on research-grade, 3% on frontier. The gap between "PhD-level problem solving" and "original theory construction" is enormous.

## The One-Paragraph Summary

Modern AI rests on a handful of foundational papers. AlexNet (2012) proved deep learning works at scale with GPU training and ReLU/dropout; GANs (2014) introduced adversarial generation; ResNet (2015) made 152-layer networks trainable via residual connections, now universal; the Transformer (2017) replaced recurrence with parallel self-attention, enabling every modern LLM; BERT (2018) established bidirectional pre-training and the pre-train → fine-tune paradigm; GPT-3 (2020) revealed few-shot learning as an emergent capability of scale, shifting from fine-tuning to prompting; DDPM (2020) opened diffusion as a parallel generative track that overtook GANs for images; InstructGPT (2022) proved alignment via RLHF is a separate capability from raw scale, since a 1.3B aligned model beats a 175B unaligned one. Today, the Transformer remains dominant but is being hybridized: MoE (DeepSeek-V3, Qwen3) decouples capacity from compute; SSMs (Mamba-2, Jamba) offer linear scaling; sparse attention (SubQ) is contested. The scaling hypothesis is under pressure from algorithmic depth (TRMs: 7M params beating GPT-4-class models on reasoning). Post-training has become the capability frontier: GRPO, RLVR, DPO, and agentic RL are the current methods. The persistent challenges (computational cost, long-range dependencies, interpretability, bias) remain unsolved.
