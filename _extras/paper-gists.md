---
layout: extra
title: "Paper Gists"
order: 26
description: "One short gist per paper linked in the book: the problem, the idea, and the one thing to remember."
---

# Paper Gists

One section per paper linked from the chapters, in the order they first appear. Each gist is the abstract-level story - what problem, what idea, what changed - enough to hold a conversation about the paper without having read all of it. The chapter links point at the originals.

## Efficient Estimation of Word Representations in Vector Space (Mikolov et al., 2013) {#mikolov2013a}

*arXiv:1301.3781 - the word2vec paper.*

**Gist.** Dense word vectors can be learned cheaply from very large unlabeled corpora. The paper proposes two architectures - **CBOW** (predict the center word from its context) and **skip-gram** (predict the context from the center word) - and shows they beat earlier neural language models on word-similarity tasks at a fraction of the compute: high-quality vectors from 1.6 billion words in under a day.

* Two shallow architectures over the same idea: a word's meaning is what predicts its neighbors.
* Vectors are 50-300 dimensions in the experiments; the hidden-layer weights *are* the embeddings.
* Cost per token depends on the context size, not the vocabulary size - which is what makes huge vocabularies practical.
* Evaluated on syntactic and semantic word similarity.

**Worth remembering.** 1.6 billion words, trained in under a day - the efficiency claim, not the architecture, is the headline.

## Distributed Representations of Words and Phrases and their Compositionality (Mikolov et al., 2013) {#mikolov2013b}

*arXiv:1310.4546 - the skip-gram follow-up (NeurIPS 2013).*

**Gist.** Extensions that make skip-gram better and faster: **negative sampling** replaces the expensive softmax, **subsampling** of frequent words speeds training and yields more regular vectors, and a simple **phrase-detection** step learns vectors for multi-word units.

* Negative sampling trains the true pair against a few random pairs instead of all vocabulary alternatives: raise the true pair's score, lower the noise pairs'.
* Subsampling discards very frequent words ("the") with a probability that grows with frequency.
* Phrases are found by co-occurrence counting, then treated as single tokens - "Air Canada" is not "Air" + "Canada".
* Learns vectors for millions of phrases.

**Worth remembering.** Negative sampling is the trick that made word2vec fast - and it is still the standard way to train embedding tables.

## Neural Machine Translation by Jointly Learning to Align and Translate (Bahdanau, Cho and Bengio, 2014) {#bahdanau2014}

*arXiv:1409.0473 - ICLR 2015, the first attention mechanism in NMT.*

**Gist.** The encoder-decoder translator squeezed the whole source sentence into one fixed vector - a bottleneck. This paper lets the decoder *soft-search* the source sentence at every step: score each encoder state against the decoder state, softmax the scores into weights, and take their weighted average. Alignment is learned jointly, without any hard segmentation.

* A different context vector for every decoder step, instead of one for the sentence.
* The model learns *where to look* from the translation objective alone.
* Matches a state-of-the-art phrase-based system on English-to-French.
* The learned soft alignments agree with human intuition.

**Worth remembering.** Attention began as a fix for a one-vector bottleneck in RNN translation - not as part of the Transformer.

## Attention Is All You Need (Vaswani et al., 2017) {#vaswani2017}

*arXiv:1706.03762 - the Transformer.*

**Gist.** Sequence transduction using attention alone - no recurrence, no convolutions. Because every position attends in parallel, training is far more parallelizable: 28.4 BLEU on WMT English-to-German (2+ over the best ensembles) and 41.8 on English-to-French, trained in 3.5 days on eight GPUs.

* **Scaled dot-product attention:** `softmax(Q·Kᵀ/√d_k)·V`. Multi-head splits the width into parallel subspaces.
* Positional encodings inject order, since attention itself is order-blind.
* Residual connections and layer normalization around every sublayer; a per-token feed-forward network.
* Encoder-decoder structure, with a causal mask in the decoder.

**Worth remembering.** The block introduced here is the ancestor of every decoder-only LLM.

## Denoising Diffusion Probabilistic Models (Ho, Jain and Abbeel, 2020) {#ho2020}

*arXiv:2006.11239 - DDPM.*

**Gist.** High-quality image synthesis with diffusion: a fixed forward process adds Gaussian noise over 1,000 steps, and a network learns to reverse it. Training is a weighted variational bound, and the paper shows that bound is a form of denoising score matching. On CIFAR-10 it reached an FID of 3.17 (state of the art at the time) and an Inception score of 9.46; on 256×256 LSUN, sample quality close to ProgressiveGAN.

* Closed-form forward jump: `x_t = √ᾱ_t·x_0 + √(1−ᾱ_t)·ε` - train on any step in one operation.
* Training loss is simple noise-prediction MSE - no adversarial game, no unstable dynamics.
* Sampling is iterative reverse denoising - a progressive lossy decompression.
* A U-Net backbone.

**Worth remembering.** The objective is only "predict the noise"; the theory is why that optimizes a likelihood bound.

## High-Resolution Image Synthesis with Latent Diffusion Models (Rombach et al., 2021) {#rombach2021}

*arXiv:2112.10752 - latent diffusion, CVPR 2022.*

**Gist.** Run diffusion in the latent space of a pretrained autoencoder rather than in pixels: compress the image, denoise the latent, decode at the end. That makes high-resolution training and sampling affordable, and cross-attention layers turn the denoiser into a flexible text/box-conditioned generator.

* Two stages: an autoencoder for perceptual compression, then diffusion in the smaller space.
* Cross-attention for general conditioning inputs.
* State of the art for inpainting, competitive for unconditional generation and super-resolution.
* The model family behind Stable Diffusion.

**Worth remembering.** In the book's worked example, 786,432 pixel values become 16,384 latent values - 48× fewer numbers per pass.

## Scalable Diffusion Models with Transformers (Peebles and Xie, 2022) {#peebles2022}

*arXiv:2212.09748 - DiT.*

**Gist.** Replace the U-Net in latent diffusion with a Transformer over latent patches. Scalability is studied through Gflops: more depth, width or tokens consistently lowers FID. DiT-XL/2 reached state-of-the-art FID 2.27 on class-conditional ImageNet 256×256.

* Latents are patchified into tokens, like a ViT, then run through standard Transformer blocks.
* Conditioning (timestep, class) enters through adaptive layer normalization.
* Gflops predicts quality - the scaling-law evidence for diffusion models.

**Worth remembering.** FID 2.27 on ImageNet 256 - and the paper that made attention the default backbone in image generation too.

## Flow Matching for Generative Modeling (Lipman et al., 2022) {#lipman2022}

*arXiv:2210.02747.*

**Gist.** Train continuous normalizing flows without simulating the ODE: regress the vector field of a fixed conditional probability path instead. The framework covers a family of Gaussian paths that includes diffusion as a special case, and optimal-transport paths are straighter - faster training, faster sampling, and better generalization.

* Simulation-free training objective with a simple closed-form target for the conditional case.
* Diffusion paths are an instance; other paths are allowed.
* Optimal-transport displacement interpolation gives the most efficient paths.

**Worth remembering.** Predict the *velocity* of a path, not just noise - the bridge to the flow-matching models used today.

## Classifier-Free Diffusion Guidance (Ho and Salimans, 2022) {#ho2022cfg}

*arXiv:2207.12598.*

**Gist.** Guidance without a classifier: train one model both conditionally and unconditionally (randomly dropping the condition), then combine the two estimates at sampling time. The combination trades sample diversity for fidelity - the same knob as temperature or truncation, but learned.

* One network, two modes - no separate classifier is needed.
* The common form is `ε̃ = ε_uncond + s·(ε_cond − ε_uncond)`, with `s > 1`: push further in the direction the prompt points.
* Costs an extra forward pass per step (or a batched trick).

**Worth remembering.** The guidance scale is the dial behind "more prompt adherence, less variety" - and it doubles the cost of a sampling step.

## Large Language Diffusion Models (Nie et al., 2025) {#nie2025}

*arXiv:2502.09992 - LLaDA.*

**Gist.** A diffusion language model trained from scratch at scale: the forward process randomly masks tokens, a Transformer learns to predict the masked ones, and training optimizes a likelihood lower bound - following the standard pretraining + SFT recipe. The 8B model is competitive with LLaMA3 8B on in-context learning and, after SFT, on instruction following. It also sidesteps the reversal curse, beating GPT-4o on a reversal-poem completion task.

* Masking instead of Gaussian noise - the right corruption for discrete text.
* Bidirectional attention over the whole sequence; any order of filling in.
* Challenges the assumption that LLM capabilities require autoregression.

**Worth remembering.** LLaDA 8B ≈ LLaMA3 8B - the strongest open evidence that text diffusion can compete.

## Mercury: Ultra-Fast Language Models Based on Diffusion (Inception Labs, 2025) {#mercury2025}

*arXiv:2506.17298.*

**Gist.** Commercial-scale diffusion LLMs: Transformer-based models trained to predict multiple tokens in parallel. Mercury Coder Mini and Small hit 1,109 and 737 tokens/second on H100 GPUs (independent evaluation), up to 10× faster on average than speed-optimized frontier models at comparable quality.

* Parallel token prediction instead of one-at-a-time generation.
* The selling point is the speed-quality frontier, not a new architecture.
* Ranked second on quality and first on speed in Copilot Arena at publication.

**Worth remembering.** Over 1,000 tokens per second on an H100 - the number the book quotes.

## ReAct: Synergizing Reasoning and Acting in Language Models (Yao et al., 2022) {#yao2022}

*arXiv:2210.03629 - ICLR 2023.*

**Gist.** Interleave reasoning traces and actions in the model's output: think, act, observe, think again. Reasoning helps plan, track and recover from errors; actions bring in outside information. It beats baselines on question answering (HotpotQA) and fact verification (Fever), and on interactive benchmarks it beats imitation and RL methods by 34% absolute on ALFWorld and 10% on WebShop - with only one or two in-context examples.

* One loop: thought → action → observation, repeated.
* Grounding in a Wikipedia API cuts the hallucination and error propagation that chain-of-thought alone suffers.
* Prompting only - no training.

**Worth remembering.** The pattern behind every modern agent loop, including §8's.

## AgentOps: Enabling Observability of LLM Agents (Dong, Lu and Zhu, 2024) {#dong2024}

*arXiv:2411.05285.*

**Gist.** Agents are autonomous, non-deterministic and evolving - so they need observability the way production software does, only more so. Based on a systematic mapping of existing AgentOps tools, the paper gives a taxonomy of the artifacts and data that should be traced across an agent's whole lifecycle: enough to monitor, log and analyze, and thereby detect anomalies and prevent failures before users see them.

* Observability as the safety mechanism for agents.
* A reference template for AgentOps infrastructure design.
* Grounded in the actual tool landscape, not invented from scratch.

**Worth remembering.** Agents need ops with *more* uncertainty than ordinary software - the framing of §9.
