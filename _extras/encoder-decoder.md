---
layout: extra
title: "Encoders and Decoders: The Evolution"
order: 6
description: "The two halves of the original Transformer, and how the field evolved around them."
---

# Encoders and Decoders: The Evolution

## The Short Answer

An encoder transforms an input into a compact, useful representation (a latent vector or a set of contextual vectors). A decoder transforms that representation back into something with explicit meaning: an image, a translated sentence, a generated token.

The evolution is not one story but three intertwined lineages:

- **Autoencoders** (compression and generation): standard AE → denoising AE → variational AE → masked AE.
- **Sequence-to-sequence** (translation and generation): RNN encoder-decoder → attention-augmented → Transformer encoder-decoder.
- **The Transformer family** (language): encoder-only (BERT) → decoder-only (GPT) → encoder-decoder (T5, BART).

The current state (2026): decoder-only has won for open-ended generation, encoder-only remains superior for classification and retrieval, and encoder-decoder is making a comeback for diffusion language models and remains the pragmatic choice when storage is not the constraint.

## Part 1: What Are Encoders and Decoders?

### The fundamental asymmetry

The distinction is functional, not architectural. Any set of layers can be an encoder or a decoder depending on interpretation:

| Role | What it does | Output |
|---|---|---|
| Encoder | Compresses input into a latent representation | A vector (or set of vectors) that captures the "essence" |
| Decoder | Reconstructs or generates from the latent representation | Something with explicit meaning (image, text, class) |

The latent space is the interface between them. A good encoder produces a latent representation that is compact, semantically rich, and useful for the downstream task.

### The infinite design space

There are infinitely many encoder-decoder pairs for any given dataset. For linear encoders, any set of linearly independent basis vectors works: PCA, ICA, and the DFT are all choices of basis with different properties (variance ordering, statistical independence, frequency localization). The choice of architecture is a design decision, not a mathematical necessity.

## Part 2: The Autoencoder Lineage

Autoencoders are the purest form of encoder-decoder: the input and output are the same, and the bottleneck forces the model to learn a useful representation.

### Standard autoencoder (AE)

**Architecture:** encoder (downsampling) → latent vector → decoder (upsampling).

**Objective:** minimize reconstruction error:

$$
\mathcal{L} = \sum_i (d_i - d_i')^2
$$

**Key limitation:** not generative. A given input always maps to the same single latent vector, and the latent space has no defined distribution to sample from. New data cannot be drawn.

### Denoising autoencoder (DAE, 2008)

**The innovation:** corrupt the input with noise during training, and train the model to reconstruct the clean original.

**Why it matters:** it forces the encoder to learn robust representations that capture the underlying structure rather than memorizing the input. The model learns to "clean" corrupted data. The optimal denoiser is closely tied to the score of the data distribution, which is why denoising objectives reappear in modern diffusion models.

**The corruption methods:** masking (setting a fraction of inputs to 0), Gaussian noise, salt-and-pepper noise.

### Sparse autoencoder (SAE)

**The innovation:** constrain the latent representation to be sparse, with only a small number of neurons active at once, via an L1 penalty or a k-sparse constraint.

**Why it matters:** each input is represented by a small combination of active features rather than a dense, entangled vector, which makes individual latent dimensions easier to interpret. Sparse dictionaries learned this way have become a standard tool for probing the internal representations of LLMs.

### Variational autoencoder (VAE, 2013)

**The breakthrough:** instead of mapping an input to a single point in latent space, map it to a probability distribution (typically Gaussian).

**The mechanism:** the encoder outputs the parameters of a distribution $$q(z \mid x)$$. A sample $$z$$ is drawn from this distribution and passed to the decoder. Because sampling is not differentiable, the reparameterization trick rewrites $$z = \mu + \sigma \odot \epsilon$$ with $$\epsilon \sim \mathcal{N}(0, I)$$, moving the randomness outside the learned parameters. The loss is the ELBO (Evidence Lower Bound):

$$
\mathcal{L}
= \mathbb{E}_{q(z \mid x)}\left[\log p(x \mid z)\right]
- D_{\mathrm{KL}}\!\left(q(z \mid x) \,\|\, p(z)\right)
$$

which balances reconstruction quality against closeness to a prior (standard Gaussian).

**Why it matters:** VAEs are generative. A random $$z$$ can be sampled from the prior and decoded into a novel image.

**The trade-off:** VAEs are no longer state of the art for image quality (diffusion models overtook them), but they are computationally efficient and have well-structured, interpretable latent spaces that support continuous interpolation. They remain the standard compression backbone for latent diffusion.

### Masked autoencoder (MAE)

**The innovation:** randomly mask a large fraction (e.g., 75%) of input patches and train the model to reconstruct the missing patches.

**Why it matters:** this is the vision analogue of BERT's masked language modeling. It forces the model to learn global context, since a missing patch cannot be reconstructed from local neighbors alone. The usual implementation is asymmetric: a heavy encoder sees only the visible patches, and a light decoder reconstructs the pixels. MAE became a standard self-supervised pre-training method for Vision Transformers.

### The autoencoder taxonomy

| Variant | Key idea | Generative? |
|---|---|---|
| Standard AE | Compress and reconstruct | No |
| Denoising AE | Reconstruct clean from noisy | No |
| Sparse AE | Sparse latent representation | No |
| Contractive AE | Penalize sensitivity to input changes | No |
| Variational AE | Learn a distribution over latent space | Yes |
| Adversarial AE | Use a discriminator to enforce latent prior | Yes |
| Graph AE | Encode graph structure | Depends |
| Masked AE | Reconstruct masked input | No (pre-training) |

## Part 3: The Sequence-to-Sequence Lineage

### The RNN encoder-decoder (2014)

**The architecture:** two RNNs (often LSTMs). The encoder reads the input sequence one token at a time, producing a final hidden state, a single vector representing the entire sentence. The decoder uses that vector to initialize its state and generates the output sequence one token at a time, trained with teacher forcing (each step conditioned on the previous true token).

**The bottleneck problem:** a single vector cannot capture all the syntactic and semantic complexity of a long sentence. By the time the decoder reaches the end, the source representation is "not useful after few decoder time steps."

### Attention-augmented encoder-decoder (2014–2015)

**The breakthrough:** instead of a single vector, the encoder produces annotation vectors, one contextual representation per input token. The decoder attends to the relevant parts of the input at each generation step.

**The mechanism:** the decoder's current state is the query. Each encoder output is a key. The similarity scores (through softmax) become attention weights. The decoder receives a weighted sum of the encoder outputs (the values). This is the direct ancestor of cross-attention.

**Why it matters:** the decoder can "attend" to different parts of the input as it generates, aligning "book" with "livre" when translating, for example. This led to state-of-the-art machine translation results.

### The Transformer encoder-decoder (2017)

**The revolution:** eliminate RNNs entirely. Replace recurrence with self-attention and parallel computation.

**The architecture:**

- **Encoder:** bidirectional self-attention. Each token attends to all other tokens, including future ones. Produces one vector per input token.
- **Decoder:** autoregressive generation. Self-attention over previous output tokens (causal mask) plus cross-attention over the encoder's representations.

Positional encodings supply sequence order, since attention itself is order-agnostic. The original model stacked six encoder and six decoder layers.

**Why it matters:** training became highly parallelizable, making it feasible to train much larger models. This is the architecture that enabled GPT, BERT, T5, and every modern LLM.

**The empirical proof:** a 2026 controlled comparison found the tuned Transformer achieved validation perplexity of 5.37, versus 20.08 for LSTM-with-attention, a 73.3% relative reduction.

## Part 4: The Transformer Family

The Transformer has three configurations, each with a different pre-training objective and a different strength.

### Encoder-only (BERT, RoBERTa)

**Architecture:** Transformer encoder with full bidirectional attention. Every token attends to every other token.

**Pre-training:** Masked Language Modeling (MLM), randomly masking tokens and predicting them from bidirectional context. BERT adds a [CLS] token whose final representation serves classification, plus next-sentence prediction; RoBERTa drops NSP and uses dynamic masking.

**Strength:** understanding. Excels at classification, sentiment analysis, NER, retrieval.

**Limitation:** limited generative capability. The pre-training objective (masked prediction) does not match the downstream generation function.

**The 2026 evidence:** a 400M encoder outperforms a 1B decoder on MNLI (a classification task). Encoders remain superior for classification and retrieval.

### Decoder-only (GPT, LLaMA, PaLM)

**Architecture:** Transformer decoder with causal attention mask; each token attends only to previous tokens.

**Pre-training:** autoregressive language modeling, predicting the next token given all previous tokens.

**Strength:** generation. Unparalleled at open-ended text generation, in-context learning, few-shot adaptation.

**Limitation:** requires extensive computational resources and data, with higher generation cost for long outputs.

**The 2026 consensus:** decoder-only has won for open-ended generation. The LLM community focuses "almost exclusively" on decoder-only models.

### Encoder-decoder (T5, BART)

**Architecture:** full Transformer: bidirectional encoder plus autoregressive decoder with cross-attention.

**Pre-training:** seq2seq denoising. T5 randomly replaces spans with sentinel tokens and the decoder predicts the replaced spans; BART is a denoising autoencoder with span permutation, masking, and infilling.

**Strength:** conditional generation. Excels at translation, summarization, and question answering: tasks with an input and a structured output.

**The trade-off:** encoder-decoder "should be preferred over decoder-only LMs if and only if there is no concern about storage." When parameter count is constrained, prefix LMs (decoder-only with a bidirectional prefix) are a suitable alternative.

**The 2026 revival:** encoder-decoder is making a comeback for diffusion language models. The E2D2 framework uses an encoder to represent clean tokens and a lightweight decoder to iteratively refine a noised sequence, achieving superior trade-offs between quality and inference throughput.

## Part 5: The Current State (2026)

### The architectural landscape

| Architecture | Best at | Representative | Status |
|---|---|---|---|
| Encoder-only | Classification, retrieval, understanding | BERT, RoBERTa, Ettin | Still superior for discriminative tasks |
| Decoder-only | Generation, in-context learning, reasoning | GPT-4, LLaMA, Claude | Dominant for LLMs |
| Encoder-decoder | Translation, summarization, conditional generation | T5, BART | Reviving for diffusion LMs |
| Autoencoder | Compression, generation, representation learning | VAE, MAE | Foundation for latent diffusion |

### The 2026 Ettin study

The most rigorous comparison to date:

- Encoder-only models excel at classification and retrieval.
- Decoder-only models excel at generative tasks.
- Adapting a decoder to encoder tasks (or vice versa) through continued training is subpar compared to using the reverse objective.
- A 400M encoder outperforms a 1B decoder on MNLI.
- A 1B decoder outperforms a 400M encoder on generative tasks.

The implication: architecture is not a "better or worse" question. It is a task-architecture matching question. Using a decoder for classification wastes capacity; using an encoder for generation cripples capability.

### The diffusion language model revival

The newest development: encoder-decoder diffusion language models.

The insight: discrete diffusion models perform two types of computation, representing clean tokens and denoising corrupted tokens. These can be separated into an encoder and a decoder.

The architecture (E2D2): an encoder represents clean tokens, and a lightweight decoder iteratively refines a noised sequence. This enables faster training of block diffusion models and superior trade-offs between generation quality and inference throughput.

Why it matters: diffusion LMs enable parallel token sampling, which is faster at inference than autoregressive decoding. Prior diffusion models used decoder-only architectures, invoking the full network at every denoising step. The encoder-decoder split makes diffusion LMs computationally practical.

## The One-Paragraph Summary

Encoders compress input into a latent representation; decoders reconstruct or generate from it. The autoencoder lineage (standard → denoising → sparse → variational → masked) established the compression-generation paradigm, with VAEs enabling generative sampling and MAEs becoming the vision analogue of BERT. The sequence-to-sequence lineage (RNN encoder-decoder → attention-augmented → Transformer encoder-decoder) solved translation and generation, with the Transformer's parallel self-attention enabling the LLM era. The Transformer family has three configurations: encoder-only (BERT) excels at classification and retrieval; decoder-only (GPT) dominates open-ended generation; encoder-decoder (T5, BART) excels at conditional generation and is reviving for diffusion language models. The 2026 Ettin study confirms the architecture-task matching principle: a 400M encoder beats a 1B decoder on MNLI, while the reverse holds for generation. The current frontier is encoder-decoder diffusion LMs (E2D2), which separate clean-token representation from iterative denoising for faster, more efficient parallel generation.
