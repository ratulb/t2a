---
layout: chapter
title: "From word2vec to Contextual Embeddings"
chapter: 4
permalink: /word2vec/
description: >
  How word vectors are learned, what a tokenizer does that word2vec never did,
  and why the embedding table at the bottom of a Transformer is trained rather than designed.
---

### Taking the lookup seriously

[Tokenization]({{ '/tokenization/' | relative_url }}) ended with integer token IDs and a lookup: each ID selects one row of an embedding matrix. This topic takes that lookup seriously. It starts with word2vec, the 2013 result that made dense word vectors mainstream, separates what it did from what modern tokenizers do, and follows the embedding table into a [Transformer]({{ '/transformer/' | relative_url }}), where it is trained end to end. [Attention]({{ '/attention/' | relative_url }}) then shows what happens to those vectors once attention starts mixing them across positions.

### The short version

The word2vec method (Mikolov et al., 2013) learns a dense vector for each word by training a shallow network to predict the words around it. It showed that these vectors carry meaning - similar words land near each other, and simple arithmetic on them captures analogies - and that learned representations beat one-hot encoding. It is not, however, what modern tokenizers do. Tokenizers such as those in the tiktoken family split text into subword pieces with a statistical merge procedure (byte pair encoding, [Tokenization]({{ '/tokenization/' | relative_url }})), and that step is deterministic and frozen before any model is trained. Word2vec's real legacy is conceptual: it established learned distributed representations as the way to encode meaning. That idea now lives in the embedding layer of the [Transformer]({{ '/transformer/' | relative_url }}), which is trained with the rest of the network instead of being fitted separately.

### word2vec: meaning from context

**The problem it solved.** Before word2vec, a word was usually a one-hot vector: one dimension per vocabulary entry, all zeros except a single one. Such vectors are sparse, high-dimensional and carry no notion of similarity - "cat" is as unrelated to "dog" as it is to "airplane", because every pair of distinct one-hots is equally distant.

**The core idea.** Learn a dense, low-dimensional vector (300 dimensions in the original experiments) per word, such that words appearing in similar contexts get similar vectors. This rests on the distributional hypothesis: words that occur in similar company have similar meanings - "you shall know a word by the company it keeps" (Firth, 1957).

**Two architectures.**

* **CBOW (continuous bag of words).** Predict a target word from its surrounding context words.
* **Skip-gram.** Predict the surrounding context words from a single target word.

**The training mechanism.** A shallow network with one hidden layer. The hidden layer's weights are the word vectors. The objective maximizes the probability of context words given a target word (or the reverse), with a softmax over the vocabulary. That softmax is expensive - one score per vocabulary entry per step - so the paper also uses two tricks that make it practical: a **hierarchical softmax** (a tree over the vocabulary, so the cost grows with the logarithm of its size) and **negative sampling** (train each true pair against a few random pairs instead of all alternatives).

**The famous result.** Vector arithmetic captures semantic relations: `king - man + woman ≈ queen`. The demonstration comes from the companion paper on linguistic regularities (Mikolov, Yih and Zweig, 2013), not from the original word2vec paper. Relations become directions in the space: the man → woman direction also takes king → queen.

**The limitations.**

* Static embeddings: one fixed vector per word regardless of context. "Bank" in "river bank" and in "bank account" gets the same vector.
* Poor handling of unseen words: a word absent from training has no vector at all.

### word2vec is not a tokenizer

A common conflation is to treat the two as the same thing: word2vec learned representations, while modern tokenizers do something else entirely. Tokenizers in the tiktoken family are subword tokenization algorithms - byte pair encoding and its variants - not neural embedding methods.

| | word2vec | Modern tokenizer (e.g. tiktoken/BPE) |
|---|---|---|
| What it produces | Dense vectors (embeddings) per word | Discrete token IDs (integers) |
| Granularity | Whole words | Subword pieces, from bytes up through merges |
| How it is built | Neural network trained to predict context | Statistical merging of frequent byte pairs |
| What it is used for | Static word representations | Splitting text into units the model can process |
| Context-dependent? | No - one vector per word | Not applicable - a fixed deterministic mapping |

BPE in one line ([Tokenization]({{ '/tokenization/' | relative_url }}) has the full walkthrough): start with a vocabulary of individual bytes (or characters), repeatedly merge the most frequent adjacent pair into a new token, and stop at the target vocabulary size. It is a compression procedure, not a learning procedure - no loss, no gradient, no notion of meaning.

**Two components that are easily conflated:**

| Component | What it does | Learned? |
|---|---|---|
| Tokenizer (BPE/tiktoken) | Text → token IDs | No - deterministic, fixed before training |
| Embedding layer | Token ID → vector | Yes - trained by gradient descent |

The tokenizer decides what the units are ("un" + "believ" + "able"). The embedding layer decides which vector each unit gets. The first is preprocessing; the second is the first layer of the model.

### Where word2vec's influence actually lives

The conceptual legacy is the claim that learned distributed representations beat hand-crafted or sparse ones. That claim is now universal, but it lives in the embedding layer, not the tokenizer. The lineage:

* **word2vec (2013)** showed that learned dense vectors capture word semantics.
* **ELMo and [BERT]({{ '/extras/bert/' | relative_url }}) (2018)** made embeddings contextual: the same word gets different vectors depending on its surroundings.
* **Modern LLMs** treat the embedding layer as the first layer of the network, learned jointly with everything else and optimized for next-token prediction rather than word similarity. The tokenizer remains a separate, deterministic step.

### Do the random embedding vectors change?

Yes. The embedding vectors start as random numbers and are updated by gradient descent during training, like every other weight. They change into representations that help the model predict the next token.

**The embedding layer is a lookup table.** It is a matrix `E` of shape `[vocab_size, embedding_dim]`. Token ID 42 selects row 42:

```python
E = random_matrix(vocab_size=50_000, dim=768)
vector_for_token_42 = E[42]   # a row lookup
```

Nothing fancier happens here - it is a table lookup - but the table entries are trainable parameters.

**The gradient flows back into the table.** Forward: IDs → lookup → vectors → Transformer layers → logits → cross-entropy loss. Backward: the gradient of the loss travels through every layer back to the lookup, and each row that appeared in the batch is updated:

```
E[token] ← E[token] − η · ∂L/∂E[token]
```

Only the rows for tokens that appeared in the batch move in that step. A token that never appears keeps its random vector - which is why rare tokens have poor embeddings ([Tokenization]({{ '/tokenization/' | relative_url }}) lists the same effect as under-trained tokens).

**What the gradient asks for.** The loss is next-token prediction, so the pressure on a row is: adjust this vector so that the prediction of the next token gets better. Over millions of steps that shapes the space so that words used in similar contexts drift toward similar vectors (they must produce similar predictions), and each vector becomes a compressed summary of how the word behaves - its syntactic role, its semantic category, its typical neighbours. This is the distributional hypothesis again, now discovered by training rather than designed.

**Before and after.** At initialization the values are noise and there is no structure: "cat" is as unrelated to "dog" as to "airplane". After training, "cat" and "dog" are close (high cosine similarity) and "cat" and "airplane" are far apart, and the vector for "cat" encodes noun-ness, animal-ness, typical sentence positions and typical followers ("sat", "meowed", "is"). The structure comes from the training signal, not from the initialization.

**Vector arithmetic survives.** `E["king"] - E["man"] + E["woman"] ≈ E["queen"]` holds in [Transformer]({{ '/transformer/' | relative_url }}) embeddings too. The man → woman direction matches king → queen because the training data uses those words in contexts that differ by gender in the same way. It is emergent, not programmed.

**Contextualization.** The raw embedding row is static per token: "bank" gets the same row whether the sentence is about rivers or money. The representation the model actually uses is contextual - the attention layers of [Attention]({{ '/attention/' | relative_url }}) refine each token's vector using its neighbours. The embedding layer supplies the starting point.

### Why random initialization works

**Why not start from word2vec?** It is sometimes done, but for large models trained on large corpora random initialization works just as well: there is enough data and enough steps to learn good embeddings from scratch.

**Symmetry breaking.** If every row started identical (all zeros, say), every token would receive identical gradients and stay identical forever - the model could never learn to tell tokens apart. Randomness gives each token a different starting point, so the gradient can push them into different regions of the space.

**Scale matters.** The variance of the initialization is not arbitrary: vectors too large cause exploding gradients, too small cause vanishing ones. Standard schemes (Xavier, He, or simply N(0, 0.02) as in GPT-2) set the scale so training stays stable - the same reason every other weight matrix in the network has a chosen initialization.

### The complete picture

```
Random embedding matrix E (vocab_size × dim)
        │
        │  token IDs → look up rows of E
        ▼
Embedding vectors (one per token in the batch)
        │
        │  Transformer layers (attention, FFN)   → Attention, Transformer
        ▼
Contextual representations
        │
        │  final layer → logits → softmax
        ▼
Predicted next-token distribution
        │
        │  cross-entropy loss against the actual next token
        ▼
Gradient flows back through every layer, including E
        │
        │  E[token] ← E[token] − η · ∂L/∂E[token]
        ▼
Embeddings updated to be more useful for next-token prediction
        │
        └── repeat millions of times ──▶ useful, structured embeddings
```

The random vectors become useful because the training signal repeatedly tells them how to help predict the next token. Over time the space organizes so that similar-context words cluster together, each vector encodes the word's role in the language, and the table becomes a compressed distributed representation of everything the model has learned about each token.

<details markdown="block">
<summary>Connecting the dots</summary>

| Direction | Topic | Link |
|---|---|---|
| ← | [Tokenization]({{ '/tokenization/' | relative_url }}) | The tokenizer fixes the units; the embedding table has one row per unit |
| → | [Attention]({{ '/attention/' | relative_url }}) | Contextualization: the static row becomes a context-dependent vector |
| → | [The Transformer]({{ '/transformer/' | relative_url }}) | The embedding table is the first layer and, tied, the last. In GPT-2 small it is nearly a third of the parameters |

</details>

### Sources

* Mikolov, Chen, Corrado and Dean, [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781) (2013) - the word2vec paper: CBOW, skip-gram and the training tricks. [In short →]({{ '/extras/paper-gists/' | relative_url }}#mikolov2013a)
* Mikolov, Sutskever, Chen, Corrado and Dean, [Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546) (2013) - negative sampling, frequent-word subsampling and phrase vectors. [In short →]({{ '/extras/paper-gists/' | relative_url }}#mikolov2013b)
