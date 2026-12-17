---
layout: chapter
title: "Self-Check Exercises"
chapter: 11
permalink: /exercises/
description: >
  A tiered test bank across the whole presentation - recall, compute, explain-and-connect
  and scenarios, plus diagram and talk drills - with click-to-reveal answers.
---


### How to use these exercises

Cover the answer. Write or say yours. Then open it.

Every question is tagged with the topics it draws on. When you miss one, follow its tags back to those topics, re-read them, then try again the next day. The tiers get harder: recall, then arithmetic, then explanation across topics, then scenarios.

| Tier | Questions | What to do |
|---|---|---|
| **Recall** | R1 to R20 | Answer each in one or two sentences from memory |
| **Compute** | C1 to C18 | Work them on paper first, then check against the code below |
| **Explain and connect** | E1 to E14 | Three to five sentences each. Name the topics you are linking |
| **Scenarios** | S1 to S6 | Give a structured outline, not an essay. The answers are outlines, so there are other good answers |
| **Drills** | 9 diagrams, 4 talks | Do them aloud or on a whiteboard |

### Tier 1: Recall

**R1** · [Big Picture]({{ '/' | relative_url }}#the-big-picture) · What three questions can you ask of any idea in this presentation?

<details class="answer"><summary>Answer</summary><p>What wall did the previous idea hit? What did this one change? What did it cost?</p></details>

**R2** · [Sequence Models]({{ '/sequence-models/' | relative_url }}) · Why do shared weights make vanishing and exploding gradients more likely in an RNN than in a feed-forward network?

<details class="answer"><summary>Answer</summary><p>The same matrix is applied at every step, so its effect compounds, like a matrix raised to a high power. If the effect is below 1 the gradient vanishes. Above 1 it explodes. A feed-forward network has different weights in each layer, so the factors vary instead of repeating.</p></details>

**R3** · [Sequence Models]({{ '/sequence-models/' | relative_url }}) · What does the LSTM's cell state do that a plain RNN's hidden state does not?

<details class="answer"><summary>Answer</summary><p>It is updated by addition and gated: <code>c(t) = f ⊙ c(t-1) + i ⊙ g</code>. The gradient along that path is a product of forget-gate values, which the network can learn to keep near 1. A plain RNN's gradient is a product of repeatedly squashed matrix multiplications.</p></details>

**R4** · [Tokenization]({{ '/tokenization/' | relative_url }}) · What two things does BPE training produce?

<details class="answer"><summary>Answer</summary><p>A vocabulary and an ordered list of merges. Encoding applies the merges in the order they were learned.</p></details>

**R5** · [Tokenization]({{ '/tokenization/' | relative_url }}) · Why are "cat" and " cat" (with a leading space) different tokens?

<details class="answer"><summary>Answer</summary><p>In byte-level BPE the space belongs to the token. A word with a leading space is a different pre-token, so it gets its own vocabulary entry, its own ID and its own embedding.</p></details>

**R6** · [Attention]({{ '/attention/' | relative_url }}) · What do the query, key and value each represent, and how are they combined?

<details class="answer"><summary>Answer</summary><p>Query: what a token is looking for. Key: what each token offers for matching. Value: the content that gets passed along. The scores <code>Q·K^T</code> are scaled and passed through softmax to give weights, and the output is the weighted sum of the values.</p></details>

**R7** · [Attention]({{ '/attention/' | relative_url }}) · Why are attention scores divided by √d_k?

<details class="answer"><summary>Answer</summary><p>A dot product of two d-dimensional vectors has a variance that grows with d. Large scores push softmax towards one-hot, where the gradient nearly vanishes. Dividing by √d_k keeps the scores in a range where softmax has not collapsed to one-hot and gradients still flow.</p></details>

**R8** · [Transformer]({{ '/transformer/' | relative_url }}) · What are the two steps in "communicate, then compute"?

<details class="answer"><summary>Answer</summary><p>Communicate: attention lets tokens exchange information. Compute: the feed-forward network transforms each token's vector on its own, with the same weights at every position. Residual connections and layer norm keep deep stacks trainable.</p></details>

**R9** · [Transformer]({{ '/transformer/' | relative_url }}) · Why does a Transformer need positional encoding?

<details class="answer"><summary>Answer</summary><p>Attention compares vectors and ignores where they sit. Shuffle the tokens and the outputs shuffle with them. A position code added to each embedding injects order.</p></details>

**R10** · [Transformer]({{ '/transformer/' | relative_url }}) · Why can a Transformer train on all positions at once, yet generate only one token at a time?

<details class="answer"><summary>Answer</summary><p>In training the whole sequence is fed in together, a causal mask hides the future, and every position predicts its next token in one pass. In generation the next token does not exist until the previous one has been produced, so passes must happen in sequence. The KV cache avoids recomputing the past.</p></details>

**R11** · [Transformer]({{ '/transformer/' | relative_url }}) · Name the three Transformer families and one use for each.

<details class="answer"><summary>Answer</summary><ul><li>Encoder-only (BERT): understanding, such as classification, search and embeddings.</li><li>Decoder-only (GPT family, Llama): generation, chat, code, agents.</li><li>Encoder-decoder (original Transformer, T5): translation and summarization.</li></ul></details>

**R12** · [Diffusion]({{ '/diffusion/' | relative_url }}) · Why does diffusion undo the corruption in many small steps instead of one big jump?

<details class="answer"><summary>Answer</summary><p>Undoing a little noise is an easy problem; going from pure static to a finished picture in one jump is not. Each step only has to make the sample slightly cleaner, and the network can be trained on that local task. The same holds for masking: filling in a few blanks is easier than filling in the whole sentence at once.</p></details>

**R13** · [Diffusion]({{ '/diffusion/' | relative_url }}) · What does the guidance dial cost, and what does turning it up do?

<details class="answer"><summary>Answer</summary><p>A second pass per step: the model computes both the prompt-guided prediction and the plain one. Turning it up follows the prompt more closely and reduces variety. Too high, and images look oversaturated or artificial.</p></details>

**R14** · [Post-Training]({{ '/post-training/' | relative_url }}) · What does SFT learn from, and what does RLHF learn from?

<details class="answer"><summary>Answer</summary><p>SFT learns from demonstrations: a prompt and an ideal answer, trained with the next-token loss on the answer. RLHF learns from comparisons: someone says which of two answers is better, a reward model is trained on that, and the policy is optimized against it with a KL leash to a reference model.</p></details>

**R15** · [Post-Training]({{ '/post-training/' | relative_url }}) · In GRPO, why is there no learning signal when every answer in a group gets the same reward?

<details class="answer"><summary>Answer</summary><p>The advantage is (reward − group mean) / group std. If all rewards are equal, every answer equals the mean, so every advantage is 0. Prompts that are too easy or too hard waste compute.</p></details>

**R16** · [Agents]({{ '/agents/' | relative_url }}) · The model chooses a tool call. Who actually runs it?

<details class="answer"><summary>Answer</summary><p>The harness, which is the program around the model. The model only emits the request. The harness parses and checks it, runs the tool, and appends the result to the context.</p></details>

**R17** · [Agents]({{ '/agents/' | relative_url }}) · What are the three legs of the lethal trifecta?

<details class="answer"><summary>Answer</summary><p>Access to private data, exposure to untrusted content, and the ability to communicate externally. With all three, an attacker can plant instructions in content the agent reads and have it send private data out.</p></details>

**R18** · [Ops]({{ '/ops-landscape/' | relative_url }}) · Why do request-level logs miss most agent failures?

<details class="answer"><summary>Answer</summary><p>Each model call can look healthy while the run goes wrong: a stale tool result, an early mistake that poisons later steps, or a loop. None of that appears as an error. A trace of the whole run, with model calls and tool calls nested as spans, shows the sequence.</p></details>

**R19** · [Ops]({{ '/ops-landscape/' | relative_url }}) · What is the unit of release for an LLM system?

<details class="answer"><summary>Answer</summary><p>The whole bundle: model version, prompt, tool definitions, retrieval index, guardrail settings and the tokenizer. Version, test and roll them out together, with a one-step rollback.</p></details>

**R20** · [Diffusion]({{ '/diffusion/' | relative_url }}) · In a diffusion language model, what plays the role of noise, and why can't words be noised like pixels?

<details class="answer"><summary>Answer</summary><p>Masking. A pixel is a continuous number, so Gaussian noise makes sense. A token is discrete: there is no "slightly noised" version of a word. Replacing tokens with a MASK is a corruption that works for a finite vocabulary, and the model learns to restore the masked tokens.</p></details>


### Tier 2: Compute

**C1** · [Sequence Models]({{ '/sequence-models/' | relative_url }}) · A one-number RNN uses <code>h(t) = tanh(1.0 · x(t) + 0.5 · h(t-1))</code> with h(0) = 0. The inputs are 2, then 0. Find h(1) and h(2).

<details class="answer"><summary>Answer</summary><p>h(1) = tanh(2) = <strong>0.964</strong>. h(2) = tanh(0.5 × 0.964) = tanh(0.482) = <strong>0.448</strong>. The strong signal has already more than halved.</p></details>

**C2** · [Sequence Models]({{ '/sequence-models/' | relative_url }}) · A gradient is multiplied by 0.9 at each of 50 steps. What fraction survives?

<details class="answer"><summary>Answer</summary><p>0.9<sup>50</sup> ≈ <strong>0.0052</strong>, about half of one percent.</p></details>

**C3** · [Tokenization]({{ '/tokenization/' | relative_url }}) · Corpus: low ×5, lower ×2, newest ×6, widest ×3, split into characters. Which pair does BPE merge first, and how often does it occur? Break ties alphabetically.

<details class="answer"><summary>Answer</summary><p><code>e + s</code> and <code>s + t</code> each occur 9 times (6 in newest, 3 in widest). The alphabetical tie-break picks <strong>e + s</strong>, giving the new token <code>es</code>.</p></details>

**C4** · [Attention]({{ '/attention/' | relative_url }}) · How many attention scores per head per layer for 8,000 tokens? What happens if the context doubles?

<details class="answer"><summary>Answer</summary><p>8,000² = <strong>64 million</strong>. At 16,000 tokens it is 256 million, <strong>4 times</strong> as many.</p></details>

**C5** · [Attention]({{ '/attention/' | relative_url }}) · Raw scores for one query against three keys are [1, 4, 3]. After dividing by √2 and applying softmax, roughly what weight goes to the second key?

<details class="answer"><summary>Answer</summary><p>About <strong>0.62</strong>. The three weights are roughly [0.07, 0.62, 0.31].</p></details>

**C6** · [Transformer]({{ '/transformer/' | relative_url }}) · How many parameters does one Transformer block have at d = 1,024, ignoring biases and norms?

<details class="answer"><summary>Answer</summary><p>12d² = 12 × 1,048,576 = <strong>12,582,912</strong> (4d² in attention plus 8d² in the feed-forward network).</p></details>

**C7** · [Transformer]({{ '/transformer/' | relative_url }}) · How many bytes of KV cache does each token need in a model with 24 layers and hidden size 2,048, in fp16?

<details class="answer"><summary>Answer</summary><p>2 × 24 × 2,048 × 2 = <strong>196,608 bytes</strong> (192 KiB). The first 2 is for keys and values. The last 2 is bytes per number.</p></details>

**C8** · [Diffusion]({{ '/diffusion/' | relative_url }}) · A 4,000-token answer is 35% masked. About how many tokens are masked?

<details class="answer"><summary>Answer</summary><p>4,000 × 0.35 = <strong>1,400</strong> tokens.</p></details>

**C9** · [Diffusion]({{ '/diffusion/' | relative_url }}), [Ops]({{ '/ops-landscape/' | relative_url }}) · Mercury emits about 1,000 tokens per second. A 7B autoregressive model at the memory-bandwidth ceiling emits about 140 (see Ops). How many times faster is Mercury?

<details class="answer"><summary>Answer</summary><p>1,000 / 140 ≈ <strong>7 times</strong>. The comparison is rough: different models, hardware and quality, but it shows the size of the gap that parallel decoding is chasing.</p></details>

**C10** · [Post-Training]({{ '/post-training/' | relative_url }}) · What is the reward-model loss when r_chosen = 2.0 and r_rejected = −1.0?

<details class="answer"><summary>Answer</summary><p>The gap is 3.0, σ(3) = 0.953, so the loss is −ln 0.953 ≈ <strong>0.049</strong>. A confident, correct ranking costs almost nothing.</p></details>

**C11** · [Post-Training]({{ '/post-training/' | relative_url }}) · Compute the GRPO advantages for rewards 1, 1, 1, 0.

<details class="answer"><summary>Answer</summary><p>Mean 0.75, standard deviation 0.43. Advantages: <strong>+0.58, +0.58, +0.58, −1.73</strong>. The one failure is penalized hard.</p></details>

**C12** · [Post-Training]({{ '/post-training/' | relative_url }}) · LoRA at rank 16 on a 4,096 × 4,096 matrix: how many trainable numbers, and what fraction of the matrix?

<details class="answer"><summary>Answer</summary><p>2 × 4,096 × 16 = <strong>131,072</strong>, which is 1/128 of the 16,777,216 in the matrix (about 0.8%).</p></details>

**C13** · [Agents]({{ '/agents/' | relative_url }}) · Per-step reliability is 97%. About how likely is a 20-step task to succeed with no recovery?

<details class="answer"><summary>Answer</summary><p>0.97<sup>20</sup> ≈ 0.54, so about <strong>54%</strong>.</p></details>

**C14** · [Agents]({{ '/agents/' | relative_url }}) · A run starts at 3,000 tokens and each step adds 1,000. How many tokens are read in total over 6 steps, compared with the final context?

<details class="answer"><summary>Answer</summary><p>The steps read 3,000, 4,000, 5,000, 6,000, 7,000 and 8,000, totalling <strong>33,000</strong>. The final context is 8,000, so the run read about <strong>4.1 times</strong> more.</p></details>

**C15** · [Ops]({{ '/ops-landscape/' | relative_url }}) · Training bins are [25%, 25%, 25%, 25%] and live traffic is [30%, 30%, 20%, 20%]. What is the PSI, and what does it suggest?

<details class="answer"><summary>Answer</summary><p>PSI ≈ <strong>0.04</strong>. That is below the common 0.1 threshold: stable, no action needed yet.</p></details>

**C16** · [Ops]({{ '/ops-landscape/' | relative_url }}) · A 7B model has 14 GB of weights on an 80 GB GPU. The cache costs 524,288 bytes per token. How many 2,048-token requests fit?

<details class="answer"><summary>Answer</summary><p>Each request needs 2,048 × 524,288 bytes ≈ 1.07 GB. (80 − 14) / 1.07 ≈ <strong>61</strong>. Real systems fit somewhat fewer, because activations and overhead take space.</p></details>

**C17** · [Ops]({{ '/ops-landscape/' | relative_url }}) · A run costs $0.20 and succeeds 80% of the time. What does one success cost?

<details class="answer"><summary>Answer</summary><p>$0.20 / 0.8 = <strong>$0.25</strong>.</p></details>

**C18** · [Post-Training]({{ '/post-training/' | relative_url }}), [Ops]({{ '/ops-landscape/' | relative_url }}) · A reasoning model writes 8,000 tokens at 140 tokens per second. How long does that take, at best?

<details class="answer"><summary>Answer</summary><p>8,000 / 140 ≈ <strong>57 seconds</strong>. All 8,000 tokens are also billed, and they occupy the context window and the KV cache.</p></details>


### Tier 3: Explain and connect

**E1** · [Sequence Models]({{ '/sequence-models/' | relative_url }}), [Attention]({{ '/attention/' | relative_url }}) · Give three limits of RNNs and say how attention addresses each.

<details class="answer"><summary>Answer</summary><ul><li><strong>Sequential.</strong> Step t needs step t−1, so nothing runs in parallel. Attention computes all positions at once.</li><li><strong>Forgetting.</strong> Gradients vanish and early tokens fade. Attention gives every token a direct path to every other.</li><li><strong>Bottleneck.</strong> The classic encoder-decoder squeezes the source into one vector. Attention lets the decoder look at every encoder state.</li></ul></details>

**E2** · [Attention]({{ '/attention/' | relative_url }}), [Transformer]({{ '/transformer/' | relative_url }}) · Why is a single attention layer not a complete model? Name the gaps and the parts of the Transformer that fill them.

<details class="answer"><summary>Answer</summary><ul><li>Order-blind: positional encoding.</li><li>One view per token: multi-head attention.</li><li>It only mixes vectors and adds no per-token computation: the feed-forward network.</li><li>One layer is shallow: stacking blocks, held together by residual connections and layer norm.</li></ul></details>

**E3** · [Sequence Models]({{ '/sequence-models/' | relative_url }}), [Transformer]({{ '/transformer/' | relative_url }}) · What do an LSTM cell and a residual connection have in common?

<details class="answer"><summary>Answer</summary><p>Both <strong>add</strong> a correction instead of overwriting: <code>c = f ⊙ c + i ⊙ g</code> and <code>x + Sublayer(x)</code>. That gives the gradient a direct path, which avoids the repeated-multiplication problem. It is the same idea found twice.</p></details>

**E4** · [Tokenization]({{ '/tokenization/' | relative_url }}), [Attention]({{ '/attention/' | relative_url }}), [Transformer]({{ '/transformer/' | relative_url }}) · Trace how a tokenizer's choices show up in cost and parameter count.

<details class="answer"><summary>Answer</summary><ul><li>Fewer tokens per text means a smaller n, cheaper attention (which grows as n²), and more text in the context window.</li><li>The vocabulary size V sets the embedding table (V × d) and the output layer. In GPT-2 small the table is nearly a third of all parameters.</li><li>A language that was thin in the tokenizer's corpus needs many more tokens for the same meaning: more cost and less usable context.</li></ul></details>

**E5** · [Attention]({{ '/attention/' | relative_url }}), [Agents]({{ '/agents/' | relative_url }}) · Why does [prompt injection]({{ '/extras/paper-gists/' | relative_url }}#echoleak2025) work, in terms of how attention treats the context?

<details class="answer"><summary>Answer</summary><p>Everything in the context is tokens, and attention has no built-in split between trusted instructions and untrusted data. A sentence in a web page can read like an instruction and be followed. So the defenses have to be structural: remove a leg of the trifecta, give least privilege, require approval for sensitive actions.</p></details>

**E6** · [Transformer]({{ '/transformer/' | relative_url }}), [Diffusion]({{ '/diffusion/' | relative_url }}) · Contrast how an LLM and a diffusion model are trained and how they generate.

<details class="answer"><summary>Answer</summary><ul><li><strong>LLM:</strong> trained with cross-entropy on the next token. Generation writes one token at a time and never revises. Cost follows the number of tokens.</li><li><strong>Diffusion:</strong> trained by regression on noise or velocity. Generation refines the whole output over a fixed number of steps. Cost follows steps × resolution (× 2 with guidance).</li></ul></details>

**E7** · [Tokenization]({{ '/tokenization/' | relative_url }}), [Diffusion]({{ '/diffusion/' | relative_url }}) · How is the VAE in latent diffusion like a tokenizer?

<details class="answer"><summary>Answer</summary><p>Both are trained first and then frozen. Everything downstream works on their output: IDs for the tokenizer, a 48-times-smaller latent for the VAE. And both set limits: what the representation cannot express, the model cannot produce.</p></details>

**E8** · [Post-Training]({{ '/post-training/' | relative_url }}) · Why does the RLHF objective subtract a KL term? What does that not fix?

<details class="answer"><summary>Answer</summary><p>A reward model is a proxy. Optimizing hard against it finds its quirks. The KL term penalizes drifting from the reference model, so a policy that gains reward by moving far away can come out worse overall (for example 3.0 − 0.1 × 30 = 0, against 1.5 for a modest change). It does not fully solve reward hacking, especially when the reward model's errors are heavy-tailed, and it does not fix bias in the preference data.</p></details>

**E9** · [Post-Training]({{ '/post-training/' | relative_url }}), [Agents]({{ '/agents/' | relative_url }}) · How does post-training make agents possible?

<details class="answer"><summary>Answer</summary><p>A base model will not reliably follow a tool schema or know when to stop. SFT teaches the chat template and tool-call format. Preference tuning shapes behavior. RLVR trains reasoning and task completion against checkable outcomes. The harness in <a href="{{ '/agents/' | relative_url }}">Agents</a> then relies on all of those learned behaviors.</p></details>

**E10** · [Agents]({{ '/agents/' | relative_url }}), [Ops]({{ '/ops-landscape/' | relative_url }}) · Why does reliability compound across steps, and which Ops practices respond to it?

<details class="answer"><summary>Answer</summary><p>If each step succeeds with probability p, a task of n steps succeeds with probability p<sup>n</sup>. At 95% per step, 20 steps succeed about 36% of the time. Responses: verification steps and tests, step budgets, approval gates, traces, metrics such as task success rate and cost per success, regression suites, and gradual release.</p></details>

**E11** · [Transformer]({{ '/transformer/' | relative_url }}), [Ops]({{ '/ops-landscape/' | relative_url }}) · Why is decoding limited by memory bandwidth, and why does batching help?

<details class="answer"><summary>Answer</summary><p>Each generated token requires reading every weight once, for very little arithmetic. 14 GB at 2 TB/s takes 7 ms, a ceiling of about 140 tokens per second per request. Batching shares each weight read across all requests in the batch. It is limited by KV-cache memory, which grows with every request.</p></details>

**E12** · [Big Picture]({{ '/' | relative_url }}#the-big-picture) · Pick three of the recurring ideas and give one place each appears.

<details class="answer"><summary>Answer</summary><p>Any three, for example: <strong>loops</strong> (RNN steps, generation, denoising, RL, the agent loop); <strong>repeated multiplication</strong> (gradients in <a href="{{ '/sequence-models/' | relative_url }}">Sequence Models</a>, reliability in <a href="{{ '/agents/' | relative_url }}">Agents</a>); <strong>additive paths</strong> (LSTM, residuals, LoRA); <strong>the n² cost</strong> (attention, patches, agent histories, KV cache); <strong>compress, then work</strong> (tokens, latents, adapters); <strong>freeze, then build</strong> (tokenizer, VAE, reference model); <strong>proxies get gamed</strong> (reward hacking, biased judges).</p></details>

**E14** · [Diffusion]({{ '/diffusion/' | relative_url }}), [Transformer]({{ '/transformer/' | relative_url }}) · Why can a diffusion language model use bidirectional context while a GPT-style model cannot, and what does each gain and lose?

<details class="answer"><summary>Answer</summary><p>A GPT-style model is trained causally: each token may see only the past, because generation appends tokens. A diffusion LM is trained on masked spans with no causal mask, so every position sees both sides. It gains editing, infilling and whole-output refinement. It loses the strict left-to-right dependency: tokens predicted in parallel do not condition on each other, and similar-size models still trail autoregressive quality.</p></details>

**E13** · [Sequence Models]({{ '/sequence-models/' | relative_url }}), [Transformer]({{ '/transformer/' | relative_url }}), [Agents]({{ '/agents/' | relative_url }}) · Compare how an RNN, a Transformer and an agent each "remember".

<details class="answer"><summary>Answer</summary><ul><li><strong>RNN:</strong> one fixed-size hidden state, overwritten at every step and unreadable.</li><li><strong>Transformer:</strong> the whole context stays visible through attention, and the KV cache grows with length.</li><li><strong>Agent:</strong> explicit text memory (the transcript, notes, retrieved documents) that can be read, searched and edited, bounded by the context window.</li></ul></details>


### Tier 4: Scenarios

**S1** · [Agents]({{ '/agents/' | relative_url }}), [Ops]({{ '/ops-landscape/' | relative_url }}) · A support agent reads customer emails and can issue refunds. What can go wrong, and what do you put in place?

<details class="answer"><summary>Answer</summary><ul><li>It has all three legs of the lethal trifecta: private customer data, untrusted content (anyone can email it), and external actions.</li><li>Remove or limit a leg. For example, split reading from acting.</li><li>Least privilege: allowlisted tools and a refund cap.</li><li>Human approval above a threshold, and for anything irreversible.</li><li>Treat email text as untrusted data. Test with injection cases.</li><li>Step and spend budgets. Trace every tool call.</li></ul></details>

**S2** · [Ops]({{ '/ops-landscape/' | relative_url }}) · Two months after launch, answer quality drops. No code changed. How do you investigate?

<details class="answer"><summary>Answer</summary><ul><li>Use traces and dashboards to find when it started and which tasks are affected.</li><li>Did the provider update the model? Was the version pinned?</li><li>Check input drift (PSI), concept drift, and whether the retrieval index went stale.</li><li>Check for changes to the prompt, tools or schemas, and tool error rates.</li><li>Reproduce with the regression suite. Roll back the bundle if needed. Add the failures as new tests.</li></ul></details>

**S3** · [Post-Training]({{ '/post-training/' | relative_url }}), [Ops]({{ '/ops-landscape/' | relative_url }}) · Costs per task doubled after switching to a reasoning model. What is happening, and what are your options?

<details class="answer"><summary>Answer</summary><ul><li>Thinking multiplies output tokens (for example 25 times), which also raises latency and cache use.</li><li>Measure cost per success. If success rose enough, it may be worth it.</li><li>Route easy tasks to a cheaper model. Cap thinking effort. Cache repeated prefixes. Shorten the context.</li><li>Evaluate quality at each setting, not only cost.</li></ul></details>

**S4** · [Post-Training]({{ '/post-training/' | relative_url }}), [Agents]({{ '/agents/' | relative_url }}) · You need answers about internal documents that change daily. Fine-tune, or use retrieval?

<details class="answer"><summary>Answer</summary><ul><li>Retrieval (RAG): fresh, can cite sources, no retraining. Needs a good index, chunking, access control, and care about injection through documents.</li><li>Fine-tuning (for example LoRA): good for behavior, style and format. Poor for facts that change daily.</li><li>Often both. Evaluate on real questions.</li></ul></details>

**S5** · [Tokenization]({{ '/tokenization/' | relative_url }}) · A tokenizer trained mostly on English is used in a product for another language. What are the symptoms, and what are your options?

<details class="answer"><summary>Answer</summary><ul><li>Symptoms: many more tokens per sentence, so higher cost, less usable context, and sometimes worse quality.</li><li>Measure tokens per word against English.</li><li>You cannot swap the tokenizer of a trained model. Choose a model whose tokenizer covers the language. Extending the vocabulary needs more training. Compact prompts to limit the damage.</li></ul></details>

**S6** · [Post-Training]({{ '/post-training/' | relative_url }}), [Agents]({{ '/agents/' | relative_url }}), [Ops]({{ '/ops-landscape/' | relative_url }}) · Design a release process for an agent that edits code in a repository.

<details class="answer"><summary>Answer</summary><ul><li>Sandbox it, with least-privilege repository access and no secrets in prompts.</li><li>Run the tests as a verifier before any change is accepted.</li><li>Step and spend budgets. Human approval before anything is merged or pushed.</li><li>An offline suite of past tasks, then shadow mode, then a canary.</li><li>Traces and metrics: success rate, steps per task, cost per success.</li><li>Pin the model version. Keep a one-step rollback of the whole bundle.</li></ul></details>


### Drills

**Draw from memory.** One diagram each, labelled, with the key numbers.

* An RNN unrolled over four steps. Mark what is shared. ([Sequence Models]({{ '/sequence-models/' | relative_url }}))
* An LSTM cell. Say what each gate does. ([Sequence Models]({{ '/sequence-models/' | relative_url }}))
* BPE run by hand on a small corpus. ([Tokenization]({{ '/tokenization/' | relative_url }}))
* The attention pipeline with matrix shapes. ([Attention]({{ '/attention/' | relative_url }}))
* One Transformer block with both residual paths. ([Transformer]({{ '/transformer/' | relative_url }}))
* Diffusion's forward and reverse processes, then the masked version for text. ([Diffusion]({{ '/diffusion/' | relative_url }}))
* The RLHF loop with the reference model and the KL leash. Then change one box to make it RLVR. ([Post-Training]({{ '/post-training/' | relative_url }}))
* The agent loop. Mark what the model does and what the harness does. ([Agents]({{ '/agents/' | relative_url }}))
* The Ops staircase, then one agent trace with its spans. ([Ops]({{ '/ops-landscape/' | relative_url }}))

**Explain aloud in two minutes, without jargon.**

* How self-attention works.
* Why an agent needs memory, and where each kind of memory lives.
* The difference between SFT, RLHF and RLVR.
* Why a model that is 95% reliable per step fails most 20-step tasks.

### Check your arithmetic

This script recomputes the answers to the Compute tier.

```python
import math
import numpy as np

sigmoid = lambda x: 1 / (1 + math.exp(-x))

# C1: one-number RNN
h = 0.0
for x in (2.0, 0.0):
    h = math.tanh(1.0 * x + 0.5 * h)
    print("C1", round(h, 3))

print("C2", round(0.9 ** 50, 4))
print("C4", 8000 ** 2, 16000 ** 2)
print("C6", 12 * 1024 ** 2)
print("C7", 2 * 24 * 2048 * 2)
print("C8", 4000 * 0.35)
print("C9", round(1000 / 140, 1))
print("C10", round(-math.log(sigmoid(2.0 - (-1.0))), 3))

r = np.array([1, 1, 1, 0], dtype=float)
print("C11", ((r - r.mean()) / r.std()).round(2))

print("C12", 2 * 4096 * 16, (4096 * 4096) / (2 * 4096 * 16))
print("C13", round(0.97 ** 20, 2))

reads = [3000 + 1000 * k for k in range(6)]
print("C14", sum(reads), reads[-1], round(sum(reads) / reads[-1], 1))

expected, live = [.25] * 4, [.30, .30, .20, .20]
print("C15", round(sum((a - e) * math.log(a / e) for a, e in zip(live, expected)), 3))

per_request_gb = 2048 * 524_288 / 1e9
print("C16", round(per_request_gb, 2), int((80 - 14) // per_request_gb))
print("C17", 0.20 / 0.8)
print("C18", round(8000 / 140))
```

C3 and C5 are easiest to verify with the BPE trainer in [Tokenization]({{ '/tokenization/' | relative_url }}) and the attention example in [Attention]({{ '/attention/' | relative_url }}).
