---
layout: chapter
title: "Post-Training: From Base Model to Assistant"
chapter: 8
permalink: /post-training/
description: >
  A pretrained model only continues text. SFT, preference tuning, RLVR and reasoning models are what turn it into an assistant.
---

### A predictor is not an assistant

[Transformer]({{ '/transformer/' | relative_url }}) ended with a next-token predictor. Ask a freshly pretrained model, "What is the capital of France?" and it will probably respond with another question — the next one on the quiz. In the text it was trained on, a question like that is usually followed by more questions, not by answers. It is not trying to help; it is trying to continue.

**Post-training** is everything that happens after pretraining to turn that predictor into something people can use: an assistant that follows instructions, declines some requests, and keeps a consistent tone. More recently it also produces **[reasoning models]({{ '/extras/paper-gists/' | relative_url }}#reasoning-models)** that think before they answer.

How much does post-training add? The [InstructGPT]({{ '/extras/paper-gists/' | relative_url }}#ouyang2022) work (2022) is the clearest early evidence. Its human evaluators preferred outputs from a 1.3-billion-parameter InstructGPT model over those of the 175-billion-parameter GPT-3, despite 100 times fewer parameters. The reinforcement-learning stage used less than 2% of the compute and data of pretraining. The authors described the method as unlocking capabilities GPT-3 already had, and noted that it has limited ability to teach genuinely new ones.

Hold that as the working picture: **pretraining supplies knowledge, and post-training shapes how it is used.** Modern pipelines are larger, and how much post-training can *add*, especially for reasoning, is an active research question.

### The pipeline at a glance

<div class="fig"><svg viewBox="0 0 870 236" role="img" aria-label="Post-training pipeline: base model, supervised fine-tuning, preference tuning, reinforcement learning with verifiable rewards, assistant"><defs><marker id="fp1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker></defs><rect x="10" y="40" width="150" height="56" rx="8" class="d-box"/><text x="85.0" y="65.0" text-anchor="middle" class="d-t">Base model</text><text x="85.0" y="82.0" text-anchor="middle" class="d-ts">Transformer · pretrained</text><line x1="162" y1="68" x2="182" y2="68" class="d-line" marker-end="url(#fp1a)"/><rect x="185" y="40" width="150" height="56" rx="8" class="d-box"/><text x="260.0" y="65.0" text-anchor="middle" class="d-t">SFT</text><text x="260.0" y="82.0" text-anchor="middle" class="d-ts">imitate examples</text><line x1="337" y1="68" x2="357" y2="68" class="d-line" marker-end="url(#fp1a)"/><rect x="360" y="40" width="150" height="56" rx="8" class="d-box"/><text x="435.0" y="65.0" text-anchor="middle" class="d-t">Preference tuning</text><text x="435.0" y="82.0" text-anchor="middle" class="d-ts">RLHF or DPO</text><line x1="512" y1="68" x2="532" y2="68" class="d-line" marker-end="url(#fp1a)"/><rect x="535" y="40" width="150" height="56" rx="8" class="d-box"/><text x="610.0" y="65.0" text-anchor="middle" class="d-t">RL, verifiable rewards</text><text x="610.0" y="82.0" text-anchor="middle" class="d-ts">RLVR with GRPO</text><line x1="687" y1="68" x2="707" y2="68" class="d-line" marker-end="url(#fp1a)"/><rect x="710" y="40" width="150" height="56" rx="8" class="d-hi"/><text x="785.0" y="65.0" text-anchor="middle" class="d-t">Assistant</text><text x="785.0" y="82.0" text-anchor="middle" class="d-ts">or reasoning model</text><text x="85.0" y="126" text-anchor="middle" class="d-ts">learns from:</text><text x="85.0" y="144" text-anchor="middle" class="d-t">raw text</text><text x="260.0" y="126" text-anchor="middle" class="d-ts">learns from:</text><text x="260.0" y="144" text-anchor="middle" class="d-t">prompt + ideal answer</text><text x="435.0" y="126" text-anchor="middle" class="d-ts">learns from:</text><text x="435.0" y="144" text-anchor="middle" class="d-t">which answer is better</text><text x="610.0" y="126" text-anchor="middle" class="d-ts">learns from:</text><text x="610.0" y="144" text-anchor="middle" class="d-t">checkable answers</text><text x="785.0" y="126" text-anchor="middle" class="d-ts">result:</text><text x="785.0" y="144" text-anchor="middle" class="d-t">behavior, not new facts</text><text x="85.0" y="172" text-anchor="middle" class="d-ts">teaches:</text><text x="85.0" y="190" text-anchor="middle" class="d-t">knowledge, language</text><text x="260.0" y="172" text-anchor="middle" class="d-ts">teaches:</text><text x="260.0" y="190" text-anchor="middle" class="d-t">format, instructions</text><text x="435.0" y="172" text-anchor="middle" class="d-ts">teaches:</text><text x="435.0" y="190" text-anchor="middle" class="d-t">helpfulness, tone</text><text x="610.0" y="172" text-anchor="middle" class="d-ts">teaches:</text><text x="610.0" y="190" text-anchor="middle" class="d-t">reasoning, code, tools</text><text x="435" y="222" text-anchor="middle" class="d-ts">Same network and same tokenizer throughout. Only the data and the objective change.</text></svg><div class="figcap">The post-training pipeline. The network and tokenizer stay the same. The data and the objective change at each stage.</div></div>

| Stage | Learns from | Objective | Teaches |
|---|---|---|---|
| **Pretraining** ([Transformer]({{ '/transformer/' | relative_url }})) | Web text, code | Predict the next token | Knowledge, language |
| **[SFT]({{ '/extras/sft/' | relative_url }})** (supervised fine-tuning) | Pairs of a prompt and an ideal answer | Predict the next token, on the answer only | Format, instruction following |
| **Preference tuning** | Pairs: a better and a worse answer | [RLHF]({{ '/extras/paper-gists/' | relative_url }}#ouyang2022) (reward model plus RL) or [DPO]({{ '/extras/paper-gists/' | relative_url }}#rafailov2023) (direct) | Helpfulness, tone, refusals |
| **[RLVR]({{ '/extras/paper-gists/' | relative_url }}#reasoning-models)** (RL with verifiable rewards) | Problems whose answers a program can check | Reinforcement learning against a verifier | Reasoning, math, code, tool use |

The usual order is SFT first, then preference tuning and/or RLVR. Recent surveys describe SFT followed by RL as the dominant recipe, often with an optional DPO stage in between. The exact mix varies between labs, and the details of frontier recipes are largely unpublished.

### Step 1: Supervised fine-tuning (SFT)

[SFT]({{ '/extras/sft/' | relative_url }}) is ordinary training ([Transformer]({{ '/transformer/' | relative_url }})) on a different dataset: conversations written to show the behavior you want. Each conversation becomes one token sequence, using a **chat template**. The role markers are special tokens ([Tokenization]({{ '/tokenization/' | relative_url }})). The names differ between models. These are generic:

```
<|system|>     You are a helpful assistant.
<|user|>       What is the capital of France?
<|assistant|>  The capital of France is Paris.<|end|>
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
               loss is computed only on these tokens
```

The prompt tokens go in, but they are **masked out of the loss**. The model is trained to produce the assistant's reply, including the end marker. That is how it learns when to stop.

Where the data comes from: human-written demonstrations, synthetic data, and answers [distilled]({{ '/extras/distillation/' | relative_url }}) from stronger models.

SFT's limit is that it is **imitation**. The model learns to sound like the examples. That is not the same as giving the answers people would prefer, so it can copy the form perfectly and still make mistakes. It also cannot exceed its demonstrators, because there is no signal for "better than the example".

### Step 2: Learning from preferences (RLHF)

"Write a good poem" has no single correct answer. But people can usually say which of two poems is better. **[Reinforcement learning from human feedback (RLHF)]({{ '/extras/paper-gists/' | relative_url }}#ouyang2022)** turns those comparisons into a training signal.

**Stage A: train a reward model.** For a prompt, sample several answers and have people pick the better one. Train a model to score answers so the chosen one scores higher. The standard loss, for one comparison:

```
loss = − ln σ( r_chosen − r_rejected )
```

where σ is the sigmoid function and *r* is the reward model's score. **Worked example.** The chosen answer scores 1.2 and the rejected one 0.4. The gap is 0.8, σ(0.8) = 0.690, and the loss is **0.371**. If the model had it backwards (1.2 for the rejected, 0.4 for the chosen), the gap would be −0.8 and the loss would be **1.171**. Getting the order wrong costs more than three times as much.

**Stage B: optimize the policy.** The language model, now called the **policy**, generates answers. The reward model scores them. A reinforcement-learning algorithm, historically **[PPO]({{ '/extras/paper-gists/' | relative_url }}#schulman2017)**, nudges the policy towards higher scores (the diagram below).

<div class="fig"><svg viewBox="0 0 780 290" role="img" aria-label="Reinforcement learning loop for language models: sample answers, score them, update the policy, with a KL leash to a frozen reference model"><defs><marker id="fp2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker><marker id="fp2r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head-acc"/></marker><marker id="fp2d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker></defs><rect x="10" y="50" width="110" height="56" rx="8" class="d-box"/><text x="65.0" y="83.0" text-anchor="middle" class="d-t">Prompt</text><rect x="170" y="50" width="150" height="56" rx="8" class="d-hi"/><text x="245.0" y="75.0" text-anchor="middle" class="d-t">Policy</text><text x="245.0" y="92.0" text-anchor="middle" class="d-ts">the model being tuned</text><rect x="370" y="50" width="130" height="56" rx="8" class="d-box"/><text x="435.0" y="75.0" text-anchor="middle" class="d-t">Answers</text><text x="435.0" y="92.0" text-anchor="middle" class="d-ts">several samples</text><rect x="550" y="50" width="210" height="56" rx="8" class="d-box"/><text x="655.0" y="75.0" text-anchor="middle" class="d-t">Score each answer</text><text x="655.0" y="92.0" text-anchor="middle" class="d-ts">reward model or verifier</text><line x1="122" y1="78" x2="168" y2="78" class="d-line" marker-end="url(#fp2a)"/><line x1="322" y1="78" x2="368" y2="78" class="d-line" marker-end="url(#fp2a)"/><line x1="502" y1="78" x2="548" y2="78" class="d-line" marker-end="url(#fp2a)"/><rect x="550" y="200" width="210" height="56" rx="8" class="d-box"/><text x="655.0" y="225.0" text-anchor="middle" class="d-t">Update the policy</text><text x="655.0" y="242.0" text-anchor="middle" class="d-ts">PPO or GRPO</text><line x1="655" y1="108" x2="655" y2="198" class="d-line" marker-end="url(#fp2a)"/><path d="M548 214 H250 V108" class="d-acc" marker-end="url(#fp2r)"/><text x="400" y="206" text-anchor="middle" class="d-ts">better policy</text><rect x="10" y="215" width="150" height="56" rx="8" class="d-box"/><text x="85.0" y="240.0" text-anchor="middle" class="d-t">Reference model</text><text x="85.0" y="257.0" text-anchor="middle" class="d-ts">frozen copy of SFT</text><path d="M162 243 H546" class="d-dashl" fill="none" marker-end="url(#fp2d)"/><text x="354" y="262" text-anchor="middle" class="d-ts">KL leash: do not drift far from the reference</text></svg><div class="figcap">The feedback loop behind RLHF and RLVR. They differ in how answers are scored. The reference model keeps the policy from drifting too far.</div></div>

**[The KL leash]({{ '/extras/paper-gists/' | relative_url }}#schulman2017).** A reward model is only a proxy for what people want. Optimize hard against it and the policy finds its quirks. So the objective subtracts a penalty for drifting from the **reference model**, the frozen SFT model:

```
objective = reward − β × KL(policy ‖ reference)
```

[KL divergence]({{ '/extras/paper-gists/' | relative_url }}#schulman2017) measures how far the policy's token probabilities have moved. **Worked example** with β = 0.1:

```
modest change:   reward 2.0, KL  5   ->  2.0 − 0.1 ×  5 = 1.5
drifts far:      reward 3.0, KL 30   ->  3.0 − 0.1 × 30 = 0.0
```

The second policy finds a higher raw reward, but the leash wipes out the gain: its objective falls to zero, below the modest policy's 1.5.

**The cost.** PPO-based RLHF is heavy. It holds four models in memory at once: the policy, the reference, the reward model and a value model. It also needs fresh samples from the policy at every step.

**What InstructGPT found.** Beyond the headline result above, hallucination on its closed-domain tasks fell from 41% to 21%. It also found an **[alignment tax]({{ '/extras/paper-gists/' | relative_url }}#ouyang2022)**: performance dropped on some academic benchmarks. The fix was to mix a little of the original pretraining data back into the RL stage.

**Whose preferences?** The result reflects the choices of the people who wrote the instructions and did the ranking. The InstructGPT authors say plainly that it aligns the model to a specific group of labelers and researchers, not to everyone.

### Skipping the reinforcement learning: DPO

**[Direct preference optimization (DPO)]({{ '/extras/paper-gists/' | relative_url }}#rafailov2023)** gets much of RLHF's effect without a reward model or an RL loop. Train directly on the comparison pairs. For each pair, compare how much the policy has *raised* the probability of the chosen answer relative to the frozen reference, against how much it has raised the rejected one:

```
gap  = [ ln π(chosen) − ln π_ref(chosen) ]  −  [ ln π(rejected) − ln π_ref(rejected) ]
loss = − ln σ( β × gap )
```

**Worked example.** β = 0.1. At the start, the policy equals the reference, so the gap is 0 and the loss is ln 2.

| Training progress | Gap | β × gap | Loss |
|---|---|---|---|
| Start | 0 | 0 | 0.693 |
| Early | 2 | 0.2 | 0.598 |
| Later | 10 | 1.0 | 0.313 |
| Well trained | 20 | 2.0 | 0.127 |

Training drives the gap up. The policy makes chosen answers relatively more likely and rejected ones less likely, measured against the reference.

In practice DPO is close to SFT in cost: forward passes on the chosen and rejected answers, plus a frozen reference. The trade-off is that it learns from a fixed set of pairs, while online RL keeps generating fresh answers from the current policy.

### Feedback from AI and from rules

Human comparisons are slow and expensive. **[RLAIF]({{ '/extras/paper-gists/' | relative_url }}#bai2022)** replaces some of them with AI judgments.

**[Constitutional AI]({{ '/extras/paper-gists/' | relative_url }}#bai2022)** (Anthropic, 2022) is the best-known version. It has two phases:

1. **Critique and revise.** The model drafts an answer, critiques it against a written principle, and rewrites it. Fine-tune on the revised answers.
2. **AI preferences.** The model compares pairs of answers against the principles. Those AI-made labels train a preference model, which then drives the RL stage.

The only human input for *harmlessness* was a short list of natural-language principles. Note the scope: human labels for *helpfulness* remained. The appeal is that the target becomes explicit, readable and editable, instead of buried in thousands of individual ratings.

### Reinforcement learning with verifiable rewards (RLVR)

A reward model is a proxy and can be gamed. Some tasks need no proxy. If the answer can be **checked by a program**, the reward is exact:

* a math problem with a known final answer
* code that must pass unit tests
* a puzzle with a checkable solution, or an output format that can be validated

**[RLVR]({{ '/extras/paper-gists/' | relative_url }}#reasoning-models)** trains with rewards from such a verifier. Compared with RLHF, it is cheaper (no human raters, no reward model), fully objective, and easy to scale.

**[GRPO]({{ '/extras/paper-gists/' | relative_url }}#shao2024)** (group relative policy optimization) is the algorithm most associated with it. For each prompt:

1. Sample a group of *G* answers.
2. Score each with the verifier.
3. Compute each answer's **advantage**: how much better than the group average it was, in units of the group's spread.

```
advantage_i = ( reward_i − group mean ) / group std
```

4. Make tokens from positive-advantage answers more likely, and tokens from negative-advantage answers less likely. A clipping rule and a KL term keep the steps small and the policy near the reference.

The group average plays the role of a baseline, so GRPO needs **no separate value model**. That removes one of PPO's four big models.

<div class="fig"><svg viewBox="0 0 830 262" role="img" aria-label="Rewards and group-relative advantages for four sampled answers"><text x="10" y="22" text-anchor="start" class="d-h">One prompt, four sampled answers. Only the first is correct.</text><text x="200" y="42" text-anchor="middle" class="d-t">Reward (1 = correct)</text><line x1="40" y1="150" x2="370" y2="150" class="d-axis"/><rect x="65" y="70" width="50" height="80" rx="4" class="d-bar"/><text x="90.0" y="62" text-anchor="middle" class="d-t">1</text><text x="90.0" y="216" text-anchor="middle" class="d-ts">answer 1</text><text x="170.0" y="142" text-anchor="middle" class="d-t">0</text><text x="170.0" y="216" text-anchor="middle" class="d-ts">answer 2</text><text x="250.0" y="142" text-anchor="middle" class="d-t">0</text><text x="250.0" y="216" text-anchor="middle" class="d-ts">answer 3</text><text x="330.0" y="142" text-anchor="middle" class="d-t">0</text><text x="330.0" y="216" text-anchor="middle" class="d-ts">answer 4</text><text x="620" y="42" text-anchor="middle" class="d-t">Advantage = (reward − group mean) / group std</text><line x1="440" y1="150" x2="800" y2="150" class="d-axis"/><rect x="470" y="70.3" width="50" height="79.7" rx="4" class="d-bar"/><text x="495.0" y="62.32566285183164" text-anchor="middle" class="d-t">+1.73</text><text x="495.0" y="216" text-anchor="middle" class="d-ts">answer 1</text><rect x="550" y="150" width="50" height="26.6" rx="4" class="d-seg2"/><text x="575.0" y="192.55811238272278" text-anchor="middle" class="d-t">−0.58</text><text x="575.0" y="216" text-anchor="middle" class="d-ts">answer 2</text><rect x="630" y="150" width="50" height="26.6" rx="4" class="d-seg2"/><text x="655.0" y="192.55811238272278" text-anchor="middle" class="d-t">−0.58</text><text x="655.0" y="216" text-anchor="middle" class="d-ts">answer 3</text><rect x="710" y="150" width="50" height="26.6" rx="4" class="d-seg2"/><text x="735.0" y="192.55811238272278" text-anchor="middle" class="d-t">−0.58</text><text x="735.0" y="216" text-anchor="middle" class="d-ts">answer 4</text><text x="620" y="244" text-anchor="middle" class="d-ts">Above the group average: make it more likely. Below: less likely.</text></svg><div class="figcap">Group-relative advantages. Each answer is judged against the other answers to the same prompt.</div></div>

**Worked examples** with *G* = 4:

| Rewards | Mean | Std | Advantages |
|---|---|---|---|
| 1, 0, 0, 0 | 0.25 | 0.43 | +1.73, −0.58, −0.58, −0.58 |
| 1, 0, 0, 1 | 0.50 | 0.50 | +1, −1, −1, +1 |
| 0, 0, 0, 0 | 0 | 0 | 0, 0, 0, 0 |

Notice three things. A rare success gets a large boost. A wrong answer is penalized relative to the group, even though its raw reward is not negative. And when **all answers get the same reward**, every advantage is zero and there is no learning signal. Problems that are too easy or too hard waste compute, so choosing prompts of the right difficulty matters.

**What happened when this was scaled.** [DeepSeek-R1-Zero]({{ '/extras/paper-gists/' | relative_url }}#reasoning-models) applied [GRPO]({{ '/extras/paper-gists/' | relative_url }}#shao2024) to a base model with only rule-based rewards, for answer accuracy and for output format. Its performance on a hard math contest, AIME 2024, was reported to rise from 15.6% to 71.0%. Along the way, outputs grew longer and began to show self-checking and revising of earlier steps.

A careful follow-up adds two cautions. Many base models already show some of these "[aha moment]({{ '/extras/paper-gists/' | relative_url }}#liu2025r1)" behaviors before any RL, which suggests RL may be amplifying what pretraining put there. And plain GRPO has a bias that favors longer wrong answers, which later variants correct.

### Reasoning models and thinking time

Training with verifiable rewards teaches a model that writing out intermediate steps before the final answer pays off. The result is a [**reasoning model**]({{ '/extras/paper-gists/' | relative_url }}#reasoning-models): before answering, it produces a long chain of thought. Accuracy on hard problems can rise with the amount of thinking, which is called **test-time compute**.

The cost is tokens. **Worked example.** A direct answer is 200 tokens. A reasoning model spends 5,000 tokens thinking and answering.

```
tokens:       5,000 / 200 = 25 times as many
time at the Ops ceiling of ~140 tokens per second:
              200 tokens -> 1.4 s     5,000 tokens -> 35 s
```

Every one of those tokens is billed, occupies the context window and the KV cache ([Transformer]({{ '/transformer/' | relative_url }})), and takes time. So thinking effort becomes a knob, and a cost, in the [Ops]({{ '/ops-landscape/' | relative_url }}) and [Agents]({{ '/agents/' | relative_url }}) topics that follow.

### Cheap fine-tuning: LoRA

Fine-tuning every weight is expensive. Training needs memory for gradients and optimizer state on every parameter, which together take several times the memory of the weights alone.

**[LoRA]({{ '/extras/paper-gists/' | relative_url }}#hu2021lora)** (low-rank adaptation) freezes the original matrix **W** and learns a small correction beside it. The correction is the product of two thin matrices, **B** and **A**, with a small **rank** *r*:

<div class="fig"><svg viewBox="0 0 760 270" role="img" aria-label="LoRA: a frozen weight matrix plus a small trainable low-rank path"><defs><marker id="fp4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker></defs><rect x="10" y="100" width="70" height="50" rx="8" class="d-box"/><text x="45.0" y="122.0" text-anchor="middle" class="d-t">x</text><text x="45.0" y="139.0" text-anchor="middle" class="d-ts">input</text><rect x="150" y="30" width="270" height="72" rx="8" class="d-box"/><text x="285.0" y="63.0" text-anchor="middle" class="d-t">W (frozen)</text><text x="285.0" y="80.0" text-anchor="middle" class="d-ts">d × d = 16,777,216 numbers</text><rect x="150" y="176" width="115" height="56" rx="8" class="d-hi"/><text x="207.5" y="201.0" text-anchor="middle" class="d-t">A</text><text x="207.5" y="218.0" text-anchor="middle" class="d-ts">r × d = 8 × 4096</text><rect x="305" y="176" width="115" height="56" rx="8" class="d-hi"/><text x="362.5" y="201.0" text-anchor="middle" class="d-t">B</text><text x="362.5" y="218.0" text-anchor="middle" class="d-ts">d × r = 4096 × 8</text><line x1="82" y1="118" x2="148" y2="70" class="d-line" marker-end="url(#fp4a)"/><line x1="82" y1="134" x2="148" y2="198" class="d-line" marker-end="url(#fp4a)"/><line x1="267" y1="204" x2="303" y2="204" class="d-line" marker-end="url(#fp4a)"/><circle cx="510" cy="125" r="18" class="d-box"/><text x="510" y="130" text-anchor="middle" class="d-t">+</text><line x1="422" y1="68" x2="494" y2="115" class="d-line" marker-end="url(#fp4a)"/><line x1="422" y1="204" x2="494" y2="136" class="d-line" marker-end="url(#fp4a)"/><line x1="530" y1="125" x2="598" y2="125" class="d-line" marker-end="url(#fp4a)"/><rect x="600" y="100" width="100" height="50" rx="8" class="d-box"/><text x="650.0" y="122.0" text-anchor="middle" class="d-t">output</text><text x="650.0" y="139.0" text-anchor="middle" class="d-ts">W·x + B·A·x</text><text x="235" y="256" text-anchor="middle" class="d-ts">trained: 65,536 numbers, 256 times fewer than W</text></svg><div class="figcap">LoRA. The big matrix stays frozen. Only a small low-rank side path is trained.</div></div>

**Worked example.** One 4,096 × 4,096 weight matrix has 16,777,216 numbers. With *r* = 8:

```
A: 8 × 4,096 = 32,768      B: 4,096 × 8 = 32,768      together: 65,536
65,536 / 16,777,216 = 1/256  (about 0.4% of the matrix)
```

Apply it to two matrices (the attention queries and values) in each of 32 layers, and the whole adapter is 2 × 65,536 × 32 = **4,194,304** numbers, about 0.06% of a 7-billion-parameter model.

Adapters are small files. One frozen base model can serve many customizations by swapping adapters, and an adapter can be trained with SFT, DPO or RL.

### When post-training goes wrong

| Problem | What happens | Typical defense |
|---|---|---|
| **Reward hacking** | The policy exploits quirks of the proxy. The score keeps rising while real quality falls. This is Goodhart's law — when a measure becomes a target, it stops being a good measure | The KL leash, more varied reward data, held-out evaluations, stopping early |
| **Length bias** | Reward models tend to score longer answers higher, so models grow verbose | Length-controlled evaluation, length penalties |
| **Sycophancy** | Agreeing with the user earns higher ratings than correcting them | Preference data that rewards honest disagreement, targeted tests |
| **Alignment tax** | Fine-tuning degrades some earlier skills | Mix in pretraining data, small updates, LoRA |
| **Gaming the verifier** | Code that special-cases the visible tests, or format tricks | Hidden tests, several verifiers, audits of samples |
| **Narrower outputs** | RL tends to reduce diversity | KL regularization, varied prompts |

The KL leash helps, and it is not a complete fix. Theoretical work shows that when a reward model's errors are heavy-tailed, KL regularization alone may fail to prevent a policy from collecting high reward without real gains.

<details markdown="block">
<summary>Connecting the dots</summary>

| Direction | Topic | Link |
|---|---|---|
| ← | [Tokenization]({{ '/tokenization/' | relative_url }}) | Chat templates and role markers are special tokens. The tokenizer stays frozen while the model learns to follow them |
| ← | [The Transformer]({{ '/transformer/' | relative_url }}) | The same network and the same next-token machinery. SFT is the pretraining loss on different data. The generation loop produces the answers that RL scores. The reference model supplies the KL term |
| → | [Agents]({{ '/agents/' | relative_url }}) | Following tool schemas, calling tools, knowing when to stop and thinking before acting are trained behaviors. Tasks with checkable outcomes, such as passing tests, suit RLVR |
| → | [Ops]({{ '/ops-landscape/' | relative_url }}) | Reasoning multiplies tokens and latency. LoRA adapters belong in the release bundle. A provider's post-training update can change behavior, which is why versions are pinned. LLM judges inherit the biases above |
| → | [Self-Check Exercises]({{ '/exercises/' | relative_url }}) | Questions that cut across the whole guide |

</details>

### Try it, then check yourself

```python
import math
import numpy as np

sigmoid = lambda x: 1 / (1 + math.exp(-x))

# 1. Reward model loss on one comparison
r_chosen, r_rejected = 1.2, 0.4
print(round(-math.log(sigmoid(r_chosen - r_rejected)), 3))   # 0.371
print(round(-math.log(sigmoid(r_rejected - r_chosen)), 3))   # 1.171 (order reversed)

# 2. DPO loss as the policy moves away from the reference
beta = 0.1
for gap in (0, 2, 10, 20):
    print(gap, round(-math.log(sigmoid(beta * gap)), 3))

# 3. GRPO advantages for one prompt
def advantages(rewards):
    r = np.array(rewards, dtype=float)
    std = r.std()
    return (r - r.mean()) / std if std > 0 else np.zeros_like(r)

print(advantages([1, 0, 0, 0]).round(2))
print(advantages([1, 0, 0, 1]).round(2))
print(advantages([0, 0, 0, 0]).round(2))

# 4. LoRA size
d, r, layers = 4096, 8, 32
print(2 * d * r, d * d, 2 * 2 * d * r * layers)

# 5. Thinking costs tokens (decode ceiling: 14 GB of weights at 2 TB/s)
tokens_per_second = 2000 / 14
print(round(200 / tokens_per_second, 1), round(5000 / tokens_per_second, 1))
```

Then answer without looking back:

* SFT teaches the model to imitate examples. What does preference tuning add that imitation cannot?
* Compute the reward-model loss for *r*_chosen = 2.0 and *r*_rejected = −1.0.
* Why does the RLHF objective subtract a KL term? What could go wrong without it?
* Which models must be held in memory for PPO-based RLHF, and which for DPO?
* Rewards for four answers are 1, 1, 1, 0. Compute the advantages. Why is there no learning signal when all four are correct?
* Why can RLVR train on math and code, but not directly on "write a kind letter"?
* A reasoning model writes 8,000 tokens of thinking at 140 tokens per second. How long does that take at best, and what does it do to cost?
* How many trainable numbers does LoRA add to a 4,096 × 4,096 matrix at rank 16?

### Sources

* Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (PPO, 2017) [In short →]({{ '/extras/paper-gists/' | relative_url }}#schulman2017)
* Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (InstructGPT, 2022) [In short →]({{ '/extras/paper-gists/' | relative_url }}#ouyang2022)
* Rafailov et al., [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) (2023) [In short →]({{ '/extras/paper-gists/' | relative_url }}#rafailov2023)
* Bai et al., [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073) (2022) [In short →]({{ '/extras/paper-gists/' | relative_url }}#bai2022)
* DeepSeek-AI, [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948) (2025) [In short →]({{ '/extras/paper-gists/' | relative_url }}#reasoning-models)
* Shao et al., [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) (GRPO, 2024) [In short →]({{ '/extras/paper-gists/' | relative_url }}#shao2024)
* Liu et al., [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783) (2025) [In short →]({{ '/extras/paper-gists/' | relative_url }}#liu2025r1)
* Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (2021) [In short →]({{ '/extras/paper-gists/' | relative_url }}#hu2021lora)
* Lambert, [Reinforcement Learning from Human Feedback](https://arxiv.org/abs/2504.12501) (a book-length overview, 2025) [In short →]({{ '/extras/paper-gists/' | relative_url }}#lambert2025)

---
