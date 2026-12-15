---
layout: extra
title: "SFT Primer: What It Is, How It Works, and Whether It Is the Same as Instruction Tuning"
order: 18
description: "Supervised fine-tuning: what it is and how it relates to instruction tuning."
---

# SFT Primer: What It Is, How It Works, and Whether It Is the Same as Instruction Tuning

## The Short Answer

SFT and instruction tuning are, in most modern usage, the same thing. The survey on the topic states it explicitly: "supervised fine-tuning (SFT) and instruction tuning (IT) are used interchangeably." A Princeton tutorial likewise lists them as synonyms: "Supervised fine-tuning (SFT) — aka. Instruction fine-tuning."

The subtle distinction, when one exists: SFT is the method (supervised learning on input-output pairs), and instruction tuning is the purpose (making the model follow instructions). SFT can be done on non-instruction data (e.g., domain-specific QA), and instruction tuning can use methods other than SFT (e.g., RLHF). In practice, when an LLM team says "SFT," they almost always mean instruction tuning.

## Part 1: What SFT Actually Is

### The definition

SFT is continuing training of a pretrained model on curated (prompt, response) pairs, using standard next-token prediction. The model sees a prompt, predicts the response token by token, and its weights are adjusted to minimize the difference between its predictions and the target response.

The learning objective is the same cross-entropy loss used in pretraining:

$$
L_{\mathrm{SFT}}
= -\sum_t \log \pi_\theta\!\left(y_t \mid x, y_{\lt t}\right)
$$

where $$x$$ is the prompt, $$y$$ is the target response, and $$y_{\lt t}$$ is the prefix of the response before position $$t$$. Nothing exotic: supervised learning applied to sequences.

The form is identical to pretraining; what differs is the data distribution and, often, a mask. When the prompt is long and only the answer is worth learning, the sum is restricted to response tokens:

$$
L_{\mathrm{SFT}}
= -\sum_{t \in \text{response}} \log \pi_\theta\!\left(y_t \mid x, y_{\lt t}\right)
$$

Recent research suggests optimizing over both prompt and response tokens can be superior, so the masking choice is a design decision, not a fixed rule.

### Why it is needed: the base model problem

A pretrained LLM is a completion engine, not an assistant. Given a prompt, it predicts the token most likely to come next in the training distribution. That distribution is dominated by documents, web pages, and code, not by "helpful answers to user questions."

The classic demonstration from the ICML tutorial:

> **Prompt:** "Explain the moon landing to a 6-year-old"
>
> **Base model output:** "Explain the theory of gravity to a 6-year-old. Explain the theory of relativity to a 6-year-old…" (it continues the pattern of a list of prompts rather than answering)

The base model has the knowledge (it knows about the moon landing). It lacks the format of instruction-following. SFT teaches that format.

### The mechanism: what actually changes

SFT is imitation. The model learns to replicate the style, structure, and tone of the demonstrations. It does not learn new facts; it learns how to present what it already knows.

OpenAI's guidance is blunt about this: SFT is good for emphasizing existing knowledge, customizing response structure and tone, and teaching complex instructions. It is not good for adding entirely new knowledge (RAG is the tool for that).

The training data is typically 1 billion tokens or fewer, roughly 10,000 to 100,000 examples, compared with trillions of tokens for pretraining. The data must be diverse and high quality, because the model copies what it sees.

## Part 2: Examples

### Example 1: the before and after

A concrete demonstration from Microsoft's Azure Databricks tutorial fine-tunes Qwen3.5-0.8B-Base on an instruction dataset and compares outputs.

- **Before SFT (base model):** given a question, the base model may produce a completion that is statistically plausible but not a direct answer. It might continue the question, generate a list of related questions, or drift into a different format.
- **After SFT:** the model produces a response in the instruction-following style of the training data: direct, formatted, and aligned with the expected answer structure. The tutorial points to "improved formatting and instruction-following style that reflects the training data distribution."

The change is stylistic and structural, not a change in the model's underlying knowledge.

### Example 2: what the training data looks like

A standard SFT example from the TRL documentation:

```python
# Each example is a messages list with user and assistant turns
{
  "messages": [
    {"role": "user", "content": "Calculate 1+1-1"},
    {"role": "assistant", "content": "1"}
  ]
}
```

The model is trained to predict the assistant's tokens given the user's prompt. Loss is computed on the response tokens, and optionally on the prompt tokens as well.

### Example 3: the failure mode

SFT's fundamental limitation, stated plainly in the research literature: it only captures surface-level patterns and styles rather than genuinely comprehending the task. It is purely imitative, and it cannot express preferences between two different responses to the same prompt.

This is the distribution shift problem, analogous to behavior cloning in RL. The model learns to imitate expert demonstrations, but when it makes a mistake at inference time, it has no mechanism to recover, because it never saw mistakes during training. Each error moves the model into a context it was never trained on, and errors compound. The root is teacher forcing: during training every prediction is conditioned on the true prefix, while at inference the prefix is the model's own output.

## Part 3: SFT vs. Instruction Tuning

### Where they are the same

| Aspect | SFT | Instruction Tuning |
|---|---|---|
| Data | (prompt, response) pairs | (instruction, output) pairs |
| Objective | Next-token prediction / cross-entropy | Next-token prediction / cross-entropy |
| Mechanism | Imitation of demonstrations | Imitation of demonstrations |
| Goal | Adapt model to target behavior | Make model follow instructions |

The data is structurally identical. The training loop is identical. The goal overlaps almost completely.

### Where a distinction can exist

**SFT as a broader method.** SFT can be done on data that is not instruction-following: domain-specific question-answer pairs, classification data, or summarization pairs. The "instruction" component is absent; it is just supervised learning on sequences.

**Instruction tuning as a specific application.** Instruction tuning is SFT where the prompts are instructions (natural-language task descriptions) and the responses are desired outputs that follow those instructions. Dataset construction is the distinguishing feature: instructions must cover diverse tasks, formats, and behaviors.

### The hierarchy

```text
SFT (method: supervised learning on sequences)
 ├── Instruction tuning (SFT on instruction-response pairs)
 ├── Domain adaptation (SFT on domain QA pairs)
 ├── Summarization fine-tuning (SFT on document-summary pairs)
 └── Classification fine-tuning (SFT on input-label pairs)
```

### Why the confusion exists

The term "instruction tuning" was popularized by the FLAN and InstructGPT papers, which used SFT specifically on instruction data. Because that became the dominant use case for SFT on LLMs, the terms collapsed into synonyms, and the survey authors acknowledge this directly.

The practical rule: in a 2026 LLM context, "SFT" means instruction tuning, and "instruction tuning" means SFT on instruction data. The terms are treated as the same unless the context specifically distinguishes them.

## Part 4: SFT in the Modern Pipeline

### Where it sits

The standard post-training pipeline is:

```text
Pretrained Base Model
        │
        ▼
SFT / Instruction Tuning   ← the stage this document covers
        │
        ▼
Preference Optimization (DPO, RLHF, GRPO, etc.)
        │
        ▼
Aligned Model
```

The three stages differ mainly in data and signal:

| Stage | Data | Training signal | What it primarily changes |
|---|---|---|---|
| Pretraining | Trillions of unlabeled tokens | Next-token cross-entropy | Knowledge and broad capability |
| SFT | 10k–100k demonstrations | Next-token cross-entropy on (prompt, response) | Format, tone, instruction-following |
| Preference optimization | Pairwise preferences | Preference or reward objective | Which of several plausible behaviors is preferred |

OpenAI's recommended workflow is explicit: SFT first, then DPO. The reasoning is that SFT establishes a "robust initial policy" in which the model already prefers correct responses. DPO then only needs to refine "subtle nuances," which reduces the magnitude of weight updates and stabilizes training.

### What SFT does not do

- **It does not add knowledge.** The model's factual knowledge comes from pretraining; SFT shapes how that knowledge is expressed.
- **It does not teach complex reasoning.** SFT can teach the format of chain-of-thought (the model learns to produce reasoning traces), but it struggles with novel problem structures absent from the demonstrations.
- **It does not handle subjective quality well.** Where "better" is a matter of preference rather than correctness, preference optimization is needed, not SFT.
- **It does not fix hallucination.** SFT imitates demonstrations; if the demonstrations contain confident falsehoods, the model learns to produce them.

### The general capability trade-off

A common belief is that SFT on a domain-specific dataset degrades general capabilities. Research at ICLR 2025 revisits this and finds it is not inevitable.

The key finding: using a smaller learning rate substantially mitigates general performance degradation while preserving target-domain performance. The theoretical explanation is that smaller learning rates keep the model in a flatter region of the loss landscape, preserving adaptability.

For cases where a smaller learning rate is not enough, the paper proposes Token-Adaptive Loss Reweighting (TALR) and evaluates L2 regularization, LoRA, and model averaging as alternatives. TALR consistently outperforms the baselines in balancing domain-specific gains and general capabilities.

The paper's practical guideline: use a small learning rate for a favorable trade-off, and adopt TALR when a stronger balance is needed.

### The pretraining interaction

A 2026 ICLR paper finds that pretraining without learning rate decay (Warmup-Stable-Only, WSO) produces models that are better after SFT than models pretrained with decay-based schedulers, even though the decay-based models have better pretraining loss.

The mechanism: decay-based schedulers lead the model into sharper minima during pretraining, which limits downstream adaptability. WSO preserves flatter minima, which support better SFT performance. The implication is that optimizing pretraining metrics can compromise downstream fine-tuning.

## Part 5: The One-Paragraph Summary

SFT is supervised learning on (prompt, response) pairs using next-token prediction. It teaches a pretrained model to imitate desired behavior, typically instruction-following, by adjusting weights to minimize cross-entropy against demonstrations. In modern LLM usage it is synonymous with instruction tuning: the method is SFT, the purpose is instruction-following, and the terms have collapsed. SFT is good for format, tone, and teaching complex instructions; it is bad for adding new knowledge (RAG) or teaching novel reasoning (RL). It is the first stage of post-training, followed by preference optimization (DPO/RLHF). Its limitations are structural: it is purely imitative, cannot express preferences, and suffers from distribution shift. Recent research shows that general-capability degradation from domain SFT can be mitigated with smaller learning rates or TALR, and that pretraining without LR decay produces models that are better after SFT despite worse pretraining loss. The practical rule: in 2026, "SFT" on an LLM means instruction tuning, and the terms are treated as the same thing.
