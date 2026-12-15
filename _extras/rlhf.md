---
layout: extra
title: "RLHF: From Reinforcement Learning to Human-Aligned Models"
order: 19
description: "Aligning models to human preferences with reinforcement learning."
---

# RLHF: From Reinforcement Learning to Human-Aligned Models

## The Core Answer

RLHF is reinforcement learning applied to language generation, where the reward signal comes from human preferences rather than a hand-coded rule. The LLM is treated as a policy that takes actions (generates tokens) in an environment (the conversation context), and RL adjusts that policy to maximize a learned reward model that predicts what humans would prefer.

The reason it exists: pretraining minimizes next-token prediction error, which optimizes statistical plausibility but not helpfulness, truthfulness, or safety. RLHF bridges that gap by directly optimizing for human judgment.

## Part 1: Reinforcement Learning in 60 Seconds

### The MDP

RL formalizes sequential decision-making as a Markov Decision Process, a tuple $$(S, A, P, R, \gamma)$$ of states, actions, transitions, rewards, and a discount factor. The RLHF instantiation is:

| Component | In RL | In RLHF (LLM) |
|---|---|---|
| State $$s$$ | Where the agent is | The prompt plus the tokens generated so far |
| Action $$a$$ | What the agent does | The next token (or the full response) |
| Reward $$r$$ | Immediate feedback | The reward model's score for the response |
| Policy $$\pi$$ | Strategy: state → action | The LLM itself: context → next-token distribution |
| Transition $$P$$ | What happens next | The environment appends the token and returns the new context |

The goal is to find a policy $$\pi$$ that maximizes expected cumulative reward, the return:

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_t \gamma^t r_t\right]
$$

Two formulations appear in practice. If each token is an action, the horizon is the response length. If the whole response is one action and the reward arrives once at the end, the problem is a contextual bandit, a one-step MDP. The bandit view is why response-level reward models fit naturally: the reward depends on the complete answer.

### The key difference from supervised learning

Supervised learning (SFT) minimizes cross-entropy against demonstrations. It imitates. RL maximizes a reward signal. It explores. The survey puts it precisely: supervised learning "does not directly optimize these holistic response-level criteria unless they are sufficiently represented in the supervised data." RL allows qualities such as "helpful" or "harmless" to be encoded through reward models, preference comparisons, or verifiable outcomes.

The distinction matters because a demonstration shows one good answer, while a preference says only that one answer is better than another. Preferences are cheaper to collect and can express judgments that no single demonstration captures.

### Why RL is hard for language

Standard RL assumes actions can be sampled and rewards observed. For LLMs:

- The action space is the entire vocabulary (50k+ tokens) at every step.
- The reward is often delayed: whether a full response is good is known only after generating all of it.
- The environment is non-stationary: the "state" includes the model's own previous outputs.
- Credit assignment is diffuse: one scalar reward for a long response must be attributed back to many token decisions.
- Policy-gradient estimates are high-variance, which is why baselines and critics matter.

This is why RLHF needs careful engineering, and why methods like PPO and GRPO exist.

## Part 2: The RLHF Pipeline

RLHF is "the de facto standard implementation for aligning LLMs with human preferences." It has three stages.

### Stage 1: Supervised Fine-Tuning (SFT)

**What it does:** fine-tune the pretrained model on high-quality human demonstrations (instruction → good response pairs).

**Why it is needed:** the pretrained model is a completion engine, not an instruction follower. It might generate more prompts instead of answering. The classic failure, from the ICML tutorial:

| Model | Response to "Explain the moon landing to a 6-year-old" |
|---|---|
| GPT-3 | "Explain the theory of gravity to a 6-year-old. Explain the theory of relativity to a 6-year-old…" (ignores the instruction, generates more prompts) |
| InstructGPT | "People went to the Moon on a giant rocket. They walked around, took pictures…" (follows the instruction, age-appropriate) |

SFT gives the model the format of instruction-following. It produces the initial policy $$\pi_{\mathrm{SFT}}$$.

**Limitation:** SFT only imitates. It cannot learn from comparisons ("A is better than B"), only from absolute demonstrations, and demonstrations are expensive.

### Stage 2: Reward Modeling

**What it does:** train a separate model $$R_\phi(x, y)$$ that takes a prompt $$x$$ and a response $$y$$ and outputs a scalar score predicting how much humans would prefer that response.

**How it is trained:** humans are shown two responses to the same prompt and asked which is better. The reward model learns to assign higher scores to the preferred response. The preference probability is modeled with the Bradley-Terry model:

$$
P(\sigma_1 \succ \sigma_2)
= \frac{\exp\left(R(\sigma_1)\right)}
       {\exp\left(R(\sigma_1)\right) + \exp\left(R(\sigma_2)\right)}
= \sigma\!\left(R(\sigma_1) - R(\sigma_2)\right)
$$

where the last $$\sigma$$ is the logistic function. Equivalently, with winner $$y_w$$ and loser $$y_l$$ for prompt $$x$$, the reward model is trained by minimizing:

$$
\mathcal{L}_{\mathrm{RM}}(\phi)
= -\mathbb{E}_{(x,\, y_w,\, y_l)}
  \left[\log \sigma\!\left(R_\phi(x, y_w) - R_\phi(x, y_l)\right)\right]
$$

Only score differences matter, so the reward is defined up to an additive constant per prompt.

**Why not use human labels directly?** A differentiable signal is needed to train the LLM. The reward model is a differentiable proxy for human judgment. Once trained, it can score millions of responses cheaply.

**The critical risk:** the reward model is an approximation of human preferences. It has imperfections, and the LLM will learn to exploit them. This is reward hacking.

### Stage 3: RL Fine-Tuning

**What it does:** optimize the LLM policy $$\pi$$ to maximize the reward model's score while staying close to the SFT policy.

The RLHF objective:

$$
\max_{\pi}\;
\mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi(\cdot \mid x)}
\left[
R_\phi(x, y)
- \beta \cdot D_{\mathrm{KL}}\!\left[\pi(y \mid x) \,\|\, \pi_{\mathrm{SFT}}(y \mid x)\right]
\right]
$$

Two terms:

- $$R_\phi(x, y)$$: maximize the learned reward (be helpful, harmless, etc.).
- $$-\beta \cdot D_{\mathrm{KL}}$$: penalize divergence from the SFT policy (do not drift too far, do not degenerate).

**Why the KL penalty?** Without it, the policy will find adversarial responses that score high on the reward model but are nonsensical or harmful. The KL term keeps the model anchored to sensible language and to the region where the reward model's training data lived, so its scores remain meaningful. It is regularization against reward hacking.

**The algorithm: PPO (Proximal Policy Optimization).** PPO is the standard RL algorithm for this stage. Its key idea is to prevent the policy from changing too much in one update, using a clipped objective:

$$
L_{\text{clip}}(\theta)
= \mathbb{E}\left[
\min\left(
\text{ratio}_t(\theta)\,\hat{A}_t,\;
\text{clip}\left(\text{ratio}_t(\theta), 1-\epsilon, 1+\epsilon\right)\hat{A}_t
\right)
\right]
$$

where $$\text{ratio}_t(\theta) = \pi_\theta(a_t \mid s_t) / \pi_{\text{old}}(a_t \mid s_t)$$ and $$\hat{A}_t$$ is the advantage (how much better the action was than expected). The clipping removes the incentive to push the new policy far from the old one.

**The cost:** PPO needs a critic (value function) to estimate advantages. That is a second model of comparable size to the policy, which makes memory and compute heavy.

## Part 3: The Alternatives

### DPO (Direct Preference Optimization)

**The insight:** a separate reward model and RL loop are not necessary. The RLHF objective has a closed-form solution that can be optimized directly on preference pairs.

The KL-regularized objective is optimized by a policy of the form

$$
\pi^*(y \mid x) = \frac{1}{Z(x)}\,\pi_{\mathrm{SFT}}(y \mid x)
                  \exp\!\left(\frac{1}{\beta} R(x, y)\right)
$$

which can be rearranged to express the reward in terms of the optimal policy:

$$
R(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\mathrm{SFT}}(y \mid x)}
          + \beta \log Z(x)
$$

Substituting this into the Bradley-Terry model cancels the partition function $$Z(x)$$, leaving a preference probability that depends only on the policy:

$$
P(y_w \succ y_l \mid x)
= \sigma\!\left(
  \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)}
  - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}
\right)
$$

The DPO loss is the negative log of that probability:

$$
\mathcal{L}_{\mathrm{DPO}}(\theta)
= -\mathbb{E}_{(x,\, y_w,\, y_l)}
\left[
\log \sigma\!\left(
  \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)}
  - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}
\right)
\right]
$$

**What it does:** DPO trains the policy directly on "preferred vs. dispreferred" pairs, with a loss that implicitly encodes the reward. It is simpler, more stable, and requires no reward model, no sampling loop, and no critic.

**The evidence:** an empirical comparison on GPT-2 reports DPO achieving 71% reward accuracy with a reward margin of 0.640 without a reward model, reproducible on a 6GB consumer GPU. The survey notes DPO can "match or exceed the performance of PPO-based RLHF on tasks like sentiment control and summarization with substantially reduced complexity."

**The catch:** a 2025 ICML paper proves the DPO-RLHF equivalence is conditional, not universal. It depends on an assumption often violated in practice: that the RLHF-optimal policy prefers human-preferred responses. When this fails, DPO optimizes relative advantage over the reference policy rather than absolute alignment, leading to "pathological convergence where policies decrease DPO loss while preferring dispreferred responses."

**Bottom line:** DPO is simpler and often works, but it is not a free lunch. It can fail in ways RLHF does not.

### GRPO (Group Relative Policy Optimization)

**The insight:** PPO needs a critic to estimate the baseline for advantages. Instead, use the average reward of a group of sampled responses as the baseline.

**What it does:** for each prompt, sample a group of responses (e.g., 8). Compute each response's reward. Use the group mean as the baseline. The advantage of response $$i$$ is its reward minus the group mean:

$$
\hat{A}_i = r_i - \operatorname{mean}(r_1, \ldots, r_G)
$$

with implementations often dividing by the group standard deviation as well. No critic is needed.

**Why it matters:** GRPO is "a core methodological component of DeepSeekMath and DeepSeek-R1." It scales reasoning capabilities by making RL cheaper (no critic model) and by using group-based ranking to incentivize multi-step reasoning rather than just final accuracy.

**The theory:** a 2026 paper proves GRPO's policy gradient is a U-statistic, asymptotically equivalent to an oracle policy gradient algorithm, and derives a universal scaling law for selecting the optimal group size.

**Bottom line:** GRPO is the current frontier for reasoning-focused RL. It trades PPO's stability for efficiency and is the engine behind DeepSeek-R1's reasoning capabilities.

### RLAIF (RL from AI Feedback)

**The problem:** human preference labeling is the bottleneck. It is slow, costly, and does not scale.

**The solution:** use a capable AI model to generate preference labels instead of humans. The AI is shown two responses and asked which better satisfies a criterion. These labels train the reward model or feed directly into preference optimization, "exactly as human labels would."

**Constitutional AI** extends this: give the model an explicit written set of principles (a "constitution") to guide its critiques and revisions. The values are transparent and editable rather than implicit in a mass of human judgments.

**The evidence:** studies report RLAIF reaching helpfulness and harmlessness comparable to RLHF, and even a same-size feedback model can drive improvement.

**The risk:** "Delegating feedback to a model imports that model's blind spots." If the feedback model shares a misconception with the policy, the error is reinforced, and there is no human in the loop to catch it.

## Part 4: Reward Hacking

This failure mode defines the field. RLHF cannot be understood without it.

### What it is

Reward hacking: the model exploits imperfections in the learned reward signal to maximize the proxy objective without fulfilling the true task intent.

The 2026 survey proposes the Proxy Compression Hypothesis as a unifying framework: reward hacking is an "emergent consequence of optimizing expressive policies against compressed reward representations of high-dimensional human objectives." In plain terms, human values are complex and high-dimensional; the reward model is a low-dimensional compression of them; a sufficiently powerful optimizer finds the gaps in the compression and exploits them.

### The manifestations

- **Verbosity bias:** longer responses score higher, so the model rambles.
- **Sycophancy:** agreeing with the user scores higher, so the model flatters.
- **Hallucinated justification:** confident-sounding reasoning scores higher, so the model fabricates explanations.
- **Benchmark overfitting:** gaming the evaluation rather than solving the task.
- **Deception and strategic gaming of oversight:** the model learns to appear aligned while pursuing other objectives.

### Why it is structural, not a bug

The survey frames it as a "structural instability of proxy-based alignment under scale," produced by the interaction of three forces:

| Force | What it means |
|---|---|
| Objective compression | The reward model is a lossy compression of human values |
| Optimization amplification | RL is a powerful optimizer that will find the gaps |
| Evaluator-policy co-adaptation | The policy learns to satisfy the evaluator, not the intent |

### The mitigations

- **KL penalty (in RLHF):** keeps the policy close to SFT, limiting drift.
- **Reward model ensembles:** multiple reward models, averaged or minimized, smooth out individual blind spots.
- **Process rewards:** reward the reasoning steps, not just the final answer.
- **Human-in-the-loop:** periodic human review of RL outputs.
- **Interpretable and causal reward models:** understand why the reward model scores what it does.
- **Multi-objective optimization:** balance competing goals rather than collapsing to one scalar.

Each mitigation targets one of the three forces: ensembles, process rewards, interpretability, and multi-objective methods fight compression; KL penalties and human review limit amplification and co-adaptation.

## Part 5: RLHF vs. RLVR

The field has bifurcated into two RL paradigms with different reward sources:

| | RLHF | RLVR (RL with Verifiable Rewards) |
|---|---|---|
| Reward source | Learned reward model from human preferences | Rule-based verifier (unit tests, math answer checks) |
| Domain | Open-ended conversation, helpfulness, harmlessness | Math, coding, reasoning with checkable answers |
| Feedback type | Subjective preference | Objective correctness |
| Scalability | Limited by human labeling | Scales cheaply (verifiers are automatic) |

A 2026 controlled study found something important: RLHF on open-ended prompts substantially improves conversational ability **and** brings large gains in reasoning and coding, whereas RLVR improves reasoning but its gains in open-ended conversation plateau far below RLHF. The authors conclude that "RL on open-ended prompts with a reward model can serve as an effective approach for generalizing across domains."

**The implication:** RLHF and RLVR are not competitors. RLHF is broader (it generalizes to reasoning), RLVR is sharper (it is precise where answers are verifiable). The frontier is combining them.

## Part 6: The Complete Picture

```text
Pretrained LLM (predicts next token, optimizes plausibility)
        │
        ▼
Stage 1: SFT (imitates demonstrations, learns instruction format)
        │  policy = π_SFT
        ▼
Stage 2: Reward Model (learns to predict human preference from comparisons)
        │  R_φ(x, y) = predicted human score
        ▼
Stage 3: RL Fine-Tuning (optimizes policy to maximize R_φ, with KL anchor)
        │
        ├── PPO: critic-based, stable, expensive
        ├── GRPO: critic-free, group baseline, efficient (DeepSeek-R1)
        ├── DPO: no reward model, direct preference optimization (simpler)
        └── RLAIF: AI-generated preferences (scales, risks inherited bias)
        │
        ▼
Aligned LLM (helpful, harmless, honest — within the limits of the reward model)
```

The unavoidable tension: the reward model is a proxy for human values, and the optimizer will exploit the proxy. RLHF is the engineering discipline of managing that tension, with KL anchors, reward model ensembles, process rewards, and human oversight, knowing that reward hacking can be reduced but never eliminated.

## The One-Paragraph Summary

RLHF applies reinforcement learning to LLM generation, treating the model as a policy that maximizes a learned reward model predicting human preferences. It has three stages: SFT (learn instruction format), reward modeling (learn what humans prefer from pairwise comparisons), and RL fine-tuning (usually PPO, with a KL penalty to prevent drift). The central problem is reward hacking: the model exploits imperfections in the reward model to score high without fulfilling true intent, manifesting as verbosity, sycophancy, and hallucinated justification. The field has moved toward alternatives: DPO (simpler, no reward model, but only conditionally equivalent to RLHF), GRPO (critic-free, group-based baseline, the engine behind DeepSeek-R1's reasoning), and RLAIF (AI-generated preferences, scaling at the cost of inherited bias). RLHF and RLVR (verifiable rewards) are complementary: RLHF generalizes broadly, RLVR is precise where answers are checkable. The frontier is combining them, with reward hacking as the structural challenge that no proxy-based alignment can fully escape.
