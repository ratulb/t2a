---
layout: extra
title: "Miscellaneous Topics: A Companion Primer"
order: 25
description: "Ten adjacent notes: post-transformer architectures, the agent stack, evaluation traps and more."
---

# Miscellaneous Topics: A Companion Primer

These ten notes collect topics adjacent to the core primer: architectural alternatives to attention, the agent deployment stack, evaluation problems, agent abstractions, data integrity, the late-2026 model landscape, the world-model debate, AI-native development, and a closing checklist.

## 1. The Post-Transformer Landscape (Architectural Alternatives)

The field is broader than SSMs and Mamba. A 2026 survey identifies four major alternatives to pure attention that are actively being explored:

| Alternative | Core mechanism | Why it matters |
|---|---|---|
| Selective SSMs (Mamba) | Linear-time recurrence with content-aware transitions | $$O(n)$$ scaling, lower compute |
| Implicit convolutional models | Hierarchical gated convolutions, $$O(n \log n)$$ | Efficient for audio/video/long text |
| Large concept models (LCMs) | Reason over semantic units (sentences, ideas) instead of tokens | Language-independent, cross-modal |
| Fractal/hierarchical systems | Multi-scale abstraction, gradients at high levels influence global coherence | Faster convergence, lower memory |

**Selective SSMs (Mamba).** The state evolves as $$h_t = \bar{A}_t h _{t-1} + \bar{B}_t x_t$$, where the transition and input matrices depend on the content of $$x_t$$. A parallel scan makes training efficient, while inference keeps a fixed-size state and needs no KV cache. The result is linear-time sequence mixing with lower compute and memory than attention. The trade-off is the fixed-width state: exact retrieval of arbitrary past tokens is not possible, which is why hybrids keep some attention layers.

**Implicit convolutional models.** Instead of explicit kernels, these models stack long convolutions computed implicitly in the frequency domain, interleaved with gating and pointwise operations. A convolution of length $$n$$ costs $$O(n \log n)$$ via the FFT, and stacking a few such layers gives a global receptive field with subquadratic cost. They are efficient for audio, video, and long text. Because the kernel is largely input-independent, content-based selection is weaker than in attention or selective SSMs.

**Large concept models (LCMs).** These reason over semantic units rather than tokens. Text is encoded into sentence- or concept-level embeddings (for example with a SONAR-style encoder), the model predicts the next concept in that space, and a decoder turns concepts back into text. Because concepts are language-agnostic, one model can span languages and modalities. The costs are concept segmentation, loss of fine-grained detail, and a harder decoding problem.

**Fractal/hierarchical systems.** These build multi-scale abstractions, so that gradients at high levels influence global coherence rather than only local features. Examples range from multi-resolution transformers to self-similar fractal architectures. They promise faster convergence and lower memory, at the cost of more complex routing and training.

The practical direction is hybrid: attention where exact retrieval matters, a cheaper mixer elsewhere, and MoE for capacity.

## 2. The Agent Infrastructure Stack (Cloud-Native AI Engineering)

Deploying agents at scale is a systems problem, not just a prompting problem. The CNCF 2026 reports are explicit: AI workloads are architecturally foreign to traditional Kubernetes, being stateful, GPU-hungry, and tightly coupled.

Key infrastructure primitives now standard for production AI:

- **Dynamic Resource Allocation (DRA).** GA in Kubernetes 1.34; replaces device plugins with topology-aware GPU scheduling.
- **Inference Gateway.** Kubernetes-native routing by model name, LoRA adapter, and endpoint health.
- **Pod Groups (Workload API).** Treats sets of pods as single failure domains for large-scale matrix initialization.
- **Agentic SRE.** AI agents assist with root-cause analysis while humans stay in mission-critical decisions.

```text
agent / user request
        │
        ▼
Inference Gateway ── route by model name, LoRA adapter, endpoint health
        │
        ▼
PodGroup ─────────── gang-scheduled workers, one failure domain
        │
        ▼
DRA ResourceClaims ─ topology-aware GPU / TPU / NIC allocation
        │
        ▼
OPA / SPIFFE ─────── policy and workload identity
        │
        ▼
Argo / Flux ──────── GitOps delivery
```

**DRA.** With structured parameters, a workload requests a `ResourceClaim`, the scheduler matches it against `DeviceClass` and `ResourceSlice` objects, and the chosen devices are recorded in the claim. This replaces opaque device plugins with a declarative, topology-aware model, and it is what lets a training job ask for "eight GPUs on one NVLink domain" rather than "eight GPUs."

**Inference Gateway.** Built on the Gateway API, it extends routing to LLM-specific concepts: which model or adapter should serve a request, which endpoints are healthy, and where a request can be retried. One cluster can host many models and many task-specific LoRA adapters without dedicated load balancers per model.

**Pod Groups.** Distributed training needs gang scheduling: either all workers start or none do, because a half-started job holds expensive devices while doing nothing. The Workload API separates long-lived policy templates from per-run PodGroup objects, so a group of pods is scheduled, preempted, and failed as one unit.

**Agentic SRE.** Agents can summarize telemetry, correlate incidents, and propose remediations, but irreversible actions stay with humans. The pattern is an assistant with narrow, auditable permissions rather than an autonomous operator.

Governance is part of the stack: OPA for admission policy, SPIFFE for workload identity, and Argo or Flux for GitOps. The answer to "how is this agent deployed?" is no longer "containerize it"; it is a Kubernetes platform with DRA, an inference gateway, group scheduling, and policy.

## 3. The Benchmark Reliability Crisis

Benchmarks are the field's measuring instruments, and their credibility is now a central problem.

Stanford HAI 2026 reports:

- Error rates up to 42% on widely used evaluations (GSM8K has 42% invalid questions; MMLU Math has 2%).
- Arena leaderboard standing may partly reflect adaptation to the platform rather than general capability.
- Benchmarks are saturating in months, not years: Humanity's Last Exam saw 30-point gains in a single year.
- "Jagged intelligence": Gemini Deep Think scored gold at IMO 2025, but the top model reads analog clocks correctly only 50.6% of the time (humans: 90.1%).
- A NeurIPS 2026 paper examined 40 papers, identified 46 evaluation design choices, and ran 1,134 variants: changing one choice reversed the original conclusion up to 26% of the time.

**What "invalid" means.** An item can be ambiguous (several defensible answers, one key), have an incorrect answer key, or be graded incorrectly (a correct response marked wrong because "15.0" does not match "15"). Across nine benchmarks the invalid-question rate ranges from 2% to 42%. A benchmark score is therefore a noisy estimate of a construct, not the construct itself.

**Why the arena differs.** Human preference votes reward style, formatting, and confidence as well as correctness, and frequent users adapt to the interface. Elo from an arena measures "what people pick," which correlates with capability but is not identical to it.

**Why saturation accelerates.** Once a benchmark is public, training data and targeted engineering chase it. Fresh, held-out, and continuously refreshed items are the only defense.

**Why jaggedness matters.** A model can be excellent at Olympiad proofs and poor at clock reading. Aggregate scores hide these gaps, and real deployments care about the worst case, not the average.

**Why design choices matter.** The NeurIPS study's 46 choices include prompt format, few-shot count, answer parsing, metric, and aggregation. Reversing a conclusion by changing one choice a quarter of the time means many published comparisons are fragile.

The practical lesson: a benchmark number should always be qualified with its version, harness, prompt, metric, and contamination status. "Model X scores 70 on Y" is incomplete; "Model X scores 70 on Y-v2 with 5-shot prompting and exact-match grading, as reported by the vendor" is a claim that can be checked.

## 4. The Agent Evaluation Gap (What Agents Actually Score)

Agent benchmarks measure end-to-end task completion rather than next-token accuracy, and they show the real bottleneck.

From Stanford HAI 2026 and the GAIA/OSWorld/WebArena data:

| Benchmark | What it tests | Best model | Human baseline | Gap |
|---|---|---|---|---|
| OSWorld | Computer tasks across OSes | 66.3% (Claude Opus 4.5) | ~72% | ~6 pts |
| WebArena | Autonomous web agents | 74.3% | 78.2% | ~4 pts |
| GAIA | General assistant multi-step | 74.5% | 92% | ~17.5 pts |
| T-bench | Tool use + rule following | 70.2% (Claude Opus 4.5) | — | — |
| Cybench | Cybersecurity CTF | 93% unguided | — | — |
| Household robotics | Real physical tasks | 12% success | — | — |

**Reading the benchmarks.** OSWorld gives agents a real desktop with real applications across Ubuntu, Windows, and macOS, and scores tasks by executing and checking the end state. WebArena hosts replicas of real websites and asks agents to complete tasks there. GAIA asks short, unambiguous questions that require multi-step research, browsing, tools, and multimodality; humans find them easy, machines do not. T-bench evaluates tool use and rule following. Cybench measures capture-the-flag security tasks. Household robotics measures physical manipulation.

The critical finding: agents fail roughly one in three attempts on structured benchmarks. The gap is smallest on web and computer tasks and largest in the physical world (12% household robot success).

Two caveats follow from Section 3. These numbers are harness-sensitive: the framework around the model can shift scores substantially, and they change month to month. The honest summary: for digital tasks agents are close to human performance; for physical tasks they are nowhere near it.

## 5. The "Agency" Abstraction Problem

A 2026 Communications of the ACM paper, "Agency as a New Organizing Abstraction for Computer Science," identifies fundamental abstraction gaps in how agentic systems are built. The unit of work is not a request but a trajectory: model calls, tool calls, context operations, waits, approvals, recovery actions, and external effects.

Failure modes not addressed by existing CS abstractions:

- **Unbounded action initiation.** Agents can spawn subprocesses, allocate memory, or invoke paid APIs in ways visible only after cost is incurred.
- **Life-cycle management.** Agents do not fit process startup/termination: they maintain state while "running" without consuming cycles, and they spawn child agents that outlive their parents.
- **Causal tracing.** Failures are distributed across sequences of locally reasonable decisions that compound into globally undesirable outcomes.
- **Verification.** LLM-generated plans may be neither sound nor complete; errors may become apparent only after many intermediate steps.

**Why existing abstractions fail.** The process model assumes externally defined resource bounds and a clear termination event. An agent instead has a natural-language goal, a plan it can rewrite, probabilistic outputs, and side effects whose cost is discovered after the fact. A fork inherits fixed execution state; a child agent inherits a goal and builds its own context. A process that is killed loses nothing valuable; an agent that is killed may discard learned context and an in-progress plan.

**The proposed direction.** Behavioral correctness rather than classical functional correctness:

- **Budgets** instead of limits, with anticipatory enforcement (predict cost and intervene before exhaustion) and graceful degradation rather than abrupt failure.
- **Safety envelopes:** sets of states the agent must never enter, enforced by a small trusted mechanism (reference monitor, capability system, sandbox, runtime verifier) instead of proving properties of an open-ended policy generator.
- **Regret bounds** comparing the agent's value to an optimal full-information policy.
- **Temporal constraints** over sequences of states: safety ("nothing bad ever happens") and liveness ("something good eventually happens").
- **Satisficing criteria:** "good enough" thresholds relative to resource constraints, following Simon.
- **Runtime verification and causal attribution:** monitors that intervene when a violation is imminent, plus partial-order explanations of which decisions caused a failure.
- **Probabilistic guarantees** rather than proofs, because the policy is stochastic and the environment is open.

This is the deepest unsolved problem in agents: not "LLM plus tools," but what an agent is as a computational object and what correctness even means for one.

## 6. The Compute Sustainability / Data Integrity Dimensions

A 2026 Wiley survey identifies four interrelated challenges that are now central to the field:

| Challenge | What it means |
|---|---|
| Reliability & factuality | Hallucination persists; models optimized for likelihood, not truth |
| Data integrity & poisoning | Backdoor insertion during pre-training; hidden behaviors triggered by specific conditions |
| Computational sustainability | Only a few institutions can afford repeated large-scale training |
| Legal/ethical governance | Copyright, privacy, fairness, accountability under existing frameworks |

**Reliability and factuality.** A model trained to maximize the likelihood of text learns what is plausible to say, not what is true. Calibration and grounding are mitigations, not proofs.

**Data integrity and poisoning.** Models trained on massive corpora are vulnerable to backdoor insertion: hidden behaviors, bias in generation distributions, or trigger-dependent unsafe responses. This is not hypothetical. Carlini et al. showed that split-view poisoning could tamper with 0.01% of LAION-400M or COYO-700M for about $60, and that poisoning as little as 0.001% of an uncurated web dataset is enough to plant a backdoor. In their experiments, 1,000 poisoned images (0.00025% of the dataset) gave a 60% success rate at flipping a target image's classification and above 90% at making an image bypass a safety filter. Defenses are cryptographic dataset integrity, provenance tracking, and curation.

**Computational sustainability.** Frontier training runs cost enormous amounts of compute and energy, and only a few institutions can afford repeated attempts. This concentrates who can build frontier models and raises questions about energy use.

**Legal and ethical governance.** Copyright of training data, privacy of memorized content, fairness of outcomes, and accountability for deployed systems are all unresolved under existing frameworks.

## 7. The Current Model Landscape (Late 2026)

### Claude Fable 5.2 (November 2026)

- AAII score 65, #1, ahead of Gemini 4 Carbon (60) and GPT-6 Astra (57).
- 30% faster generation and 20% lower cost than its predecessor.
- Formalized Fermat's Last Theorem in 30 hours (a code-based proof).
- 55% reduction in false-positive safety blocks.

### Gemini 4 Carbon (November 2026)

- AAII 60 at pre-release.
- Gemini Robotics 2.5: 96% success on autonomous part collection and rearrangement in Mercedes-Benz production.
- 33–43% higher success when obstacles or humans are nearby.
- 99.5% defense rate on the "Asimov-Jailbreak" safety benchmark.

### Arena Elo (March 2026)

Anthropic 1,503, xAI 1,495, Google 1,494, OpenAI 1,481. The top four sit within 25 Elo points, which is roughly the noise band of pairwise preference rankings: the leaderboard says the frontier is close, not that one lab is decisively ahead.

### The open-model gap

The gap reopened: the top closed model leads the top open model by 3.3%, up from 0.5% in August 2024. Six of the top ten Arena models are closed. Open weights remain competitive but are no longer at parity on the preference leaderboard.

The AAII is an aggregate capability index; Elo is a preference measure; robotics success rates are task-specific. They answer different questions, and a leader on one is not necessarily a leader on another.

## 8. The "World Model" Debate

A 2026 Communications of the ACM article quotes LeCun directly: "We are never going to achieve human-level intelligence in AI simply by training text. The world is more complicated than language."

The counter-argument:

- LLMs are a degenerate special case of world models: the state space is token sequences, and the only action is appending one token.
- World models are a strict generalization of LLMs, not a replacement.
- There is a continuous spectrum from next-token prediction to JEPA, with intermediate stations already populated.

**Making the degenerate-case argument precise.** A world model predicts future states given the current state and an action: $$\hat{s}_{t+1} = f(s_t, a_t)$$. For an LLM, the state is the token history, the action is "append token $$v$$," and the transition function is the next-token distribution. The model is a perfectly valid world model of the text-generating process. What it lacks is any guarantee that the text world's structure matches the physical world's: its state does not include objects, positions, or forces, and its actions do not move anything.

**The spectrum.** Next-token prediction is one end. Moving along it: multi-token prediction (predict several future tokens), future-summary prediction (predict a representation of the future), next-latent prediction (predict in an embedding space), and JEPA (predict abstract representations of the future under actions). Each step keeps more of the predictive target's structure and discards more surface detail.

**The synthesis.** LeCun is right that text alone does not ground a model in physical causality, and that a fixed-state predictor has structural limits for planning. The counter-argument is right that "LLM versus world model" is a false dichotomy: they are points on a spectrum of what is predicted and in what space. The useful question is not which paradigm wins but which predictive target and representation are sufficient for a given task.

## 9. The "Vibe Coding" and AI-Native Development Shift

IEEE 2026 Technology Predictions:

- "Vibe coding": non-developers producing functional code via prompts and natural language descriptions.
- AI agents as standard "team members" for most knowledge workers.
- Competitive advantage shifting from headcount scale to intelligence leverage.
- Assurance layers in AI pipelines becoming standard (sandboxed tools, provenance tracking, misuse detection).

**Where the term comes from.** Andrej Karpathy coined "vibe coding" in February 2025 for a style of working where the code is not read closely: prompts go in, suggestions are accepted, and errors are pasted back until things run. It is distinct from ordinary AI-assisted programming, where the developer reviews and edits the generated code. The distinction is the degree of review, not the use of a model.

**What it changes.** Software creation becomes accessible to people who can specify behavior but not syntax, which shifts the scarce skill from typing code to specifying intent, judging output, and testing. For prototypes, small tools, and personal software, the approach is effective. For systems that handle sensitive data, many users, or security boundaries, unreviewed code is a liability: generated code carries the same error rate as generated prose, and vulnerabilities are invisible until exploited.

**Why assurance layers follow.** The IEEE list pairs the productivity shift with sandboxed tools, provenance tracking, and misuse detection, which is the natural response: if agents write more code and take more actions, the surrounding system must verify what they produce and constrain what they touch.

**The team dimension.** Agents as "team members" changes coordination: specifications must be machine-readable, reviews must cover generated artifacts, and accountability must remain with people. Competitive advantage moving from headcount to intelligence leverage means the marginal value of a strong engineer with good tooling rises relative to a large team without it.

## 10. The Meta-Gap: Five Questions Worth Being Able to Answer

Beyond the technical topics, five questions test whether the material is understood rather than memorized:

| Question | Why it matters |
|---|---|
| What's the failure mode of each technique? | Knowing how things work is not the same as knowing how they break. The failure mode is where the trade-off lives. |
| What's the simplest baseline? | Every technique has a simple alternative. If the baseline cannot be named, the trade-off is not understood. |
| What would be done with 1 GPU and 1 week? | Practical constraint reasoning. The field is obsessed with scale; most jobs are not. |
| How is a bad model output debugged? | The actual daily work: not "what's the architecture" but "the loss is NaN, what gets checked?" |
| What's changed in the last 6 months that makes older advice wrong? | Signals currency, not just knowledge. |

These are generative questions: each has many good answers, and the quality of the answer shows whether the concepts can be applied. For the first, a good answer names a concrete failure and its symptom. For the second, it names the trivial approach and the cost of the fancier one. For the third, it proposes a scope that fits the constraint. For the fourth, it gives an ordered checklist (data, shapes, loss, gradients, learning rate). For the fifth, it names a specific shift and what it invalidates.

## The Short List: Three Topics Worth Prioritizing

1. **The agent infrastructure stack** (Kubernetes + DRA + Inference Gateway + OPA/SPIFFE). When the question is "how is this deployed?", this is the answer.
2. **The benchmark reliability crisis** (42% error rates, jagged intelligence, arena adaptation effects). Any cited number needs a qualifier.
3. **The "agency" abstraction gap** (unbounded action initiation, distributed failure causality, probabilistic verification). The deepest unsolved problem in agents.

## The One-Paragraph Summary

The architectural and algorithmic foundation covers transformers, RLHF, MoE, diffusion, quantization, KV cache, FlashAttention, and world models. These notes add the operational, evaluative, and sociotechnical layers: how agents are deployed (cloud-native AI engineering with DRA, inference gateways, and pod groups), how they actually perform (the agent benchmark gap and the benchmark reliability crisis), the deepest unsolved problem (agency as an abstraction, with budgets, safety envelopes, and probabilistic guarantees instead of functional correctness), the competitive landscape (Anthropic, Google, xAI, and OpenAI within a narrow band as of late 2026), the world-model debate (a spectrum rather than a binary), and the shift toward AI-native development (vibe coding with assurance layers). A recurring discipline ties them together: qualify claims, name the baseline, and ask how each technique fails.
