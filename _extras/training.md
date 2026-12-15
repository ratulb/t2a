---
layout: extra
title: "A Primer on LLM Training: What the Field Does in 2026"
order: 11
description: "The 2026 training stack: pretraining, post-training and evaluation as one feedback loop."
---

# A Primer on LLM Training: What the Field Does in 2026

## The Short Answer

The most important shift is that training is no longer a pipeline of independent stages. Pretraining, post-training, and evaluation are tightly coupled feedback loops. The objective function and data mixture chosen during pretraining set the ceiling for what post-training can achieve. A model pretrained on narrow, low-quality data cannot be fixed by instruction tuning or RLHF: the knowledge and reasoning are not there to align.

The second shift is that post-training has become a capability-shaping stage on par with pretraining rather than a lightweight finishing step. Reasoning RL with verifiable rewards (RLVR), GRPO, and DPO are redefining what alignment means.

## 1. The Full Training Pipeline

The field has converged on a five-stage model:

```text
Data & Tokenization → Pretraining → Post-Training (SFT → Preference Alignment/RL → Continual Optimization)
```

Cross-stage coupling is the key insight: pretraining imposes forward constraints on post-training, while post-training failures (over-refusal, hallucination, format non-compliance) feed back into revisions of the data and pretraining recipes.

### 1.1 Data & Tokenization

Scaling-law comparability depends on data quality and mixture, a variable long neglected in favor of parameter count. Tokenizer design directly constrains the softmax dimension and therefore the loss landscape, and multimodal training poses structural challenges to pure-text tokenization paradigms. The Chinchilla scaling law re-estimated data-to-parameter ratios, making "more tokens, better data" the mainstream orientation.

### 1.2 Pretraining

Architectural convergence: Mixture-of-Experts (MoE) is now the universal pattern for frontier models (DeepSeek-V3, Qwen3, Kimi K2, GLM-4.5, Llama 4).

FP8 mixed-precision training is a genuine efficiency lever. DeepSeek-V3 was the first frontier-scale LLM trained end to end in FP8, with fine-grained scaling rules; Google's MXFP8 work independently corroborates the approach (+41% throughput vs BF16).

The Muon optimizer and Multi-head Latent Attention (MLA) are part of the algorithmic efficiency stack behind a 5–10× capability-per-FLOP advantage for Chinese labs over dense US frontier models.

### 1.3 Post-Training: The Capability-Shaping Stage

This is where the field has moved fastest. The taxonomy has bifurcated into two modalities that demand fundamentally different RL paradigms:

| Modality | What it optimizes | Best methods | Why |
|---|---|---|---|
| Instruction Adherence | Style, tone, safety constraints, format | DPO, KTO, ORPO, SimPO | Implicit alignment maximizes likelihood of preferred data already in the reference distribution |
| Reasoning Search | Logic discovery, math, coding, multi-step planning | PPO, GRPO, DAPO | Requires active exploration through low-probability valleys that do not exist in supervised data |

The key debate in 2026: a dominant view holds that implicit alignment (DPO/KTO) will supersede actor-critic architectures (PPO) due to stability and efficiency. The counter-argument, increasingly supported by reasoning-focused work, is that DPO fundamentally lacks the active exploration mechanism required for logic discovery. On-policy exploration (PPO/GRPO) remains indispensable for domains such as mathematics and coding.

#### The method landscape

**Explicit RL (reward-model-based):**

- **PPO** — industrial standard for general RLHF; stable but memory-heavy (needs a critic).
- **GRPO** — DeepSeek's contribution; drops the critic and uses the group mean as baseline; efficient and critic-free, but sensitive to sample diversity.
- **DAPO** — dynamic sampling plus decoupled clipping to fix GRPO's entropy collapse; robust improvements on hard tasks.
- **APPO / AsyPPO** — asynchronous distributed variants for high-throughput training.

**Implicit alignment (reward-model-free):**

- **DPO** — closed-form solution to RLHF; stable and simple, but requires paired data.
- **KTO** — prospect-theory inspired; learns from unpaired success/failure flags (agentic use).
- **ORPO** — merges SFT and alignment via an odds-ratio penalty; reference-free.
- **SimPO** — length-normalized reward margin; lowest memory footprint.

#### Reasoning RL with Verifiable Rewards (RLVR)

DeepSeek-R1's biggest contribution was demonstrating that pure RL with no human-labeled reasoning data can produce emergent chain-of-thought, self-verification, and reflection in a frontier model. The rewards are rule-based: accuracy (unit tests for code, final answer checks for math), format (reasoning wrapped in tags), and language consistency. GRPO drops the critic and replaces it with a baseline from parallel rollouts, giving similar RL quality at a fraction of the memory and compute.

#### The alignment tax is not inevitable

The "alignment tax" (reasoning degradation during safety training) is increasingly viewed not as a cost of doing business but as a symptom of objective mismatch. T-RLHF demonstrates that unifying uncertainty estimation, explanation consistency, and fairness regularization into a single constrained objective yields a 32% reduction in calibration error, a 48% reduction in demographic disparity, and a 41% improvement in rationale faithfulness while maintaining task accuracy.

### 1.4 Continual Optimization & Test-Time Scaling

Test-time scaling (TTS) is now a first-class post-training strategy: performance improves through inference-time computation rather than weight updates.

Agentic RL is the emerging frontier: long-horizon decision-making, planning, and self-correction. Traditional SFT is insufficient for these capabilities.

The synthetic data flywheel: Chinese labs are systematically more aggressive about self-generated training data, and refinement via human expert review or teacher distillation markedly improves results over unrefined synthetic data.

## 2. Calibration & Uncertainty: The Hallucination Mitigation Layer

Calibration is the gap between a model's stated confidence and its actual accuracy. It is now treated as a training objective rather than a post-hoc patch.

The state of the art:

- Systematic reviews of uncertainty quantification (UQ) and calibration for LLMs now exist, with benchmarks comparing seven methods across three reliability datasets.
- Hallucination is defined as confidently outputting incorrect information; calibration directly addresses the "confidently" part.
- T-RLHF shows calibration error can be reduced by 32% when uncertainty estimation is part of the constrained policy optimization objective.

The RL connection: a subset of factual errors can be analyzed as reward misalignment, where the reward function does not penalize confident falsehoods. Fact-grounded, uncertainty-aware, and retrieval-augmented rewards are the mitigation. But hallucination also has causes outside the reach of reward design (knowledge gaps, staleness, pattern completion over reasoning). Calibration is necessary but not sufficient.

## 3. Evaluation & Benchmarking: Beyond the Leaderboard

The field has moved decisively away from single-score leaderboards toward holistic, multi-dimensional evaluation.

### 3.1 The paradigm shift

Static multiple-choice benchmarks are poor proxies for real capability, and there is growing consensus that passing exams does not equal being useful.

Holistic frameworks evaluate across scenarios (QA, summarization, coding) and metrics (accuracy, robustness, fairness, bias, toxicity, efficiency) simultaneously:

- **HELM (Stanford CRFM):** taxonomy-driven; reveals that accuracy often does not correlate with robustness or fairness.
- **BIG-Bench:** 204 tasks from 450 authors, designed to be beyond current capabilities; studies emergent abilities.
- **LMSYS Chatbot Arena:** crowdsourced pairwise human preference turned into Elo ratings; a live leaderboard reflecting real-world preference.

### 3.2 What is actually measured now

| Dimension | Representative benchmarks/tools |
|---|---|
| Truthfulness | TruthfulQA (resists repeating human falsehoods) |
| Safety | SafetyBench (11,000+ MCQs, 7 categories), HarmBench (red-teaming/jailbreak) |
| Social bias | LangBiTe (sexism, racism, ageism prompt libraries) |
| Medical safety | Med-HALT (refusal to give dangerous advice), RWE-LLM (red-team-inspired validation) |
| Regulatory-grade | Standardized validation, documentation, post-deployment monitoring frameworks |

### 3.3 The Pass@1 vs Pass@K debate

Unresolved. Pass@1 measures single-attempt accuracy; Pass@K measures whether any of K attempts succeeds. Reasoning models with test-time scaling can look very different under these two metrics. The debate reflects a deeper question: is the goal a reliable single answer, or a system that can search for the right answer?

## 4. Tools & Frameworks

The tooling ecosystem has consolidated around a few stacks.

### Pretraining & Distributed Training

| Tool | What it does |
|---|---|
| Megatron-Core | 2B–462B params; tensor, pipeline, sequence, context, expert parallelism; FP8 on H100 |
| TorchTitan | PyTorch-native 4D parallelism (FSDP2, TP, PP, CP) |
| DeepSpeed | ZeRO stages, pipeline parallelism, FP16/BF16/FP8, 1-bit Adam |
| Ray Train | Distributed training orchestration across clusters |

### Fine-Tuning & Post-Training

| Tool | What it does |
|---|---|
| TRL | SFT, DPO, PPO, GRPO, reward modeling — the HuggingFace standard |
| Axolotl | YAML configs, LoRA/QLoRA, DPO/KTO/ORPO preference training |
| Unsloth | Faster, lower-memory LoRA/QLoRA |
| PEFT | LoRA, QLoRA, IA3, AdaLoRA, prefix/prompt tuning (<1% params) |
| LLaMA-Factory | WebUI no-code, 100+ models, quantized QLoRA |
| verl / slime | RL post-training frameworks (Megatron+SGLang, Volcano Engine) |

### Quantization & Efficiency

| Tool | What it does |
|---|---|
| bitsandbytes | 8-bit/4-bit, 50–75% memory reduction |
| GPTQ | 4-bit/3-bit group-wise quantization |

### Cloud & Managed Stacks

Google Cloud's AI Hypercomputer tutorials cover pre-training (Megatron-Bridge, TorchTitan), SFT, and RL on GKE/Slurm/TPU, with Qwen3-30B-A3B as the reference MoE model.

## 5. The 2026 Frontier

1. **RL-first post-training.** The paradigm is shifting from "SFT then RLHF" to RL as the primary capability-shaping mechanism, with SFT as a lightweight warm start. DeepSeek-R1 showed that pure RL with verifiable rewards can produce emergent reasoning without human-labeled chain-of-thought.
2. **Critic-free RL.** GRPO and its variants (DAPO, SimPO) are replacing PPO's actor-critic architecture for reasoning tasks because of memory and compute efficiency. The tradeoff is sensitivity to sample diversity and entropy collapse.
3. **Agentic RL.** Post-training is evolving toward long-horizon decision-making, planning, and self-correction. Infrastructure is shifting from monolithic colocated designs to disaggregated, asynchronous architectures tailored to agentic rollouts.
4. **Multimodal structural challenges.** Multimodal training reopens tokenizer design, objective functions, and evaluation; the pure-text paradigm does not transfer cleanly.
5. **Data quality as the binding constraint.** Scaling-law comparability now hinges on data mixture and quality. Synthetic data flywheels, refined via expert review or teacher distillation, are the competitive lever.
6. **Calibration as a training objective.** T-RLHF shows that multi-dimensional feedback (uncertainty, explanation consistency, fairness) can be unified into a single constrained optimization, reducing calibration error by 32% without accuracy loss.
7. **Evaluation as a science.** The field is moving from leaderboards to holistic, regulatory-grade, multi-dimensional evaluation with standardized documentation and post-deployment monitoring.

## 6. Open Problems

From the 395-reference survey:

- The Pass@1 vs Pass@K debate has no systematic conclusion.
- Reward hacking remains a fundamental challenge in RL-based alignment.
- Scalable off-policy and model-based RL for LLMs is immature.
- Multi-objective RL that balances competing goals (accuracy, safety, fairness, efficiency) lacks principled methods.
- What values and preferences reward models actually learn remains poorly understood.
- Continual multi-agent learning and self-correcting language intelligence systems are forward-looking.
- Hallucination causes outside reward design (knowledge gaps, staleness) require architectural solutions (RAG, grounding, tools), not just better RL.

## The One-Paragraph Summary

LLM training in 2026 is a tightly coupled five-stage pipeline where pretraining sets the ceiling and post-training shapes the capability. The field has moved from "SFT then RLHF" to RL-first post-training, with GRPO/DAPO for reasoning (critic-free, verifiable rewards) and DPO/KTO/ORPO for instruction adherence (implicit, reward-model-free). Pretraining is MoE + FP8 + Muon, with data quality, not parameter count, as the binding constraint. Calibration is now a training objective (T-RLHF: 32% less calibration error), not a post-hoc patch. Evaluation has moved beyond leaderboards to holistic, multi-dimensional, regulatory-grade frameworks (HELM, BIG-Bench, Chatbot Arena, TruthfulQA, SafetyBench). The tooling has consolidated around Megatron/DeepSpeed/TorchTitan for pretraining, TRL/Axolotl/PEFT for post-training, and verl/slime for RL. The open problems are reward hacking, Pass@1 vs Pass@K, multi-objective alignment, and hallucination causes outside reward design.
