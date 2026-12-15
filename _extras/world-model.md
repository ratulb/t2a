---
layout: extra
title: "Yann LeCun's World Model: A Primer"
order: 15
description: "LeCun's JEPA alternative to LLMs: predict in representation space, not token space."
---

# Yann LeCun's World Model: A Primer

## The Short Answer

Yann LeCun's "world model" is his proposed alternative to large language models (LLMs), built on an architecture called the Joint Embedding Predictive Architecture (JEPA). The core idea: instead of predicting the next token or pixel, an AI should learn an abstract internal representation of the physical world and use it to simulate the consequences of actions before taking them.

LeCun argues that LLMs are a dead end for true intelligence because they only learn surface statistics from text, not the causal structure of reality. His bet is that predicting in latent (embedding) space, rather than generating pixels or words, is the path to machines that can reason, plan, and act in the physical world.

In late 2025, LeCun left Meta after 12 years as Chief AI Scientist to found AMI Labs (Advanced Machine Intelligence), raised $1.03 billion at a $3.5 billion valuation, and is now commercializing JEPA-based world models.

## Part 1: What Is a World Model?

### The core concept

A world model is an internal representation that allows an intelligent agent to predict the consequences of its own actions without executing them in reality.

The concept originates in cognitive science. Tolman's 1948 research on "cognitive maps" showed that rats navigate mazes not through stimulus-response chains, but by constructing mental representations of spatial layouts. The animal does not learn "turn left at this corner"; it learns where things are.

In contemporary AI, a world model performs three functions:

| Function | What it does |
|---|---|
| State representation | Encodes the current environment in a compressed, abstract form |
| Transition prediction | Models how the state changes in response to actions or time |
| Reward/value estimation | Predicts the desirability of future states |

The same idea underlies model-based reinforcement learning, where an agent learns a model of the environment's dynamics and uses it for planning. Ha and Schmidhuber's "World Models" (2018) trained a VAE plus a recurrent dynamics model and evolved a controller inside the learned model; Dreamer learned a latent world model and trained policies in imagination; MuZero learned a model sufficient for planning at the level of value and policy. LeCun's contribution is a specific architecture for the predictive part, JEPA, and an argument that this is the right foundation for machine intelligence in general.

### Why LLMs are not world models

LeCun's critique is blunt: "We are never going to achieve human-level intelligence in AI simply by training text. The world is more complicated than language."

The failure mode is concrete. Consider a pen balanced on its tip. What happens when it is released? A toddler knows it will topple. But no human would bother to guess which direction; there is no way to tell. An LLM, trained on text, might try to generate a single statistically plausible prediction. It would almost certainly be wrong, because the system is not reasoning about physical reality; it is generating what appears statistically plausible.

LeCun's example of the coin in the coffee mug makes the same point. An LLM can answer a simple physical question about a coin in a mug. Vary the puzzle slightly and the failure returns. The model has no underlying simulation of the mug tipping, the coin leaving, and coming to rest on the counter.

The distinction is between knowing what people say about the world and having a model of the world itself. Text contains the former, and much of the latter only implicitly.

### The robotics gap

LeCun is unequivocal: "LLMs are largely hopeless for robotics."

His benchmark: "We don't have robots that are nearly as good at understanding the physical world as a rat."

The reason is structural. LLMs excel at "fuzzy" tasks like writing or brainstorming, which are well-defined and predictable problems. But the real world presents a bewildering array of outcomes for any action, requiring a more flexible type of intelligence: one that represents possibilities, predicts their consequences, and plans under uncertainty.

## Part 2: JEPA, the Architecture

### The core insight: predict in latent space, not pixel space

JEPA's central design choice is counterintuitive: rather than predicting raw pixels or tokens, it predicts abstract representations of future states in embedding space.

Why this matters:

- **Computational waste.** Predicting fine-grained pixel details (exact shadows, texture noise, light reflections) consumes enormous memory and GPU cycles, most of which contribute nothing to understanding the underlying action.
- **Surface statistics vs. structure.** Generative video models often output physically impossible sequences because they learn surface-level correlations rather than structural physics. As LeCun puts it, a transformer predicting future video frames produces "a blurry mess because it has no idea what is actually taking place"; attempting to compute an average comes up with "essentially nothing."
- **Structure extraction.** JEPA forces the model to extract structure rather than surface statistics. The target is abstract, so the model is free to ignore unpredictable detail: it need not say which leaf moves, only that the tree is a tree in wind.

Formally, JEPA is an energy-based model (EBM). It assigns a scalar energy to a pair of inputs: low energy when they are compatible, high energy when they are not. The energy is the distance between their learned representations, and training shapes the energy landscape so that real, compatible pairs sit in low-energy regions.

### How JEPA works

The architecture has three components:

| Component | Role |
|---|---|
| Context encoder | Processes the visible part of the input, maps it to an embedding |
| Target encoder | Processes the hidden/target part, supplies the embedding to be matched |
| Predictor | A lightweight module that operates in latent space, forecasting how representations evolve |

```text
context x ──► context encoder ──┐
                               ├──► predictor ──► ŝ_y  ≈  s_y
target y  ──► target encoder  ──┘
```

The loss is a distance between two vectors in representation space, not a pixel reconstruction error. The predictor may also be conditioned on a latent variable $$z$$ that carries information about the target that is not present in the context.

For video (V-JEPA), the model masks large portions of a frame sequence and trains the network to predict the representation of the unobserved parts rather than filling in the missing pixels.

### The collapse problem (and how JEPA solves it)

A naive JEPA would collapse: if both encoders output the same constant vector, every pair has zero energy and the model has learned nothing. This is the central technical difficulty of joint-embedding methods, and any loss that only minimizes prediction distance is vulnerable to it.

LeCun's framework addresses this through regularization that keeps the information content of the embeddings high. Earlier JEPAs used asymmetric designs (stop-gradients, exponential moving averages) or VICReg, which explicitly maintains per-dimension variance and decorrelates features. The key regularizer in recent work is SIGReg (Sketched Isotropic Gaussian Regularization), which enforces that the latent embeddings follow an isotropic Gaussian distribution.

SIGReg works by projecting embeddings onto many random unit-norm directions and testing whether each one-dimensional projection looks Gaussian, using the Epps-Pulley statistic. By the Cramér-Wold theorem, matching all one-dimensional marginals is equivalent to matching the full joint distribution. This avoids ever having to test normality in the high-dimensional space directly.

LeWorldModel (LeWM), co-authored by LeCun, demonstrated the first JEPA that trains stably end-to-end from raw pixels using only two loss terms: a next-embedding prediction loss and the SIGReg regularizer. This reduced tunable loss hyperparameters from six to one. With ~15M parameters, LeWM trains on a single GPU in a few hours and plans up to 48× faster than foundation-model-based world models.

### The JEPA family

| Variant | Domain | What it does |
|---|---|---|
| I-JEPA (2023) | Images | Predicts patch embeddings of masked blocks; learns semantic features without augmentations |
| V-JEPA | Video | Masks spatio-temporal regions; predicts representations of unobserved parts |
| V-JEPA 2 | Video + Action | Scaled to over 1 million hours of internet video; post-trained action-conditioned predictor for zero-shot robot planning |
| LLM-JEPA | Vision-language | Extends JEPA-style embedding objectives to multimodal settings |
| AD-L-JEPA | Autonomous driving | LIDAR-based; state of the art on 3D object detection and scene understanding |

## Part 3: What JEPA Enables

### Zero-shot planning

Predicting abstract features instead of raw pixels enables downstream efficiency. V-JEPA achieves high performance on zero-shot tasks, such as robotic arm motion planning or video action classification, using a fraction of the data and compute required by traditional generative transformers.

V-JEPA 2-AC plans zero-shot reaching and pick-and-place on laboratory arms by searching for actions whose predicted embedding approaches the embedding of a goal image. It is post-trained on under 62 hours of unlabeled robot video from the Droid dataset, and actions are optimized by the cross-entropy method in a receding-horizon loop. Because planning happens in a compact latent space rather than by generating video, it is far cheaper per action than planning with a generative video world model.

### Physical understanding

LeWM's latent space encodes meaningful physical structure. Probing physical quantities confirms this, and surprise evaluation shows the model reliably detects physically implausible events.

LeCun's prototype demonstration: "If we show the prototypes a video where something impossible occurs, like someone throws a ball and the ball turns into a cube or disappears, the system tells us this is impossible."

### Causal grounding

The critical distinction from LLMs is grounding in causal structure. An LLM trained on text about fire knows that the word "hot" co-occurs with "fire." A world model trained on physical interaction learns that fire transfers energy to adjacent objects, raising their temperature, a representation that generalizes to novel situations the training data never described.

## Part 4: The Current State (2026)

### AMI Labs: the commercial bet

LeCun left Meta at the end of 2025 and founded AMI Labs (Advanced Machine Intelligence) in Paris, with offices in New York, Singapore, and Montreal.

- **Funding:** $1.03 billion at a $3.5 billion pre-money valuation. Investors include Toyota, Nvidia, Samsung, Bezos Expeditions, Eric Schmidt, Temasek, and Sea.
- **Leadership:** LeCun is non-executive chairman; Alexandre Lebrun is CEO.
- **Timeline:** research and development in year one; industrial partnerships in 6–12 months; "fairly universal intelligent systems" within 3–5 years.
- **Target customers:** manufacturers, automakers, aerospace companies, biomedical firms, pharmaceutical groups.
- **Consumer application:** LeCun is talking with Meta about deploying the technology in Ray-Ban Meta smart glasses, "probably one of the shorter term potential applications."

### The research output

AMI Labs and collaborators are publishing rapidly. The 2026 dblp record shows a dense stream of JEPA-related papers:

- *World models: Enabling the next AI revolution* (AI Magazine)
- *Unifying Object-Centric World Models and Diffusion Policy* (TMLR)
- *What Drives Success in Physical Planning with JEPA World Models?* (TMLR)
- *World Models for Learning Dexterous Hand-Object Interactions from Human Videos* (ECCV)
- *Value-guided action planning with JEPA world models*
- *Learning Latent Action World Models In The Wild*
- *Causal-JEPA: Learning World Models through Object-Level Latent Interventions*
- *stable-worldmodel-v1: Reproducible World Modeling Research and Evaluation*

### The debate: is JEPA the path?

LeCun's position is "very clearly in the camp that believes we need a paradigm shift" from LLM reliance.

His thesis: "The claims that somehow by just scaling up LLMs, we're going to reach super human intelligence, that is simply not going to happen."

But the field is not unanimous. A 2026 arXiv paper argues that the LLM-vs-world-model framing is "unnecessarily binary." Its claim: LLMs are a degenerate special case of world models, where the state space is all token sequences and the only action is appending one token. World models are a strict generalization of LLMs, not a replacement. There is a continuous spectrum from next-token prediction to JEPA, with intermediate stations (multi-token prediction, future-summary prediction, next-latent prediction) already populated by current research.

LeCun acknowledges that world models are "rising in popularity within the research community" but have "yet to catch on with the industry."

### The applications beyond robotics

JEPA is being applied across domains:

- **Autonomous vehicles:** JEPA provides safety features through predictive ability, better perception in poor conditions, anomaly detection, adversarial robustness, and privacy protection.
- **Industrial systems:** LeCun sees applications for jet engines, power plants, and human organs, complex systems whose behavior can be predicted.
- **Smart glasses:** the Ray-Ban Meta deployment path.

## The One-Paragraph Summary

Yann LeCun's world model is his proposed alternative to LLMs, built on the Joint Embedding Predictive Architecture (JEPA). The core idea: instead of predicting the next token or pixel, an AI should learn an abstract internal representation of the physical world and simulate the consequences of actions before taking them. JEPA predicts in latent (embedding) space, not pixel space, because pixel-level prediction wastes compute on irrelevant detail and produces physically impossible outputs. The architecture uses a context encoder, a target encoder, and a latent-space predictor, with regularization (SIGReg) to prevent representation collapse. The JEPA family includes I-JEPA (images), V-JEPA (video), V-JEPA 2 (1M+ hours of video, zero-shot robot planning), and AD-L-JEPA (autonomous driving). LeCun left Meta in late 2025 to found AMI Labs, raised $1.03 billion at a $3.5B valuation, and is commercializing JEPA for robotics, autonomous vehicles, and industrial systems. His thesis: LLMs are "largely hopeless for robotics" and scaling them will never reach human-level intelligence. The counter-argument: LLMs are a degenerate special case of world models, and the path from next-token prediction to JEPA is a continuous spectrum, not a binary replacement.
