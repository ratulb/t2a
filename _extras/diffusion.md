---
layout: extra
title: "Diffusion Models: A Primer"
order: 14
description: "The other generative paradigm: learn to reverse a noise process instead of predicting tokens."
---

# Diffusion Models: A Primer

## The Short Answer

A diffusion model is a generative model that learns to create data by reversing a noise process. A clean image is gradually corrupted with noise until it becomes pure static, then a neural network is trained to undo that process step by step. To generate a new image, generation starts from pure noise and the network denoises it, one step at a time, until a coherent image emerges.

The core intuition: it is easier to learn how to remove noise than to learn how to generate an image from scratch in one shot. Diffusion breaks the impossible task ("create a photorealistic image") into a thousand easy tasks ("remove a little noise from this almost-image").

## Part 1: The Two Processes

### 1.1 The forward process (fixed, no learning)

The forward process is the corruption step. It is not learned; it is a fixed mathematical schedule.

Starting from a clean image $$x_0$$ (say, a forest), at each timestep $$t = 1, 2, \ldots, T$$ (typically $$T = 1000$$), a small amount of Gaussian noise is added:

$$
x_t = \sqrt{1-\beta_t}\cdot x_{t-1} + \sqrt{\beta_t}\cdot \epsilon
$$

where $$\epsilon \sim \mathcal{N}(0, I)$$ is fresh random noise and $$\beta_t$$ is a small number that increases over time.

What happens:

- At $$t = 0$$: the original clean image.
- At $$t = 500$$: a noisy, recognizable mess.
- At $$t = 1000$$: pure Gaussian noise, with no trace of the original image remaining.

A useful property is that any $$x_t$$ can be sampled directly, without iterating: with $$\alpha_t = 1-\beta_t$$ and $$\bar{\alpha}_t = \prod_{s=1}^{t}\alpha_s$$,

$$
q(x_t \mid x_0) = \mathcal{N}\!\left(\sqrt{\bar{\alpha}_t}\, x_0,\; (1-\bar{\alpha}_t) I\right)
$$

so $$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1-\bar{\alpha}_t}\, \epsilon$$. This closed form is what makes training cheap: a random timestep and a random noise sample give a valid training pair in one line.

The forward process is fixed. No neural network is involved, just a predetermined schedule of adding noise.

### 1.2 The reverse process (learned)

The reverse process is the denoising step. A neural network learns to predict and remove the noise that was added at each timestep.

The network's job: given a noisy image $$x_t$$ and the timestep $$t$$, predict the noise $$\epsilon$$ that was added, or equivalently predict the clean image $$x_0$$ or the mean of the reverse distribution. If the network predicts $$\epsilon_\theta(x_t, t)$$, the reverse mean is:

$$
\mu_\theta(x_t, t)
= \frac{1}{\sqrt{\alpha_t}}
\left(x_t - \frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,
\epsilon_\theta(x_t, t)\right)
$$

Training: take a clean image, add a known amount of noise to it using the forward process, and train the network to predict that exact noise. The loss is the difference between the predicted noise and the actual noise added.

Generation: start with pure Gaussian noise $$x_T$$. Run the network to predict the noise, subtract it, and obtain a slightly cleaner $$x_{T-1}$$. Repeat 1000 times. The end result is a novel image $$x_0$$.

The key insight: the network never sees the "big picture" of generating an image. It only learns the local task of removing noise from a noisy image. Composing 1000 of these small denoising steps produces coherent, high-fidelity images.

### 1.3 The training loop in full

The DDPM training procedure, in pseudocode:

```text
repeat:
    x0 ~ q(data)                       # a clean example
    t  ~ Uniform({1, ..., T})           # a random corruption level
    ε  ~ N(0, I)                       # fresh noise
    x_t = √ᾱ_t · x0 + √(1-ᾱ_t) · ε      # jump straight to timestep t
    take a gradient step on  ‖ε - ε_θ(x_t, t)‖²
```

The simplified objective is:

$$
L_{\text{simple}}(\theta)
= \mathbb{E}_{t,\, x_0,\, \epsilon}
\left[\left\|\epsilon - \epsilon_\theta\!\left(\sqrt{\bar{\alpha}_t}\, x_0
+ \sqrt{1-\bar{\alpha}_t}\,\epsilon,\; t\right)\right\|^2\right]
$$

It is a reweighted variational bound on the negative log-likelihood, and the reweighting is deliberate: it down-weights the easy, low-noise steps so training concentrates on the harder, high-noise denoising.

Sampling reverses the chain:

```text
x_T ~ N(0, I)
for t = T, ..., 1:
    ε̂ = ε_θ(x_t, t)
    x_{t-1} = (1/√α_t) · (x_t - (β_t/√(1-ᾱ_t)) · ε̂) + σ_t · z
```

where $$z \sim \mathcal{N}(0, I)$$ on all but the last step. The random term is what makes the original process stochastic; setting it to zero gives a deterministic sampler.

## Part 2: Why This Works

### 2.1 The difficulty decomposition

Generating a photorealistic image from scratch is an extremely hard problem. The space of possible images is vast, and the model must simultaneously get every pixel right: texture, lighting, geometry, semantics.

Diffusion decomposes this into many easy problems. At timestep $$t = 999$$, the image is almost pure noise, so the network only needs to make it slightly less noisy, a tiny local adjustment. At $$t = 500$$, the image is half-formed and the network removes a bit more noise. At $$t = 10$$, the image is almost clean and the network makes final refinements.

Each step is easy. The composition of many easy steps is powerful. This is why diffusion training is stable, unlike GANs, which must simultaneously train two competing networks, and why diffusion produces high-fidelity outputs.

### 2.2 The score-based interpretation

A deeper mathematical view: diffusion models learn the score function, the gradient of the log probability of the data. The score points "uphill" toward more likely data. Denoising is equivalent to following the score, moving from noise toward the data manifold. The predicted noise is proportional to the negative score, so a noise-prediction network is implicitly a score network. This connection to score matching is why diffusion models are also called score-based models.

## Part 3: The Key Variants

### 3.1 DDPM (Denoising Diffusion Probabilistic Models)

The original formulation (Ho et al., 2020): $$T = 1000$$ steps, a U-Net backbone, and noise prediction. It works, but it is slow, requiring 1000 network evaluations per image.

### 3.2 DDIM (Denoising Diffusion Implicit Models)

A faster sampler. The DDPM objective depends only on the marginal distributions $$q(x_t \mid x_0)$$, not on the particular Markov chain that produced them. DDIM exploits this: it defines a family of non-Markovian forward processes with the same marginals and a corresponding family of samplers. The stochasticity is a free parameter. Setting it to zero gives a deterministic, non-Markovian process that can skip steps.

Generation can use 20–50 steps instead of 1000 with minimal quality loss, a 10–50× speedup, and the model does not need retraining.

### 3.3 Latent Diffusion Models (LDMs)

The efficiency breakthrough. Instead of diffusing in pixel space (e.g., $$512 \times 512 \times 3 = 786{,}432$$ dimensions), an image is compressed into a latent space with a pretrained autoencoder (e.g., $$64 \times 64 \times 4 = 16{,}384$$ dimensions), diffusion runs there, and the result is decoded back to pixels.

The autoencoder is trained with a combination of perceptual and adversarial losses so that reconstructions stay on the image manifold and do not become blurry. Text conditioning enters through cross-attention layers in the denoising backbone, with the prompt encoded by a separate text encoder.

Why it matters: diffusion in latent space is dramatically cheaper, with lower memory, faster training, and faster inference, while preserving quality. This is the architecture behind Stable Diffusion and its successors (SDXL, SD 3.x).

### 3.4 Diffusion Transformers (DiTs)

The backbone evolution. The original diffusion models used U-Net backbones (convolutional, multi-scale). DiTs replace the U-Net with a Transformer backbone operating on patches of the latent representation. This proved more scalable and better at capturing long-range dependencies, especially for video.

Current state: DiTs have largely replaced U-Nets as the mainstream backbone for state-of-the-art video generation, enhanced with flow matching for improved stability.

### 3.5 Flow matching

The current frontier alternative to diffusion. Instead of learning to denoise, flow matching learns a velocity field that transports samples from noise to data along a path. The generative model is an ODE:

$$
\frac{dx}{dt} = v_\theta(x, t), \qquad t \in [0, 1]
$$

For the simplest straight path, $$x_t = (1-t)\,x_0 + t\,x_1$$ with $$x_0 \sim \text{noise}$$ and $$x_1 \sim \text{data}$$, the target velocity is just $$x_1 - x_0$$, and training regresses:

$$
L_{\text{FM}}(\theta)
= \mathbb{E}_{t,\, x_0,\, x_1}
\left[\left\|v_\theta(x_t, t) - (x_1 - x_0)\right\|^2\right]
$$

It converges faster, requires fewer sampling steps, and produces higher-quality outputs in some domains.

The evidence:

- In MRI-to-CT synthesis, flow matching (MOTFM) achieved the best overall quality 73× faster than DDPM.
- In molecular generation, flow matching delivered better convergence and higher-quality 3D poses with fewer computational steps.
- In protein backbone generation, flow matching achieved ~2× higher designability with 5× fewer sampling steps.

The relationship: flow matching is a generalization of diffusion. Diffusion is a special case of flow matching with a specific probability path. The field is increasingly adopting flow matching as the default for new models.

## Part 4: Classifier-Free Guidance (CFG)

The control mechanism. How is a diffusion model made to generate what is asked for (e.g., "a cat on a mat") rather than random images?

The simple approach: train a conditional model, feeding the text prompt into the network alongside the noisy image. The network learns to denoise in a way that is consistent with the prompt.

The better approach (CFG): train the model both with and without conditioning, by randomly dropping the prompt during training. At inference, run the model twice, once with the prompt and once without. The difference between the two predictions is the guidance direction. Amplify it:

$$
\epsilon_{\text{guided}}
= \epsilon_{\text{uncond}}
+ w \cdot \left(\epsilon_{\text{cond}} - \epsilon_{\text{uncond}}\right)
$$

where $$w > 1$$ is the guidance scale.

What this buys: stronger adherence to the prompt. Higher $$w$$ means more "literal" generation; lower $$w$$ means more diverse and creative output. This is the knob behind "guidance scale" in Stable Diffusion.

## Part 5: What Diffusion Is Used For Now (Late 2026)

### 5.1 Image generation (the mature application)

Diffusion is the dominant paradigm for image generation, surpassing GANs and VAEs in quality and diversity. Stable Diffusion, DALL-E, and Midjourney are all diffusion-based, or flow-matching-based, which is a generalization.

### 5.2 Video generation (the active frontier)

Diffusion Transformers (DiTs) with flow matching are the current state of the art for video generation. The field has moved from 2D U-Nets to 3D/pseudo-3D variants to Transformer-based architectures. Training is extremely resource-intensive: Open-Sora 1.2 required 37.8k H100 GPU hours for a 1.1B model generating 97-frame videos.

### 5.3 Scientific discovery (the emerging application)

Diffusion is used for molecule generation, protein design, and drug discovery:

- **Antimicrobial peptides:** a discrete diffusion model (D3PM) generated candidates where 8 of 10 experimentally screened peptides showed antimicrobial activity.
- **Protein backbone generation:** RFdiffusion solved 23 of 25 motif-scaffolding problems under stringent criteria.
- **AlphaFold 3** uses diffusion to generate 3D atomic coordinates for biomolecular structures.

### 5.4 Time series and spatio-temporal data

Diffusion models are applied to forecasting, imputation, and anomaly detection across healthcare, climate, energy, traffic, and audio.

### 5.5 Reinforcement learning + diffusion (the new frontier)

A 2026 survey covers RL-driven diffusion models: using reinforcement learning as a post-training mechanism to refine diffusion models through reward-driven trajectory optimization. The bottlenecks are reward design fragility, the exploration-exploitation trade-off, and training instability under sparse rewards.

## Part 6: The Honest Limitations

1. **Slow inference.** Diffusion requires many sampling steps (20–1000). Flow matching and distillation are reducing this, but it remains slower than single-step generation (GANs, autoregressive).
2. **Training-sampling mismatch.** Models trained on clean data must generate from noise, a distribution shift that can cause artifacts.
3. **Computational cost.** Training large diffusion models is expensive. Video generation is especially costly.
4. **No explicit likelihood.** Unlike autoregressive models, which give exact token probabilities, diffusion models do not provide tractable likelihoods. This makes evaluation and comparison harder.
5. **Control is still imperfect.** While CFG and conditioning mechanisms provide control, precise geometric or structural control remains an open problem.

## The One-Paragraph Summary

A diffusion model learns to generate data by reversing a fixed noise process. The forward process gradually corrupts a clean image into pure Gaussian noise over $$T$$ steps (typically 1000). The reverse process, a neural network trained to predict and remove the noise at each step, generates new data by starting from pure noise and denoising iteratively. The key insight: decomposing the hard problem of generation into many easy denoising steps makes training stable and outputs high-fidelity. Key variants: DDPM (original, 1000 steps), DDIM (faster sampling), Latent Diffusion (diffuse in compressed latent space, the architecture behind Stable Diffusion), Diffusion Transformers (Transformer backbone replacing U-Net, now standard for video), and Flow Matching (learns a velocity field, converges faster with fewer steps, the current frontier). Classifier-Free Guidance controls generation by amplifying the difference between conditional and unconditional predictions. Diffusion is now dominant for image generation, the state of the art for video, and emerging in scientific discovery (molecules, proteins), time series, and RL-driven refinement. The persistent limitations: slow inference, training-sampling mismatch, computational cost, and imperfect structural control.
