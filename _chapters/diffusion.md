---
layout: chapter
title: "Diffusion Models"
chapter: 7
permalink: /diffusion/
description: >
  A different generative paradigm: learn to denoise, from pure static back to an image.
---


Diffusion is not a Transformer. It is a generative model that learns to denoise.

* **Forward process:** gradually add noise to an image until it is pure static.
* **Reverse process:** train a network (often a U-Net) to predict and subtract the noise, step by step.

**Key contrast:** autoregressive Transformers predict the next token. Diffusion predicts the noise to remove.

Mostly used for image, audio, and video generation.

