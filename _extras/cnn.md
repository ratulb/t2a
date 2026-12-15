---
layout: extra
title: "Convolutional Neural Networks (CNNs): A Primer"
order: 4
description: "Convolutions and parameter sharing - the architecture attention grew out of."
---

# Convolutional Neural Networks (CNNs): A Primer

## The Short Answer

A Convolutional Neural Network is a deep learning architecture designed for grid-structured data like images. Its core trick is parameter sharing: instead of connecting every input pixel to every output neuron (which would require millions of weights), a CNN slides a small learnable filter (kernel) across the input, detecting the same local pattern (an edge, a texture, a shape) wherever it appears. This makes CNNs dramatically more efficient than fully connected networks for images and gives them a built-in translation equivariance: the same feature is detected whether it appears in the top-left or the bottom-right of the image. Pooling then turns that equivariance into approximate invariance at the level of whole objects.

The CNN's dominance in computer vision has been challenged by Vision Transformers (ViTs), but CNNs remain the pragmatic choice when data is limited, compute is constrained, or local texture matters more than global context. The current frontier is hybrid CNN-Transformer architectures that combine the strengths of both.

## Part 1: Why CNNs Exist (The Parameter Problem)

Consider a modest color image: 200×200 pixels, 3 channels (RGB). That is 120,000 input values. A fully connected layer with just 1,000 output neurons would need 120 million weights: slow to train, large in memory, and prone to overfitting.

CNNs solve this with three structural constraints:

| Constraint | What it means | What it buys |
|---|---|---|
| Local receptive fields | Each output neuron sees only a small patch of the input (e.g., 3×3) | Massive parameter reduction |
| Weight sharing | The same filter weights are applied at every spatial position | Translation equivariance; fewer parameters |
| Pooling | Downsample feature maps to summarize regions | Further reduction; robustness to small shifts |

The parameter count for a convolutional layer is independent of input size:

$$
\#\text{params} = C_{\text{out}} \times \left(C_{\text{in}} \times k_h \times k_w + 1\right)
$$

where $$k_h \times k_w$$ is the kernel size and the $$+1$$ is one bias per output channel. A 3×3 kernel applied to an RGB input to produce 64 feature maps has $$64 \times (3 \times 9 + 1) = 1792$$ parameters, whether the image is 32×32 or 1024×1024. A fully connected layer on the same input would have millions.

## Part 2: The Core Operations

### 2.1 Convolution

A filter (kernel) slides over the input tensor. At each position it computes an element-wise product between the kernel and the input patch, then sums the result:

$$
y_o(p, q)
= b_o
+ \sum_{c=1}^{C_{\text{in}}}
  \sum_{u=0}^{k_h-1}
  \sum_{v=0}^{k_w-1}
x_c(p+u,\; q+v)\; w_o(c, u, v)
$$

Strictly, this is cross-correlation; true convolution flips the kernel. Deep learning frameworks implement the cross-correlation form and call it convolution, and since the kernel is learned, the distinction has no practical consequence.

The output is a **feature map**, a 2D grid showing where in the input the filter's pattern was detected. A filter that detects vertical edges produces a feature map with high values wherever vertical edges exist.

Key hyperparameters:

- **Kernel size:** typically 3×3, sometimes 5×5 or 7×7.
- **Number of kernels:** controls output depth (the number of feature maps).
- **Stride:** how far the filter moves per step (stride 2 halves the spatial dimensions).
- **Padding:** zeros added around the border to preserve spatial size.

The output spatial size follows:

$$
H_{\text{out}} = \left\lfloor \frac{H + 2P - k_h}{S} \right\rfloor + 1
$$

with input height $$H$$, padding $$P$$, kernel height $$k_h$$, and stride $$S$$.

### 2.2 Activation

The convolution output passes through a nonlinear activation function, typically ReLU (Rectified Linear Unit), $$\max(0, x)$$. AlexNet's adoption of ReLU instead of sigmoid/tanh was one of its key contributions: it improved accuracy and training speed, because its gradient does not saturate for positive inputs.

### 2.3 Pooling

Pooling downsamples feature maps. Max pooling (the most common) takes the maximum value in each small window (e.g., 2×2 with stride 2), halving the spatial dimensions while retaining the strongest activations. Average pooling instead takes the mean.

What pooling buys:

- Reduces computational cost.
- Provides local translation invariance: small shifts in the input do not change the pooled output.
- Increases the effective receptive field of deeper layers.

The **receptive field** is the region of the original input that influences a given neuron. It grows with every convolution and pooling layer. Two stacked 3×3 convolutions see a 5×5 region, and three see 7×7, so depth is what lets early layers see tiny patches (edges) while deeper layers see large regions (faces, objects). Stacking small kernels is often preferred to one large kernel: two 3×3 layers have the same 5×5 receptive field with 18 weights instead of 25, and one extra nonlinearity.

### 2.4 Fully connected layers

After several convolution-pooling stages, the spatial tensor is flattened into a vector and passed to one or more fully connected (Dense) layers. These perform the final classification or regression.

A softmax function at the output converts logits into a probability distribution over classes:

$$
\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

## Part 3: The Architectural Lineage

### 3.1 LeNet-5 (1998): the proof of concept

Yann LeCun's LeNet-5 for handwritten digit recognition was the first practical CNN. It had ~60,000 parameters, vastly fewer than a dense network of comparable output, and established the convolution-pooling-fully-connected template that modern CNNs still follow. Constrained by limited compute and data, it did not outperform SVMs at the time, but it proved the architecture worked.

### 3.2 AlexNet (2012): the breakthrough

AlexNet won ImageNet 2012 with 15.3% top-5 error vs. 26.2% for the runner-up (the 15.3% was an ensemble; a single model reached 18.2%). Its contributions:

- ReLU activations (faster training, better accuracy).
- Dropout for regularization.
- GPU training (two GTX 580s for six days).
- Data augmentation.

It had 60 million parameters across five convolutional and three fully connected layers. This was the moment deep learning became the default for vision.

### 3.3 VGGNet (2014): depth matters

VGGNet pushed depth to 16–19 layers using small 3×3 kernels stacked repeatedly, with 2×2 pooling between stages. It achieved 7.3% error on ImageNet. The insight: depth itself, not just width, drives representational power. Its uniform, simple blocks made it easy to analyze and transfer, at the cost of a very large parameter count (~138M for VGG-16).

### 3.4 Inception / GoogLeNet (2014): multi-scale efficiency

Inception introduced parallel convolutional branches with different kernel sizes (1×1, 3×3, 5×5) in one module, capturing multi-scale features simultaneously. The 1×1 convolution before larger kernels reduced parameters by 10× (from 120M to 12.4M) by shrinking channel depth before expensive spatial convolutions. GoogLeNet used 12× less processing power than AlexNet.

### 3.5 ResNet (2015): making depth trainable

ResNet introduced residual connections (skip connections) that add the input to the output of a block:

$$
y = F(x) + x
$$

This solved the degradation problem: deeper plain networks had higher training error, not because of overfitting but because optimization failed. The identity path gives the optimizer a trivial solution to fall back on.

ResNet enabled training of 152-layer (and even 1202-layer) networks. A single 152-layer model reached 4.49% top-5 error; an ensemble won ILSVRC 2015 at 3.57%. Residual connections are now universal in deep learning, and every Transformer block uses them.

### 3.6 MobileNet / EfficientNet: the efficiency era

For mobile and edge deployment, depthwise separable convolutions (MobileNet) factorized standard convolutions into a depthwise convolution (one filter per input channel) followed by a pointwise 1×1 convolution, drastically reducing compute. EfficientNet proposed a principled method, compound scaling, for balancing width, depth, and resolution with a single coefficient to achieve high accuracy with fewer parameters.

## Part 4: CNNs vs. Vision Transformers (The Current Landscape)

### 4.1 The structural difference

| | CNN | Vision Transformer (ViT) |
|---|---|---|
| Receptive field | Local, grows with depth | Global from layer 1 (self-attention) |
| Inductive bias | Strong (locality, translation equivariance) | Weak (learns from data) |
| Data efficiency | Good with limited data | Needs large datasets to train well |
| Long-range dependencies | Struggles (needs many layers) | Captures directly |
| Compute | Efficient | Expensive at high resolution |

CNNs have strong inductive biases: they encode the assumptions that nearby pixels are related and that patterns are translation-invariant. ViTs have weak inductive biases: they learn everything from data, which makes them powerful with enough data but data-hungry without it.

### 4.2 Where ViTs win

A 2026 study on coronary artery calcium scoring found that a ViT outperformed a state-of-the-art CNN:

- Detection AUC: 0.98 vs. 0.95 (p<0.001)
- Agatston score agreement: ICC 0.97 vs. 0.94
- Processing time: 4.1s vs. 6.8s

The ViT's advantage: global context modeling. For tasks where relationships across the whole image matter, not just local texture, ViTs can be superior.

A 2026 histopathology study confirms the pattern: transformers show improved generalization on complex tissue patterns, while CNNs are "robust in capturing local textures and performing well under limited data."

### 4.3 Where CNNs still win

- **Limited data:** CNNs' inductive biases make them more sample-efficient.
- **Edge/mobile deployment:** CNNs are more compute-efficient.
- **Local texture tasks:** where the signal is in fine detail, not global structure.

### 4.4 The hybrid future

The field is converging on hybrid CNN-Transformer architectures that use CNN feature extraction for local patterns and transformer attention for global context. This approach is increasingly the pragmatic choice for complex vision tasks.

## Part 5: What CNNs Are Used For (Beyond Image Classification)

- **Medical imaging:** CT, MRI, histopathology; CNNs remain the workhorse, with ViTs increasingly competitive.
- **Autonomous systems:** object detection, segmentation.
- **Video analysis:** spatio-temporal convolutions.
- **Acoustics/audio:** CNNs on spectrograms.
- **Time series:** 1D convolutions for temporal patterns.

## The One-Paragraph Summary

A CNN is a neural network for grid data that uses local receptive fields, weight sharing, and pooling to drastically reduce parameters and build in translation equivariance. A filter slides across the input, detecting local patterns; pooling downsamples and increases the effective receptive field; fully connected layers classify. The lineage runs LeNet-5 (proof of concept) → AlexNet (ReLU, dropout, GPU, the breakthrough) → VGGNet (depth via small kernels) → Inception (multi-scale, 1×1 efficiency) → ResNet (residual connections, enabling 152+ layers) → MobileNet/EfficientNet (edge efficiency). CNNs have strong inductive biases (locality, translation equivariance) that make them data-efficient; Vision Transformers have global receptive fields but need large datasets. ViTs now outperform CNNs on some tasks (e.g., coronary calcium scoring: AUC 0.98 vs. 0.95), but CNNs remain robust under limited data and for edge deployment. The frontier is hybrid CNN-Transformer architectures combining local feature extraction with global context modeling.
