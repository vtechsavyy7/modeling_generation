# DDPM Model Architecture

This document describes the architecture of the noise predicting network in the DDPM paper.


## Overview

## Architecture Diagram: 

![DDPM Architecture](../images/ddpm_arch.png)

## Components

### Sinusoidal Position Embeddings

Encodes scalar timestep \(t\) into a vector using sinusoidal embeddings, similar to the positional encodings in Transformers.

### Residual Convolutional Block (ResConvBlock)

<p align="center">
  <img src="../images/ddpm_resconvblock.svg" alt="ResConvBlock: two GroupNorm-SiLU-Conv stages with timestep embedding injection and a skip connection" width="640">
</p>

A DDPM residual block with GroupNorm, SiLU activation, and timestep embedding injection. It consists of:
- Two convolutional layers with GroupNorm and SiLU preceding each convolution.
- Timestep embedding projected and added to the feature map.
- Residual/skip connection within the block, with a 1x1 convolution if input and output channels differ.

### Self-Attention

<p align="center">
  <img src="../images/ddpm_selfattention.svg" alt="Self-attention block: GroupNorm, flatten to H*W tokens with C-dimensional embeddings, multi-head attention, reshape back, residual add" width="640">
</p>

2D multi-head self-attention applied at low spatial resolutions (e.g., 16x16, 8x8). It includes:
- GroupNorm before attention.
- Multi-head attention with flattened spatial dimensions.
- Residual connection.

**What is the sequence?** The feature map `[B, C, H, W]` is reshaped to `[B, H·W, C]`, so each spatial position is one token and its `C` channels are the token's embedding. Every pixel can therefore attend to every other pixel, giving the network global spatial context that convolutions only reach through their limited receptive field.

The attention matrix is `(H·W) × (H·W)`, which is why attention is only used at low resolutions (at 64x64 it would need 4096 x 4096 matrices per head). No positional encoding is added, and the same weights are shared across all positions.

### Downsample

Reduces spatial resolution by a factor of 2 using a strided convolution.

### Upsample

Increases spatial resolution by a factor of 2 using nearest-neighbor interpolation followed by a convolution.

### DDPM U-Net

The main noise predicting network for 64x64x3 images. It consists of:
- Initial convolution to project input image to base channels.
- Encoder / downsampling path with residual blocks and attention at specified resolutions.
- Bottleneck with residual blocks and attention.
- Decoder / upsampling path mirroring the encoder.
- Skip connections between encoder and decoder.

## Extras: 

### Group Normalization

GroupNorm splits the channels of a feature map into groups and normalizes each group to zero mean and unit variance, using statistics computed over the group's channels and all spatial positions of a single sample. A learned per-channel scale and shift are then applied.

**How it works**
- The input has shape `[B, C, H, W]`. The `C` channels are split into `G` groups of `C/G` channels each (e.g. 32 groups for 128 channels gives 4 channels per group).
- For each sample and each group, compute the mean and variance over the group's channels and all spatial positions (`C/G × H × W` values), then normalize with `(x − mean) / sqrt(var + eps)`.
- Apply a learned per-channel scale $\gamma$ and shift $\beta$, as in BatchNorm.

With `G=1` it behaves like LayerNorm over `C, H, W`, and with `G=C` it becomes InstanceNorm.

Unlike BatchNorm, it does not depend on the batch, so it behaves the same with small batches and at sampling time, and it has no running statistics. This makes it a good fit for diffusion U-Nets, where batches are small and the input statistics change with the noise level.

### SiLU Activation

SiLU (Sigmoid Linear Unit, also called Swish) is a smooth, self-gated activation function:

$$\text{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}$$

- For large positive `x` it behaves like the identity, and for large negative `x` it goes to 0, like ReLU.
- Unlike ReLU it is smooth everywhere, and it has a small non-zero output and gradient for negative inputs (minimum of about −0.28 at `x ≈ −1.28`), which avoids "dead" units.
- DDPM-style U-Nets use it after GroupNorm in the ResBlocks and in the timestep-embedding MLP (`nn.SiLU()`).

![SiLU vs. Sigmoid](../images/silu_sigmoid.png)

The sigmoid acts as a gate between 0 and 1 that scales the input `x`, so SiLU follows the sigmoid's shape near zero but grows linearly for large positive `x`, unlike the saturating sigmoid.
