# Noise Conditional Score Networks (NCSN)

## Resources
- [Generative Modeling by Estimating Gradients of the Data Distribution](https://arxiv.org/abs/1907.05600)


Noise Conditional Score Networks (NCSN) are a type of generative model that leverage denoising score matching to learn the score function of a data distribution at multiple noise levels. The key idea is to train a neural network to predict the score function conditioned on the noise level, allowing for efficient sampling through Langevin dynamics or other score-based sampling methods.


## Overview

### Benefits: 

- No constraints on the network architecture, allowing for flexible modeling of complex data distributions.
- Can model multimodal distributions effectively due to the score-based formulation.
- No need for adversarial training, simplifying the training process compared to GANs.
- No need for sampling from complex distributions during training, as the model learns the score function directly.

## Problem Formulation:

### Challenges of Score-Based Generative Modeling

- Manifold hypothesis: Real-world data often lies on a low-dimensional manifold, making it challenging to estimate the score function accurately in high-dimensional ambient space.
- Low-data density regions
  - In regions where the data density is low, the score function can become unstable, leading to poor gradient estimates and difficulties in sampling.

## Multiscale Noise Conditioning

The authors define a positive geometric sequence of noise levels, which allows the model to learn the score function at multiple scales. This multiscale noise conditioning helps stabilize training and improves the quality of generated samples by providing meaningful gradients even in low-density regions of the data distribution.

Let ${\sigma_i}_{i=1}^L$ be a positive geometric sequence of noise levels, where $L$ is the total number of noise scales. This sequence is typically defined as:

$$\left( \frac{\sigma_1}{\sigma_2} = \frac{\sigma_2}{\sigma_3} = ... = \frac{\sigma_{L-1}}{\sigma_L} \right) > 1,$$

**Why positive geometric sequence?**: A positive geometric sequence ensures the noisy distributions sufficiently overlap, allowing annealed Langevin dynamics to smoothly transition from high noise to the true data distribution.


The objective then is to train a noise conditioned network to approximate the score function of all perturbed data distributions corresponding to the different noise levels. Let $\boldsymbol{s}_\theta(\mathbf{x}, \sigma_i)$ denote the noise conditioned score network, which takes a data point $\mathbf{x}$ and a noise level $\sigma_i$ as input and outputs an estimate of the score function $\nabla_\mathbf{x} \log p_{\sigma_i}(\mathbf{x})$ for the perturbed data distribution at that noise level.


## Training Objective

The training objective for NCSN is based on denoising score matching. For each noise level $\sigma_i$, the network is trained to minimize the expected squared error between the predicted score and the true score of the perturbed data distribution:

$$\mathcal{l}(\theta) = \frac{1}{2} \mathbb{E}_{\mathbf{x} \sim p_\text{data}(\mathbf{x}), \mathbf{\tilde{x}} \sim p_{\sigma_i}(\mathbf{\tilde{x}}|\mathbf{x})} \left[ \left\| \boldsymbol{s}_\theta(\mathbf{\tilde{x}}, \sigma_i) - \nabla_{\mathbf{\tilde{x}}} \log p_{\sigma_i}(\mathbf{\tilde{x}}|\mathbf{x}) \right\|_2^2 \right],$$

where $p_{\sigma_i}(\mathbf{\tilde{x}}|\mathbf{x})$ is the Gaussian perturbation of the data point $\mathbf{x}$ with noise level $\sigma_i$. For a Gaussian distribution, the score function can be computed analytically as:

$$\nabla_{\mathbf{\tilde{x}}} \log p_{\sigma_i}(\mathbf{\tilde{x}}|\mathbf{x}) = -\frac{\mathbf{\tilde{x}} - \mathbf{x}}{\sigma_i^2}.$$

Thus, the training objective for each noise level reduces to minimizing the difference between the network's predicted score and the analytically computed score for the Gaussian-perturbed data.

$$
\mathcal{l}_i(\theta) = \frac{1}{2} \mathbb{E}_{\mathbf{x} \sim p_\text{data}(\mathbf{x}), \mathbf{\tilde{x}} \sim p_{\sigma_i}(\mathbf{\tilde{x}}|\mathbf{x})} \left[ \left\| \boldsymbol{s}_\theta(\mathbf{\tilde{x}}, \sigma_i) + \frac{\mathbf{\tilde{x}} - \mathbf{x}}{\sigma_i^2} \right\|_2^2 \right].
$$

Reparameterizing the loss in terms of the noise $\mathbf{\epsilon} = \frac{\mathbf{\tilde{x}} - \mathbf{x}}{\sigma_i}$, we have $\mathbf{\tilde{x}} = \mathbf{x} + \sigma_i \mathbf{\epsilon}$ and $\mathbf{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$. The loss can then be rewritten as:

$$
\mathcal{l}_i(\theta) = \frac{1}{2} \mathbb{E}_{\mathbf{x} \sim p_\text{data}(\mathbf{x}), \mathbf{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})} \left[ \left\| \boldsymbol{s}_\theta(\mathbf{x} + \sigma_i \mathbf{\epsilon}, \sigma_i) + \frac{\mathbf{\epsilon}}{\sigma_i} \right\|_2^2 \right].
$$


The overall loss is obtained by summing over all noise levels:

$$\mathcal{L}_\text{total}(\theta) = \sum_{i=1}^L \lambda(\sigma_i) \cdot \mathcal{l}_i(\theta)$$

where $\lambda(\sigma_i)$ is a weighting function that can be chosen to balance the contributions of different noise levels to the overall loss.

### Choosing the weights for different noise levels (TODO: Understand the rationale behind $\lambda(\sigma_i)$)

A common choice is to set $\lambda(\sigma_i) = \sigma_i^2$, which corresponds to weighting the loss by the variance of the noise. This choice ensures that each noise level contributes proportionally to its difficulty in denoising.

## Sampling: Annealed Langevin Dynamics (TODO)


## Practical Considerations: 

### Choosing Noise Scales: 

**Technique 1**: Geometrc progression. Largest noise level is as large as maximum Euclidean pairwise distance between data points in training set.

TODO: Proof and intuition behind this!

**Technique 2**: Geometric progression with a common fixed ratio $\gamma$. How is gamma computed? 

### Network Architecture

- Interesting point: In NCSNv2, the authors propose to use an unconditional score network, which does not condition on any additional information beyond the noisy input itself. To incorporate the noise level information, the propose to simply divide the score estimate from the unconditional network by the corresponding noise level $\sigma_i$.
