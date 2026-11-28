# Score Function

## Resources: 

- [2005 Hyvärinen, A. "Estimation of non-normalized statistical models by score matching." Journal of Machine Learning Research 6 (2005): 695-709](http://www.jmlr.org/papers/volume6/hyvarinen05a/hyvarinen05a.pdf)


## Overview

The score function is a fundamental concept in score-based generative models and energy-based models. It is defined as the gradient of the log-probability density function with respect to the input data:

For a given probability density function $p(\boldsymbol{x})$ on $\mathbb{R}^D$, the score function is defined as:

$$
s(\boldsymbol{x}) = \nabla_{\boldsymbol{x}} \log p(\boldsymbol{x})
$$

where $  s: \mathbb{R}^D \to \mathbb{R}^D$ maps a D-dimensional input to its corresponding score vector.

## Freedom from the Normalizing Constant

Consider a probability density function $p(\boldsymbol{x})$ with an unknown normalizing constant $Z$, such that $p(\boldsymbol{x}) = \frac{\tilde{p}(\boldsymbol{x})}{Z}$.

While computing the probability density function is tough due to the intractable normalizing constant $Z$, the score function on the other hand can be written as

$$
s(\boldsymbol{x}) = \nabla_{\boldsymbol{x}} \log p(\boldsymbol{x}) = \nabla_{\boldsymbol{x}} \log \tilde{p}(\boldsymbol{x}) - \nabla_{\boldsymbol{x}} \log Z
$$

Since $Z$ is a constant with respect to $\boldsymbol{x}$, its gradient is zero, and we have:
$$
s(\boldsymbol{x}) = \nabla_{\boldsymbol{x}} \log \tilde{p}(\boldsymbol{x})
$$

This property allows us to work with unnormalized densities when using the score function.

## Training a model through Score Matching

One way to train a generative model is to minimize the expected squared difference between the model's score function and the data score function:

$$
\mathcal{L}(\theta) = \frac{1}{2} \mathbb{E}_{p_{\text{data}}(\boldsymbol{x})} \left[ \| s_\theta(\boldsymbol{x}) - s_d(\boldsymbol{x}) \|^2 \right]
$$

where $s_\theta(\boldsymbol{x}) = -\nabla_{\boldsymbol{x}} E_\theta(\boldsymbol{x})$ is the model's score function and $s_d(\boldsymbol{x})$ is the score function of the data distribution $p_d(\boldsymbol{x})$.

The data score function $s_d(\boldsymbol{x})$ is unknown, but Hyvärinen's score matching approach allows us to optimize the model's score function without explicitly computing $s_d(\boldsymbol{x})$. This is achieved by rewriting the loss in a form that depends only on the model's score function and its derivatives, which can be computed directly from the energy function $E_\theta(\boldsymbol{x})$.

## Hyvärinen's Score Matching Loss

Hyvärinen showed that the score matching loss can be rewritten as:

$$
\mathcal{L}(\theta) = \mathbb{E}_{p_d(\boldsymbol{x})} \left[ \text{tr} \left( \nabla_{\boldsymbol{x}} s_\theta(\boldsymbol{x}) \right) + \frac{1}{2} \| s_\theta(\boldsymbol{x}) \|^2 \right]
$$

where $\text{tr}(\cdot)$ denotes the trace of a matrix. This form of the loss depends only on the model's score function and its derivatives, eliminating the need to compute the data score function explicitly.


## Proof of Hyvärinen's Score Matching Loss


- For the proof, one typically starts with the original score matching loss and expands the terms within the expectation

$$
\begin{aligned}
\mathcal{L}(\theta) &= \frac{1}{2} \mathbb{E}_{p_d(\boldsymbol{x})} \left[ \| s_\theta(\boldsymbol{x}) - s_d(\boldsymbol{x}) \|^2 \right] \\
&= \frac{1}{2} \mathbb{E}_{p_d(\boldsymbol{x})} \left[ \| s_\theta(\boldsymbol{x}) \|^2 - 2 s_\theta(\boldsymbol{x})^\top s_d(\boldsymbol{x}) + \| s_d(\boldsymbol{x}) \|^2 \right] \\
&= \frac{1}{2} \mathbb{E}_{p_d(\boldsymbol{x})} \left[ \| s_\theta(\boldsymbol{x}) \|^2 \right] - \mathbb{E}_{p_d(\boldsymbol{x})} \left[ s_\theta(\boldsymbol{x})^\top s_d(\boldsymbol{x}) \right] + \text{const}
\end{aligned}
$$

The last term $\text{const} = \frac{1}{2} \mathbb{E}_{p_d(\boldsymbol{x})} \left[ \| s_d(\boldsymbol{x}) \|^2 \right]$ is independent of the model parameters $\theta$ and can be ignored during training.

- The middle term can be re-written as the following integral: 

$$
\mathbb{E}_{p_d(\boldsymbol{x})} \left[ s_\theta(\boldsymbol{x})^\top s_d(\boldsymbol{x}) \right] = \int p_d(\boldsymbol{x}) s_\theta(\boldsymbol{x})^\top s_d(\boldsymbol{x}) \, d\boldsymbol{x}
$$

- Using the chain rule of derivative for the log function we can write: 

$$
s_d(\boldsymbol{x}) = \nabla_{\boldsymbol{x}} \log p_d(\boldsymbol{x}) = \frac{\nabla_{\boldsymbol{x}} p_d(\boldsymbol{x})}{p_d(\boldsymbol{x})}
$$

- Substituting this back into the middle term, we get:

$$
\mathbb{E}_{p_d(\boldsymbol{x})} \left[ s_\theta(\boldsymbol{x})^\top s_d(\boldsymbol{x}) \right] = \int s_\theta(\boldsymbol{x})^\top \nabla_{\boldsymbol{x}} p_d(\boldsymbol{x}) \, d\boldsymbol{x}
$$

- Since the term inside the integral is a dot-product of two vectors, we can re-write it as a sum over the individual components, and interchange the integral and the sum.

$$
\int s_\theta(\boldsymbol{x})^\top \nabla_{\boldsymbol{x}} p_d(\boldsymbol{x}) \, d\boldsymbol{x} = \sum_i \int s_{\theta,i}(\boldsymbol{x}) \frac{\partial p_d(\boldsymbol{x})}{\partial x_i} \, d\boldsymbol{x}
$$

- This reduces to an integral over each individual dimension of the data vector, allowing us to apply integration by parts to each term separately. Let's compute the i-th integralterm explicitly. 

$$
\int s_{\theta,i}(\boldsymbol{x}) \frac{\partial p_d(\boldsymbol{x})}{\partial x_i} \, d\boldsymbol{x} = \left[ s_{\theta,i}(\boldsymbol{x}) p_d(\boldsymbol{x}) \right]_{x_i=-\infty}^{x_i=\infty} - \int p_d(\boldsymbol{x}) \frac{\partial s_{\theta,i}(\boldsymbol{x})}{\partial x_i} \, d\boldsymbol{x}
$$
1
Assuming the boundary term vanishes [**WHAT! WHY? HOW?!**: Need to come back to this], we get:

$$
\int s_{\theta,i}(\boldsymbol{x}) \frac{\partial p_d(\boldsymbol{x})}{\partial x_i} \, d\boldsymbol{x} = - \int p_d(\boldsymbol{x}) \frac{\partial s_{\theta,i}(\boldsymbol{x})}{\partial x_i} \, d\boldsymbol{x} = - \mathbb{E}_{p_d(\boldsymbol{x})} \left[ \frac{\partial s_{\theta,i}(\boldsymbol{x})}{\partial x_i} \right]
$$

- Substituting this result back into the sum over all dimensions, we get:

$$
\mathbb{E}_{p_d(\boldsymbol{x})} \left[ s_\theta(\boldsymbol{x})^\top s_d(\boldsymbol{x}) \right] = - \sum_i \mathbb{E}_{p_d(\boldsymbol{x})} \left[ \frac{\partial s_{\theta,i}(\boldsymbol{x})}{\partial x_i} \right] = - \mathbb{E}_{p_d(\boldsymbol{x})} \left[ \nabla_{\boldsymbol{x}} \cdot s_\theta(\boldsymbol{x}) \right]
$$

- Now substituting this result back into the original loss function, we get:

$$
\mathcal{L}(\theta) = \frac{1}{2} \mathbb{E}_{p_d(\boldsymbol{x})} \left[ \| s_\theta(\boldsymbol{x}) \|_2^2 \right] + \mathbb{E}_{p_d(\boldsymbol{x})} \left[ \nabla_{\boldsymbol{x}} \cdot s_\theta(\boldsymbol{x}) \right]
$$


## Intuition Behind Hyvärinen's Score Matching Loss (TODO)

The Hyvärinen's score matching loss consists of two main components: the magnitude term and the negative divergence term.

Each of them is an expectation over the data distribution, capturing different aspects of the model's score function.

- Magnitude term: In regions of high density under the data distribution, the magnitude term encourages the model's score function to have a small norm, preventing it from growing too large.

- Negative Divergence term: ???

##  Score Function for Langevin Dynamics Sampling (TODO)

- Use of the Score Function for Langevin Dynamics based sampling.