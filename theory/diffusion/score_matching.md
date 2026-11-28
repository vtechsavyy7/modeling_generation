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

## Training EBMs through Score Matching

For an energy-based model (EBM) the probability density function is defined as:

$$
p(\boldsymbol{x}) = \frac{\exp(-E(\boldsymbol{x}))}{Z}
$$

where $E(\boldsymbol{x})$ is the energy function and $Z$ is the normalizing constant. The score function for an EBM is then:

$$
s(\boldsymbol{x}) = \nabla_{\boldsymbol{x}} \log p(\boldsymbol{x}) = -\nabla_{\boldsymbol{x}} E(\boldsymbol{x})
$$

Notice that the normalizing constant $Z$ does not appear in the score function, making it feasible to train EBMs using score matching.

One way to train EBMs using score matching is to minimize the expected squared difference between the model's score function and the data score function:

$$
\mathcal{L}(\theta) = \frac{1}{2} \mathbb{E}_{p_{\text{data}}(\boldsymbol{x})} \left[ \| s_\theta(\boldsymbol{x}) - s_{\text{data}}(\boldsymbol{x}) \|^2 \right]
$$

where $s_\theta(\boldsymbol{x}) = -\nabla_{\boldsymbol{x}} E_\theta(\boldsymbol{x})$ is the model's score function and $s_{\text{data}}(\boldsymbol{x})$ is the score function of the data distribution.

The data score function $s_{\text{data}}(\boldsymbol{x})$ is typically unknown, but Hyvärinen's score matching approach allows us to optimize the model's score function without explicitly computing $s_{\text{data}}(\boldsymbol{x})$. This is achieved by rewriting the loss in a form that depends only on the model's score function and its derivatives, which can be computed directly from the energy function $E_\theta(\boldsymbol{x})$.

## Hyvärinen's Score Matching Loss

Hyvärinen showed that the score matching loss can be rewritten as:

$$
\mathcal{L}(\theta) = \mathbb{E}_{p_{\text{data}}(\boldsymbol{x})} \left[ \text{tr} \left( \nabla_{\boldsymbol{x}} s_\theta(\boldsymbol{x}) \right) + \frac{1}{2} \| s_\theta(\boldsymbol{x}) \|^2 \right]
$$

where $\text{tr}(\cdot)$ denotes the trace of a matrix. This form of the loss depends only on the model's score function and its derivatives, eliminating the need to compute the data score function explicitly.


## Proof of Hyvärinen's Score Matching Loss (TODO)


- Proof that the Score Matching loss can be reduced to terms involving only the score function and its derivatives
  - Uses integration by parts and properties of the score function.


## Intuition Behind Hyvärinen's Score Matching Loss (TODO)

The Hyvärinen's score matching loss consists of two main components: the magnitude term and the negative divergence term.

Each of them is an expectation over the data distribution, capturing different aspects of the model's score function.

- Magnitude term: In regions of high density under the data distribution, the magnitude term encourages the model's score function to have a small norm, preventing it from growing too large.

- Negative Divergence term: ???

##  Score Function for Langevin Dynamics Sampling (TODO)

- Use of the Score Function for Langevin Dynamics based sampling.