# Denoising Score Matching

## Resources: 

- [Hyvärinen, A. (2005). Estimation of non-normalized statistical models by score matching.](https://jmlr.org/papers/volume6/hyvarinen05a/hyvarinen05a.pdf)
- [Vincent et al. (2008). Extracting and composing robust features with denoising autoencoders.](https://www.cs.toronto.edu/~larocheh/publications/icml-2008-denoising-autoencoders.pdf)
- [Vincent, P. (2011). A connection between score matching and denoising autoencoders.](https://proceedings.mlr.press/v15/vincent11a.html)


## Overview: 

Denoising score matching is a technique used to train models to approximate the score function of a data distribution by introducing a small perturbation to the data and then learning to predict the score of the perturbed data. This approach circumvents the intractability of computing the score of the original data distribution directly.

## Score Matching Loss

The score matching loss for a given data distribution $p_d(\boldsymbol{x})$ and a model score function $s_\phi(\boldsymbol{x})$ is defined as:

$$
\mathcal{L}_{\text{SM}}(\phi) = \frac{1}{2} \mathbb{E}_{\boldsymbol{x} \sim p_d(\boldsymbol{x})} \left[ \left\| s_\phi(\boldsymbol{x}) - \nabla_{\boldsymbol{x}} \log p_d(\boldsymbol{x}) \right\|_2^2 \right]
$$

The central challenge in score matching is that it requires computing the gradient of the log-density of the data distribution, $\nabla_{\boldsymbol{x}} \log p_d(\boldsymbol{x})$, which is intractable since the form of $p_d(\boldsymbol{x})$ iself is unknown.

## Perturbing the Data Distribution

- **Goal:** To get a tractable form of the score matching loss by perturbing the data distribution.

Let us introduce a new random variable $\boldsymbol{y}$ that is a perturbed version of the original data $\boldsymbol{x}$, defined by a known and computationally tractable conditional distribution $p(\boldsymbol{y}|\boldsymbol{x})$.

The marginal distribution of the perturbed random variable is given by

$$
p (\boldsymbol{y}) = \int p(\boldsymbol{y}|\boldsymbol{x}) p_d(\boldsymbol{x}) d\boldsymbol{x}
$$


We further assume the conditional distribution is Gaussian with variance $\sigma^2\mathbf{I}$, i.e.,
$$
p(\boldsymbol{y}|\boldsymbol{x}) = \mathcal{N}(\boldsymbol{y}; \alpha \boldsymbol{x},\sigma^2 \mathbf{I})
$$

By Tweedie's formula, the expected value of the clean data given the perturbed sample $\boldsymbol{y}$ is

$$
\mathbb{E}[\boldsymbol{x}|\boldsymbol{y}]_{p(\boldsymbol{x}|\boldsymbol{y})} = \frac{1}{\alpha} \left( \boldsymbol{y} + \sigma^2 \nabla_{\boldsymbol{y}} \log p(\boldsymbol{y}) \right)
$$

The expected value of the posterior distribution is a denoising estimate for the clean data given the perturbed sample. It can be interpreted as the average over all possible clean samples that produced the perturbed sample $\boldsymbol{y}$. The proof for Tweedie's formula is presented in Appendix A.

-----
by minimizing the loss

$$
\mathcal{L}_{\text{SM}}(\phi) = \frac{1}{2} \mathbb{E}_{\tilde{\boldsymbol{x}} \sim p(\tilde{\boldsymbol{x}})} \left[ \left\| s_\phi(\tilde{\boldsymbol{x}}) - \nabla_{\tilde{\boldsymbol{x}}} \log p(\tilde{\boldsymbol{x}}) \right\|_2^2 \right]
$$

This by itself does not solve the intractability problem, because computing $\nabla_{\tilde{\boldsymbol{x}}} \log p(\tilde{\boldsymbol{x}})$ still requires knowledge of the marginal perturbed distribution $p(\tilde{\boldsymbol{x}})$, which in turn involves an integral over the unknown data distribution $p_d(\boldsymbol{x})$.

It also begs the question of how closely the score of the perturbed distribution approximates the score of the original data distribution, which will be addressed in the subsequent sections.

However, Vincent's Theorem showed that minimizing the loss to approximate the score function of the conditional distribution $p(\tilde{\boldsymbol{x}}|\boldsymbol{x})$ is mathematically equivalent (upto an additive constant) to minimizing the loss for the marginal perturbed distribution $p(\tilde{\boldsymbol{x}})$. The equivalent loss is known as the denoising score matching loss and is given by:

$$
\mathcal{L}_{\text{DSM}}(\phi) = \frac{1}{2} \mathbb{E}_{\boldsymbol{x} \sim p_d(\boldsymbol{x})} \mathbb{E}_{\tilde{\boldsymbol{x}} \sim p(\tilde{\boldsymbol{x}}|\boldsymbol{x})} \left[ \left\| s_\phi(\tilde{\boldsymbol{x}}) - \nabla_{\tilde{\boldsymbol{x}}} \log p(\tilde{\boldsymbol{x}}|\boldsymbol{x}) \right\|_2^2 \right]
$$

Note: The two expectations in the denoising score matching loss are over the data distribution $p_d(\boldsymbol{x})$ and the conditional distribution $p(\tilde{\boldsymbol{x}}|\boldsymbol{x})$, respectively. This formulation allows us to compute the loss without needing the intractable marginal distribution $p(\tilde{\boldsymbol{x}})$.

Essentially the theorem proves that 

$$
\mathcal{L}_{\text{SM}}(\phi) = \mathcal{L}_{\text{DSM}}(\phi) + C
$$

where the constant term $C$ does not depend on the model parameters $\phi$.


## TODO: Proof of Vincent's Theorem

## TODO: Proof that score of marginal perturbed distribution is approximately equal to the score of original data distribution

- Assumption: The perturbation introduced by $p(\tilde{\boldsymbol{x}}|\boldsymbol{x})$ is small, so that the score of the perturbed distribution $p(\tilde{\boldsymbol{x}})$ is approximately equal to the score of the original distribution $p_d(\boldsymbol{x})$.

- Maybe Tweedie's formula can give a more precise relationship between the score of the perturbed distribution and the score of the original data distribution.

## Approximation of the Score of the Conditional Distribution

Typically we choose the conditional distribution $p(\tilde{\boldsymbol{x}}|\boldsymbol{x})$ to be a Gaussian distribution with small variance, i.e.,

$$
p(\tilde{\boldsymbol{x}}|\boldsymbol{x}) = \mathcal{N}(\tilde{\boldsymbol{x}}; \boldsymbol{x}, \sigma^2 \mathbf{I})
$$

where $\sigma^2$ is small. In this case, the score function of the conditional distribution has a closed-form expression given by:

$$
\nabla_{\tilde{\boldsymbol{x}}} \log p(\tilde{\boldsymbol{x}}|\boldsymbol{x}) = - \frac{1}{\sigma^2} (\tilde{\boldsymbol{x}} - \boldsymbol{x})
$$

In this case, $\tilde{\boldsymbol{x}}$ is a noisy version of $\boldsymbol{x}$, i.e., $\tilde{\boldsymbol{x}} = \boldsymbol{x} + \sigma \boldsymbol{\epsilon}$ with $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I})$. The score function can then be re-written in terms of the noise $\boldsymbol{\epsilon}$ as:

$$
\nabla_{\tilde{\boldsymbol{x}}} \log p(\tilde{\boldsymbol{x}}|\boldsymbol{x}) = - \frac{\boldsymbol{\epsilon}}{\sigma} 
$$

Substituting this back into the denoising score matching loss, we get:

$$
\mathcal{L}_{\text{DSM}}(\phi) = \frac{1}{2} \mathbb{E}_{\boldsymbol{x} \sim p_d(\boldsymbol{x})} \mathbb{E}_{\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I})} \left[ \left\| s_\phi(\boldsymbol{x} + \sigma \boldsymbol{\epsilon}) + \frac{\boldsymbol{\epsilon}}{\sigma} \right\|_2^2 \right]
$$


## Appendix A: Proof of Tweedie's Formula 


- [Tweedie's Formula and selection bias](https://efron.ckirby.su.domains/papers/2011TweediesFormula.pdf)
- [TWEEDIE’S FORMULAE AND DIFFUSION GENERATIVE MODELS
BEYOND GAUSSIAN](https://www.columbia.edu/~wt2319/Tweedie.pdf)

We will now present a basic statement and proof of Tweedie's formula.

We start with an unknown data distribution $p(\boldsymbol{x})$ and a known conditional distribution $p(\boldsymbol{y}|\boldsymbol{x})$ that models the perturbation process. The marginal distribution of the perturbed random variable is then given by:

$$
p(\boldsymbol{y}) = \int p(\boldsymbol{y}|\boldsymbol{x}) p_d(\boldsymbol{x}) d\boldsymbol{x}
$$

Using the log-derivative trick, the score of the marginal density can be written as:

$$
\nabla_{\boldsymbol{y}} \log p(\boldsymbol{y}) = \frac{\nabla_{\boldsymbol{y}} p(\boldsymbol{y})}{p(\boldsymbol{y})} = \frac{1}{p(\boldsymbol{y})} \int \nabla_{\boldsymbol{y}} p(\boldsymbol{y}|\boldsymbol{x}) p_d(\boldsymbol{x}) d\boldsymbol{x}
$$

Tweedie's formula further assumes that the conditional distribution is Gaussian:

$$
p(\boldsymbol{y}|\boldsymbol{x}) = \mathcal{N}(\boldsymbol{y}; \alpha \boldsymbol{x}, \sigma^2 \mathbf{I})
$$

with parameters $\alpha$ and $\sigma^2$.

The gradient of the conditional Gaussian density with respect to $\boldsymbol{y}$ is given by:

$$
\nabla_{\boldsymbol{y}} p(\boldsymbol{y}|\boldsymbol{x}) = - \frac{1}{\sigma^2} (\boldsymbol{y} - \alpha \boldsymbol{x}) p(\boldsymbol{y}|\boldsymbol{x})
$$

Substituting this into the expression for the score of the marginal density, we get:

$$
\nabla_{\boldsymbol{y}} \log p(\boldsymbol{y}) = \frac{1}{p(\boldsymbol{y})} \int - \frac{1}{\sigma^2} (\boldsymbol{y} - \alpha \boldsymbol{x}) p(\boldsymbol{y}|\boldsymbol{x}) p(\boldsymbol{x}) d\boldsymbol{x} = - \frac{1}{\sigma^2} \left( \boldsymbol{y} - \alpha \mathbb{E}[\boldsymbol{x}|\boldsymbol{y}] \right)
$$

By Bayes Theorem, we have the following relation

$$
p(\boldsymbol{y}|\boldsymbol{x}) p(\boldsymbol{x}) = p(\boldsymbol{x}|\boldsymbol{y}) p(\boldsymbol{y})
$$

Substituting this into the expression for the score of the marginal density, we get:

$$
\nabla_{\boldsymbol{y}} \log p(\boldsymbol{y}) = \frac{1}{p(\boldsymbol{y})} \int - \frac{1}{\sigma^2} (\boldsymbol{y} - \alpha \boldsymbol{x}) p(\boldsymbol{x}|\boldsymbol{y}) p(\boldsymbol{y}) d\boldsymbol{x}
$$

The term $p(\boldsymbol{y})$ can come out of the integral since it does not depend on $\boldsymbol{x}$ and cancels out with the denominator, leaving us with:

$$
\nabla_{\boldsymbol{y}} \log p(\boldsymbol{y}) = \int - \frac{1}{\sigma^2} (\boldsymbol{y} - \alpha \boldsymbol{x}) p(\boldsymbol{x}|\boldsymbol{y}) d\boldsymbol{x}
$$

Expanding the terms in the integral, we get:

$$
\nabla_{\boldsymbol{y}} \log p(\boldsymbol{y}) = - \frac{1}{\sigma^2} \left( \boldsymbol{y} \int p(\boldsymbol{x}|\boldsymbol{y}) d\boldsymbol{x} - \alpha \int \boldsymbol{x} p(\boldsymbol{x}|\boldsymbol{y}) d\boldsymbol{x} \right) = - \frac{1}{\sigma^2} \left( \boldsymbol{y} - \alpha \mathbb{E}[\boldsymbol{x}|\boldsymbol{y}] \right)
$$

Since $\int p(\boldsymbol{x}|\boldsymbol{y}) d\boldsymbol{x} = 1$, the first term simplifies to $\boldsymbol{y}$, leading to the final expression. After rearranging the terms we get

$$
\mathbb{E}[\boldsymbol{x}|\boldsymbol{y}] = \frac{1}{\alpha} \left( \boldsymbol{y} + \sigma^2 \nabla_{\boldsymbol{y}} \log p(\boldsymbol{y}) \right)
$$

### (TODO): Basic Statement and Proof of Tweedie's Formula:


### (TODO) (Optional) Extensions to Higher-Order Moments

### (TODO) (Optional) Mean Squared Error Interpretation of Tweedie's Formula

- Explore the links to Kalman filtering and Bayesian estimation, where similar ideas of updating estimates based on noisy observations are used.
- Look into Sequential Data Assimilation, where similar ideas of updating estimates based on noisy observations are used.




## Generalized Score Matching (TODO)










