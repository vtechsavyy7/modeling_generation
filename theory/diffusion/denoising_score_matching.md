# Denoising Score Matching

The score matching loss is used to train models to match the score function of a data distribution.

## Resources: 

- [Hyvärinen, A. (2005). Estimation of non-normalized statistical models by score matching.](https://jmlr.org/papers/volume6/hyvarinen05a/hyvarinen05a.pdf)
- [Vincent et al. (2008). Extracting and composing robust features with denoising autoencoders.](https://www.cs.toronto.edu/~larocheh/publications/icml-2008-denoising-autoencoders.pdf)
- [Vincent, P. (2011). A connection between score matching and denoising autoencoders.](https://proceedings.mlr.press/v15/vincent11a.html)


## Score Matching Loss

The score matching loss for a given data distribution $p_d(\boldsymbol{x})$ and a model score function $s_\phi(\boldsymbol{x})$ is defined as:

$$
\mathcal{L}_{\text{SM}}(\phi) = \frac{1}{2} \mathbb{E}_{\boldsymbol{x} \sim p_d(\boldsymbol{x})} \left[ \left\| s_\phi(\boldsymbol{x}) - \nabla_{\boldsymbol{x}} \log p_d(\boldsymbol{x}) \right\|_2^2 \right]
$$

The central challenge in score matching is that it requires computing the gradient of the log-density of the data distribution, $\nabla_{\boldsymbol{x}} \log p_d(\boldsymbol{x})$, which is intractable since the form of $p_d(\boldsymbol{x})$ is unknown.

## Perturbing the Data Distribution

- Goal: To get a tractable form of the score matching loss by perturbing the data distribution.

Vincent (2011) proposed perturbing the data distribution via a known conditional distribution $p(\tilde{\boldsymbol{x}}|\boldsymbol{x})$ and then approximating the score function of the marginal perturbed distribution.

$$
p (\tilde{\boldsymbol{x}}) = \int p(\tilde{\boldsymbol{x}}|\boldsymbol{x}) p_d(\boldsymbol{x}) d\boldsymbol{x}
$$

by minimizing the loss

$$
\mathcal{L}_{\text{SM}}(\phi) = \frac{1}{2} \mathbb{E}_{\tilde{\boldsymbol{x}} \sim p(\tilde{\boldsymbol{x}})} \left[ \left\| s_\phi(\tilde{\boldsymbol{x}}) - \nabla_{\tilde{\boldsymbol{x}}} \log p(\tilde{\boldsymbol{x}}) \right\|_2^2 \right]
$$

This by itself does not solve the intractability problem, because computing $\nabla_{\tilde{\boldsymbol{x}}} \log p(\tilde{\boldsymbol{x}})$ still requires knowledge of the marginal perturbed distribution $p(\tilde{\boldsymbol{x}})$, which involves an integral over the unknown data distribution $p_d(\boldsymbol{x})$.

However, Vincent's Theorem showed the minimzing the loss the approximate the score function of the conditional distribution $p(\tilde{\boldsymbol{x}}|\boldsymbol{x})$ is mathematically equivalent (upto an additive constant) to minimizing the loss for the marginal perturbed distribution $p(\tilde{\boldsymbol{x}})$. The equivalent loss is known as the denoising score matching loss and is given by:

$$
\mathcal{L}_{\text{DSM}}(\phi) = \frac{1}{2} \mathbb{E}_{\boldsymbol{x} \sim p_d(\boldsymbol{x})} \mathbb{E}_{\tilde{\boldsymbol{x}} \sim p(\tilde{\boldsymbol{x}}|\boldsymbol{x})} \left[ \left\| s_\phi(\tilde{\boldsymbol{x}}) - \nabla_{\tilde{\boldsymbol{x}}} \log p(\tilde{\boldsymbol{x}}|\boldsymbol{x}) \right\|_2^2 \right]
$$

Note: The two expectations in the denoising score matching loss are over the data distribution $p_d(\boldsymbol{x})$ and the conditional distribution $p(\tilde{\boldsymbol{x}}|\boldsymbol{x})$, respectively. This formulation allows us to compute the loss without needing the intractable marginal distribution $p(\tilde{\boldsymbol{x}})$.

Essentially the theorem peoves that 

$$
\mathcal{L}_{\text{SM}}(\phi) = \mathcal{L}_{\text{DSM}}(\phi) + C
$$

where the constant term $C$ does not depend on the model parameters $\phi$.


## TODO: Proof of Vincent's Theorem

## TODO: Proof that score of perturbed distribution is approximately equal to the score of original distribution

- Assumption: The perturbation introduced by $p(\tilde{\boldsymbol{x}}|\boldsymbol{x})$ is small, so that the score of the perturbed distribution $p(\tilde{\boldsymbol{x}})$ is approximately equal to the score of the original distribution $p_d(\boldsymbol{x})$.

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






