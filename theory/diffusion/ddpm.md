# Denoising Diffusion Probabilistic Models (DDPM)


## Introduction

- Denoising Diffusion Probabilistic Models (DDPMs) are a type of generative model that aim to model complex data distributions by gradually transforming simple noise into structured data. 
- The key idea is to define a forward diffusion process that progressively adds noise to the data, and then learn a reverse denoising process that can recover the original data from noisy observations.

![Forward Diffusion Process](../../theory/images/puppy_forward_diffusion.png)

<p align="center"><i>Figure 1: Step-by-Step noise addition</i></p>

## Problem Formulation

We are given a dataset of samples denoted as $\boldsymbol{x}_0 = \{x^1, x^2, ..., x^N\}$, where each $x^i$ is a high-dimensional data sample (Eg: Images, Audio Clips, Video Clips, Robot Trajectories etc).

All these samples are assumed to be drawn independently from some underlying data distribution. The true form of the underlying distribution is unknown, but let us assume that it can be represented by a probability density function $p(\boldsymbol{x}_0)$. The subscript $0$ indicates that this is the original, uncorrupted data.

Let's introduce latent variables of the same dimensionality as the data, and denote them as $\boldsymbol x_{1:T} = \{\boldsymbol x_1, \boldsymbol x_2, ..., \boldsymbol x_T\}$. Then the joint distribution over the observed data and the latent variables can be written as $p_\phi(\boldsymbol{x}_{0:T})$, where $\phi$ represents the parameters of the distribution that we want to learn.

DDPM's model the original data distribution as the marginal over the joint distribution of the observed data and the latent variables:

$$
p_{\phi}(\boldsymbol{x}_0) = \int p_\phi(\boldsymbol{x}_{0:T}) \, d\boldsymbol x_{1:T}
$$

where $\boldsymbol x_{1:T}$ are the latent variables.

![DDPM Schematic](../images/markov_chain.png)
<p align="center"><i>Figure 2: DDPM Markov Chain Schematic</i></p>

**Markov Chain Assumption**: Diffusion models make the assumption that the joint distribution over the observed data and the latent variables can be factorized as a Markov chain:

$$
p_\phi(\boldsymbol{x}_{0:T}) = p(\boldsymbol{x}_T) \prod_{t=1}^{T} p_\phi(\boldsymbol{x}_{t-1} | \boldsymbol{x}_t)
$$

The Markov Chain starts from a prior distribution over the final latent variable $\boldsymbol x_T$, which is chosen to be a standard Gaussian:

$$
p(\boldsymbol x_T) = \mathcal{N}(\boldsymbol x_T; \boldsymbol{0}, \boldsymbol{I})
$$

*Notice* that the Markov chain is defined in the reverse direction, starting from $\boldsymbol x_T$ and moving towards $\boldsymbol x_0$.

The Markov chain assumption in DDPM's was inspired by a similar assumption made in non-equilibrium statistical physics and 
sequential Monte Carlo methods. That's where the name *Diffusion Probabilistic Models* comes from. ([Sohl-Dickstein et al., 2015](https://arxiv.org/abs/1503.03585))

A further modeling assumption that is made is that the conditional distrbutions $p_\phi(\boldsymbol x_{t-1} | \boldsymbol x_t)$ are Gaussian distributions with mean and variance that are functions of $\boldsymbol x_t$ and the time step $t$:

$$
p_\phi(\boldsymbol x_{t-1} | \boldsymbol x_t) = \mathcal{N}(\boldsymbol x_{t-1}; \mu_\phi(\boldsymbol x_t, t), \Sigma_\phi(\boldsymbol x_t, t))
$$

Both $\mu_\phi(\boldsymbol x_t, t)$ and $\Sigma_\phi(\boldsymbol x_t, t)$ are parameterized by neural networks and will be learned during training.

## Maximum Likelihood Estimation

The log-likelihood of the original, uncorrupted data under the model is given by:

$$
\log p_\phi(\boldsymbol x_0) = \log \int p_\phi(\boldsymbol x_{0:T}) \, d\boldsymbol x_{1:T}
$$

Using the Markov chain factorization of the joint distribution, we can rewrite this as:

$$
\log p_\phi(\boldsymbol x_0) = \log \int p_\phi(\boldsymbol x_T) \prod_{t=1}^{T} p_\phi(\boldsymbol x_{t-1} | \boldsymbol x_t) \, d\boldsymbol x_{1:T}
$$

<img src="../images/intractable.jpeg" alt="Jensen's Inequality" width="200" align="right">

This integral is **intractable!!!**. Such intractable integrals often arise in different Generative Models is (imho) one of the central challenges in probabilistic modeling. The different generative modeling techniques essentially differ in how they deal with this intractability.
</br>

The authors in DDPM use a Variational Inference approach. They introduce a variational distribution $q(\boldsymbol x_{1:T}|\boldsymbol x_0)$ of a known-form to approximate the true posterior over the latent variables.

We can multiply and divide the joint distribution by the variational posterior distribution inside the logarithm to obtain:

$$
\log p_\phi(\boldsymbol x_0) = \log \int q(\boldsymbol x_{1:T}|\boldsymbol x_0) \frac{p_\phi(\boldsymbol x_{0:T})}{q(\boldsymbol x_{1:T}|\boldsymbol x_0)} \, d\boldsymbol x_{1:T} = \log \mathbb{E}_{q} \left[ \frac{p_\phi(\boldsymbol x_{0:T})}{q(\boldsymbol x_{1:T}|\boldsymbol x_0)} \right]
$$
</br>

<img src="../images/jensen.jpeg" alt="Jensen's Inequality" height="150" width="150" align="right">

Jensen's inequality states that for any random variable $X$. 

$$
\log \mathbb{E}[X] \geq \mathbb{E}[\log X]
$$

</br></br>

Applying this to the above equation we get the variational lower bound $\mathcal{L}$ on the log-likelihood:

$$
\log p_\phi(\boldsymbol x_0) \geq \mathcal{L} = \mathbb{E}_{q} \left[ \log \frac{p_\phi(\boldsymbol x_{0:T})}{q(\boldsymbol x_{1:T}|\boldsymbol x_0)} \right]
$$

Our objective now is to maximize the variational lower bound $\mathcal{L}$ with respect to the model parameters $\phi$.

## Forward Diffusion Process

One of the key distinguishing features of DDPMs compared to other latent variable models is that the approximate posterior $q(\boldsymbol x_{1:T}|\boldsymbol x_0)$ is defined as a fixed (non-learned) Markov chain of Gaussian transitions:

$$
q(\boldsymbol x_t|\boldsymbol x_{t-1}) = \mathcal{N}(\boldsymbol x_t; \sqrt{1-\beta_t} \boldsymbol x_{t-1}, \beta_t \boldsymbol{I})
$$

where $\beta_t$ is a variance schedule that controls the amount of noise added at each time step. This Markov chain is called the *Forward Diffusion Process*  and is fixed, meaning it is not learned during training.


In practice this means that given $\boldsymbol x_{t-1}$ we can generate a sample of $\boldsymbol x_t$ by adding Gaussian noise as follows:

$$
\boldsymbol x_t = \sqrt{1-\beta_t} \cdot \boldsymbol x_{t-1} + \sqrt{\beta_t} \cdot  \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(0, \boldsymbol{I})
$$

The Forward Diffusion Process has the following important properties:

### Property 1: Direct Sampling

Let $\alpha_t = 1 - \beta_t$, then the forward sampling is given by:

$$
\boldsymbol{x}_t  = \sqrt{\alpha_t} \cdot \boldsymbol{x}_{t-1} + \sqrt{1-\alpha_t} \cdot \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(0, \boldsymbol{I})
$$

Let's start with the first two steps of the forward process to understand how the variance evolves. For $t=1$, we have:

$$
\boldsymbol{x}_1 = \sqrt{\alpha_1} \cdot \boldsymbol{x}_0 + \sqrt{1-\alpha_1} \cdot \boldsymbol{\epsilon}_1, \quad \boldsymbol{\epsilon}_1 \sim \mathcal{N}(0, \boldsymbol{I})
$$

For $t=2$, we have:

$$
\boldsymbol{x}_2 = \sqrt{\alpha_2} \cdot \boldsymbol{x}_1 + \sqrt{1-\alpha_2} \cdot \boldsymbol{\epsilon}_2, \quad \boldsymbol{\epsilon}_2 \sim \mathcal{N}(0, \boldsymbol{I})
$$

Substituting $\boldsymbol{x}_1$ into the expression for $\boldsymbol{x}_2$, we get:

$$
\boldsymbol{x}_2 = \sqrt{\alpha_2} \left( \sqrt{\alpha_1} \cdot \boldsymbol{x}_0 + \sqrt{1-\alpha_1} \cdot \boldsymbol{\epsilon}_1 \right) + \sqrt{1-\alpha_2} \cdot \boldsymbol{\epsilon}_2
$$

Simplifying, we have:

$$
\boldsymbol{x}_2 = \sqrt{\alpha_2 \alpha_1} \cdot \boldsymbol{x}_0 + \sqrt{\alpha_2 (1-\alpha_1)} \cdot \boldsymbol{\epsilon}_1 + \sqrt{1-\alpha_2} \cdot \boldsymbol{\epsilon}_2
$$

The last two terms represent the sum of two independent Gaussian variables each with zero mean and variances $\alpha_2 (1-\alpha_1)$ and $1-\alpha_2$, respectively.
The sum of two independent Gaussian variables is also Gaussian, with variance equal to the sum of their individual variances. Therefore, the combined variance of the last two terms is:

$$
\text{Combined-Var}= \alpha_2 (1-\alpha_1) + (1-\alpha_2) = 1 - \alpha_2 \alpha_1
$$

Thus, the sample $\boldsymbol{x}_2$ can be obtained directly from $\boldsymbol{x}_0$ as:

$$
\boldsymbol{x}_2 = \sqrt{\alpha_2 \alpha_1} \cdot \boldsymbol{x}_0 + \sqrt{1 - \alpha_2 \alpha_1} \cdot \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(0, \boldsymbol{I})
$$

By repeating this process for any time step $t$, we can express $\boldsymbol{x}_t$ directly in terms of $\boldsymbol{x}_0$ as:

$$
\boldsymbol{x}_t = \sqrt{\alpha_t \alpha_{t-1} \cdots \alpha_1} \cdot \boldsymbol{x}_0 + \sqrt{1 - \alpha_t \alpha_{t-1} \cdots \alpha_1} \cdot \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(0, \boldsymbol{I})
$$

Let $\bar\alpha_t = \alpha_t \alpha_{t-1} \cdots \alpha_1$. Then we can rewrite the expression for $\boldsymbol{x}_t$ as:

$$
\boldsymbol{x}_t = \sqrt{\bar\alpha_t} \cdot \boldsymbol{x}_0 + \sqrt{1 - \bar\alpha_t} \cdot \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(0, \boldsymbol{I})
$$


### Property 2: Bounded Variance (when $0 < \alpha_t, \beta_t < 1$)

Since $0 < \alpha_t , \beta_t < 1$, the cumulative products $\bar{\alpha}_t$ satisfy $0 < \bar{\alpha}_t < 1$. This ensures that the variance of $\boldsymbol{x}_t$ remains bounded as the process evolves.

$$
\text{Var}[\boldsymbol{x}_t] = \bar{\alpha}_t \text{Var}[\boldsymbol{x}_0] + (1 - \bar{\alpha}_t) \text{Var}[\boldsymbol{\epsilon}] = \bar{\alpha}_t \text{Var}[\boldsymbol{x}_0] + (1 - \bar{\alpha}_t)
$$

Thus, the variance does not collapse or explode as the process progresses.

### Property 3: Convergence to Standard Gaussian

Since $0 < \alpha_t < 1$, the cumulative product $\bar{\alpha}_t$ tends to zero as $t$ increases. Consequently, the contribution of the original data $\boldsymbol{x}_0$ diminishes, and the noise term dominates:

$$
\boldsymbol{x}_t \approx \sqrt{1 - \bar{\alpha}_t} \cdot \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(0, \boldsymbol{I})
$$

As $t \to \infty$, $\bar{\alpha}_t \to 0$, and we have:

$$
\lim_{t \to \infty} \boldsymbol x_t \sim \mathcal{N}(0, \boldsymbol{I})
$$

Thus, the forward diffusion process converges to a standard Gaussian distribution.


## Simplifying the Variational Lower Bound

Given this factorization, we can rewrite the variational lower bound as a sum of terms corresponding to each time step:

$$
\mathcal{L} = \mathbb{E}_{q} \left[ \log \frac{p_\phi(\boldsymbol{x}_{0:T})}{q(\boldsymbol{x}_{1:T}|\boldsymbol{x}_0)} \right] = \mathbb{E}_{q} \left[ \log p(\boldsymbol{x}_T) + \log \prod_{t=1}^{T} \frac{p_\phi(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t)}{q(\boldsymbol{x}_t|\boldsymbol{x}_{t-1})} \right]
$$

One further expansion that we make is: 

$$
\mathcal{L} = \mathbb{E}_{q} \left[ \log  p(\boldsymbol{x}_T) + \log \left( \prod_{t=2}^{T} \frac{p_\phi(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t)}{q(\boldsymbol{x}_t|\boldsymbol{x}_{t-1})} \cdot \frac{p_\phi(\boldsymbol{x}_0|\boldsymbol{x}_1)}{q(\boldsymbol{x}_1|\boldsymbol{x}_0)} \right) \right]
$$

Let's focus on just the products in the second term of the expectation. Let's denote it as $\mathcal{P}$

$$
\mathcal{P} = \prod_{t=2}^{T} \frac{p_\phi(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t)}{q(\boldsymbol{x}_t|\boldsymbol{x}_{t-1})}
$$

The forward transitions $q(\boldsymbol{x}_t|\boldsymbol{x}_{t-1})$ cannot be directly compared to the reverse transitions $p_\phi(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t)$ because the conditioning is flipped: the forward process conditions on the previous state, while the reverse process conditions on the next state.

### Conditioning Trick: 

A central idea of DDPM's is to condition the forward transitions on the original data $\boldsymbol{x}_0$, and use Bayes rule to express the reverse transitions in terms of the forward transitions:

$$
q(\boldsymbol{x}_{t}|\boldsymbol{x}_{t-1})  = q(\boldsymbol{x}_{t}|\boldsymbol{x}_{t-1}, \boldsymbol{x}_0) = \frac{q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_{t}, \boldsymbol{x}_0) q(\boldsymbol{x}_{t}|\boldsymbol{x}_0)}{q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_0)}
$$

This allows us to relate the reverse process to the known forward process, facilitating the derivation of the variational lower bound.

<u>Note</u>: The equality $q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t) = q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t, \boldsymbol{x}_0)$ holds because the forward process is a Markov chain conditioned on $\boldsymbol{x}_0$, meaning that $\boldsymbol{x}_{t-1}$ is independent of $\boldsymbol{x}_t$ given $\boldsymbol{x}_0$. This is a key property that allows us to express the reverse transitions in terms of the forward transitions and the original data.

Substituting the expression for $q(\boldsymbol{x}_{t}|\boldsymbol{x}_{t-1})$ from above into $\mathcal{P}$, we get:

$$
\mathcal{P} =  \prod_{t=2}^{T} \frac{p_\phi(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t)}{q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_{t}, \boldsymbol{x}_0)} \cdot \frac{q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_0)}{q(\boldsymbol{x}_{t}|\boldsymbol{x}_0)} 
$$

If we expand out the terms in the product it's easy to see that $ q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_0)$ in the numerator of one term cancels with $ q(\boldsymbol{x}_{t}|\boldsymbol{x}_0)$ in the denominator of the next term, leaving only the first and last terms:
$$
\prod_{t=2}^{T} \frac{q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_0)}{q(\boldsymbol{x}_{t}|\boldsymbol{x}_0)} = \frac{q(\boldsymbol{x}_{1}|\boldsymbol{x}_0)}{q(\boldsymbol{x}_{T}|\boldsymbol{x}_0)} 
$$

Thus, 

$$
\mathcal{P} = \prod_{t=2}^{T} \frac{p_\phi(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t)}{q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_{t}, \boldsymbol{x}_0)} \cdot \frac{q(\boldsymbol{x}_{1}|\boldsymbol{x}_0)}{q(\boldsymbol{x}_{T}|\boldsymbol{x}_0)}
$$

Substituting $\mathcal{P}$ back into the expression for $\mathcal{L}$ we get:

$$
\mathcal{L} = \mathbb{E}_{q} \left[ \log  p(\boldsymbol{x}_T) + \log \left( \prod_{t=2}^{T} \frac{p_\phi(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t)}{q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_{t}, \boldsymbol{x}_0)} \cdot \frac{q(\boldsymbol{x}_{1}|\boldsymbol{x}_0)}{q(\boldsymbol{x}_{T}|\boldsymbol{x}_0)} \cdot \frac{p(\boldsymbol{x}_0|\boldsymbol{x}_1)}{q(\boldsymbol{x}_1|\boldsymbol{x}_0)} \right) \right]
$$

Notice that the term $q(\boldsymbol{x}_1|\boldsymbol{x}_0)$ cancels out, simplifying the expression for $\mathcal{L}$.

$$
\mathcal{L} = \mathbb{E}_{q} \left[ \log  p(\boldsymbol{x}_T) + \log \left( \prod_{t=2}^{T} \frac{p_\phi(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t)}{q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_{t}, \boldsymbol{x}_0)} \cdot \frac{p(\boldsymbol{x}_0|\boldsymbol{x}_1)}{q(\boldsymbol{x}_T|\boldsymbol{x}_0)} \right) \right]
$$

Now taking the logarithm of the product, we can rewrite it as a sum of logarithms:

$$
\mathcal{L} = \mathbb{E}_{q} \left[ \log  p(\boldsymbol{x}_T) + \sum_{t=2}^{T} \log \frac{p_\phi(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t)}{q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_{t}, \boldsymbol{x}_0)} + \log p_\phi(\boldsymbol{x}_0|\boldsymbol{x}_1) - \log q(\boldsymbol{x}_T|\boldsymbol{x}_0) \right]
$$

The first and the fourth term can be combined into a single logarithm, to give a more compact expression

$$
\mathcal{L} = \mathbb{E}_{q} \left[ \sum_{t=2}^{T} \log \frac{p_\phi(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t)}{q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_{t}, \boldsymbol{x}_0)} + \log p_\phi(\boldsymbol{x}_0|\boldsymbol{x}_1) + \log \frac{p(\boldsymbol{x}_T)}{q(\boldsymbol{x}_T|\boldsymbol{x}_0)} \right]
$$

Taking the individual expectations, we can rewrite $\mathcal{L}$ as 

$$
\mathcal{L} = \mathbb{E}_{q} \left[ \sum_{t=2}^{T} \log \frac{p_\phi(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t)}{q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_{t}, \boldsymbol{x}_0)} \right] + \mathbb{E}_{q} \left[ \log p_\phi(\boldsymbol{x}_0|\boldsymbol{x}_1) \right] + \mathbb{E}_{q} \left[ \log \frac{p(\boldsymbol{x}_T)}{q(\boldsymbol{x}_T|\boldsymbol{x}_0)} \right]
$$

## Decomposition of the Variational Lower Bound: 

Looking at the individual terms of the variational lower bound $\mathcal{L}$

- Prior Matching Term ($\mathcal{L}_T$)

$$
\mathcal{L}_T = \mathbb{E}_{q} \left[ \log \frac{p(\boldsymbol{x}_T)}{q(\boldsymbol{x}_T|\boldsymbol{x}_0)} \right]  = -\mathbb{E}_{q} \left[ \log \frac{q(\boldsymbol{x}_T|\boldsymbol{x}_0)}{p(\boldsymbol{x}_T)} \right] = - \text{KL}\left[ q(\boldsymbol{x}_T|\boldsymbol{x}_0) \| p(\boldsymbol{x}_T) \right]
$$

By definition of the KL divergence, this term measures how well the prior $p(\boldsymbol{x}_T)$ matches the distribution of the final latent variable $q(\boldsymbol{x}_T|\boldsymbol{x}_0)$. Since the forward diffusion process is fixed and not learnable, this term of the lower bound is also fixed and does not depend on the learnable parameters of the model. So it can be excluded from the loss computation during training.

- Reconstruction Term ($\mathcal{L}_0$)

$$
\mathcal{L}_0 = \mathbb{E}_{q} \left[ \log p_\phi(\boldsymbol{x}_0|\boldsymbol{x}_1) \right]
$$

This term measures how well the model can reconstruct the original data $\boldsymbol{x}_0$ from the first latent variable $\boldsymbol{x}_1$. Unlike the prior matching term, this term depends on the learnable parameters of the model and is crucial for training the reverse diffusion process.

- Intermediate KL Terms ($\mathcal{L}_{t-1}$)

For $t = 2, \dots, T$, we have the intermediate KL terms:

$$
\mathcal{L}_{t-1} = \mathbb{E}_{q} \left[ \log \frac{p_\phi(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t)}{q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_{t}, \boldsymbol{x}_0)} \right] = - \mathbb{E}_{q} \left[ \log \frac{q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_{t}, \boldsymbol{x}_0)}{p_\phi(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t)} \right] = - \text{KL}\left[ q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_{t}, \boldsymbol{x}_0) \| p_\phi(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t) \right]
$$

These terms measure how well the model's reverse process $p_\phi(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t)$ approximates the true posterior $q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_{t}, \boldsymbol{x}_0)$ at each intermediate step. Unlike the prior matching term, these terms depend on the learnable parameters and are essential for training the reverse diffusion process.

The variational lower bound needs to be maximized with respect to the learnable parameters of the model. In practice, this is equivalent to minimizing the negative variational lower bound, which can be expressed as the sum of the negative reconstruction term and the negative intermediate KL terms, while the prior matching term can be ignored during training since it is fixed.

Hence, the loss function used for training the model can be written as:

$$
\mathcal{L}_{\text{train}} = -\mathcal{L}_0 - \sum_{t=2}^{T} \mathcal{L}_{t-1} = \mathbb{E}_{q} \left[ -\log p_\phi(\boldsymbol{x}_0|\boldsymbol{x}_1) + \sum_{t=2}^{T} \text{KL}\left[ q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_{t}, \boldsymbol{x}_0) \| p_\phi(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t) \right] \right]
$$

This formulation allows the model to focus on learning the reverse diffusion process effectively, without being influenced by the fixed prior matching term.


## Intermediate KL Divergences

### Estimating the Posterior $q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_{t}, \boldsymbol{x}_0)$

We still have a problem of intractability when it comes to computing the intermediate KL divergence terms, as they involve an expectation over the true posterior $q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_{t}, \boldsymbol{x}_0)$, which is unknown.

However, from equation xx, we can re-wrtie the posterior as

$$
q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_{t}, \boldsymbol{x}_0) = \frac{q(\boldsymbol{x}_{t}|\boldsymbol{x}_{t-1}) \cdot q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_0)}{q(\boldsymbol{x}_{t} | \boldsymbol{x}_0)}
$$

All three terms in the RHS are known from the fixed forward diffuusion process. All 3 of them are Gaussian distributions, which allows us to compute the posterior $q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_{t}, \boldsymbol{x}_0)$ in closed form as another Gaussian distribution given by: 

$$
q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_{t}, \boldsymbol{x}_0) = \mathcal{N}(\boldsymbol{x}_{t-1}; \tilde{\boldsymbol{\mu}}_t(\boldsymbol{x}_t, \boldsymbol{x}_0), \tilde{\beta}_t \mathbf{I})
$$

where

$$
\tilde{\boldsymbol{\mu}}_t(\boldsymbol{x}_t, \boldsymbol{x}_0) =  \frac{\sqrt{\bar{\alpha}_{t-1}} \beta_t}{1 - \bar{\alpha}_t} \boldsymbol{x}_0 + \frac{\sqrt{\alpha_t} (1 - \alpha_{t-1})}{1 - \bar{\alpha}_t} \boldsymbol{x}_t
$$

and

$$
\tilde{\beta}_t = \frac{(1 - \bar{\alpha}_{t-1}) \beta_t}{1 - \bar{\alpha}_t}
$$

The derivation of this Gaussian distribution is presented in Appendix A (TODO)


### Parameterizing the Reverse Process

In the DDPM paper, the reverse process is parameterized as a Gaussian distribution with mean and variance predicted by a neural network. Specifically, the reverse process is defined as:

$$
p_\theta(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t) = \mathcal{N}(\boldsymbol{x}_{t-1}; \boldsymbol{\mu}_\theta(\boldsymbol{x}_t, t), \Sigma_\theta(\boldsymbol{x}_t, t))
$$

where $\boldsymbol{\mu}_\theta$ and $\Sigma_\theta$ are the mean and covariance predicted by the neural network with parameters $\theta$. The network is trained to approximate the true posterior $q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t, \boldsymbol{x}_0)$ derived above.

For simplification, the authors choose to not learn the covariance matrix of the reverse transition and instead fix it to a time-dependent constant $\Sigma_\theta(\boldsymbol{x}_t, t) = \sigma_t^2 \mathbf{I}$.


### Closed-form KL Divergence

Given that both the true posterior $q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t, \boldsymbol{x}_0)$ and the reverse process $p_\theta(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t)$ are Gaussian distributions, the KL divergence between them can be computed in closed form. For two multivariate and isotropic Gaussian distributions $\mathcal{N}(\boldsymbol{\mu}_1, \sigma_1^2 \mathbf{I})$ and $\mathcal{N}(\boldsymbol{\mu}_2, \sigma_2^2 \mathbf{I})$, the KL divergence is given by:

$$
\text{KL}(\mathcal{N}(\boldsymbol{\mu}_1, \sigma_1^2 \mathbf{I}) \| \mathcal{N}(\boldsymbol{\mu}_2, \sigma_2^2 \mathbf{I})) = \frac{1}{2} \left[ d \log \frac{\sigma_2^2}{\sigma_1^2} - d + \frac{d \sigma_1^2}{\sigma_2^2} + \frac{\|\boldsymbol{\mu}_2 - \boldsymbol{\mu}_1\|^2}{\sigma_2^2} \right]
$$

where $d$ is the dimensionality of the Gaussian distributions. This formula can be directly applied to compute $\text{KL}(q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t, \boldsymbol{x}_0) \| p_\theta(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t))$.

$$
\text{KL}(q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t, \boldsymbol{x}_0) \| p_\theta(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t)) = \frac{1}{2} \left[ d \log \frac{\sigma_t^2}{\tilde{\beta}_t} - d + \frac{d \tilde{\beta}_t}{\sigma_t^2} + \frac{\|\boldsymbol{\mu}_\theta(\boldsymbol{x}_t, t) - \tilde{\boldsymbol{\mu}}_t(\boldsymbol{x}_t, \boldsymbol{x}_0)\|^2}{\sigma_t^2} \right]
$$

The first 3 terms involving the variances do not depend on the model parameters $\theta$ and thus can be ignored during training. Therefore, the training objective can be simplified to minimizing the squared error between the predicted mean and the true posterior mean:

$$
L_t =  \mathbb{E}_q \left[ \frac{1}{2 \sigma_t^2} \|\boldsymbol{\mu}_\theta(\boldsymbol{x}_t, t) - \tilde{\boldsymbol{\mu}}_t(\boldsymbol{x}_t, \boldsymbol{x}_0)\|^2 \right] + C
$$


### Reparameterize to Predict Noise: 

In the loss term from Eq. 1, the mean of the true posterior depends on both the current noisy sample $\boldsymbol{x}_t$ and the original clean sample $\boldsymbol{x}_0$. However, since the forward diffusion process is fixed it be can be reparameterized in terms of the noise $\boldsymbol{\epsilon}$ and the noisy sample $\boldsymbol{x}_t$:

From Eq, xx of the forward diffusion process, we have:

$$
\boldsymbol{x}_t = \sqrt{\bar{\alpha}_t} \boldsymbol{x}_0 + \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})
$$

Thus, 

$$
\boldsymbol{x}_0 = \frac{1}{\sqrt{\bar{\alpha}_t}} \left( \boldsymbol{x}_t - \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon} \right)
$$

From the definition of the mean of the true posterior $\tilde{\boldsymbol{\mu}}_t(\boldsymbol{x}_t, \boldsymbol{x}_0)$, we have: 

$$
\tilde{\boldsymbol{\mu}}_t(\boldsymbol{x}_t, \boldsymbol{x}_0) =  \frac{\sqrt{\bar{\alpha}_{t-1}} \beta_t}{1 - \bar{\alpha}_t} \boldsymbol{x}_0 + \frac{\sqrt{\alpha_t} (1 - \alpha_{t-1})}{1 - \bar{\alpha}_t} \boldsymbol{x}_t
$$

Before substituting the expression for $\boldsymbol{x}_0$ into $\tilde{\boldsymbol{\mu}}_t(\boldsymbol{x}_t, \boldsymbol{x}_0)$, we note the following two identities:

- Identity 1: 

$$ 
\alpha_t = 1 - \beta_t 
$$ 

Thus, $$ \alpha_t + \beta_t = 1 $$

- Identity 2: 
$$
\bar{\alpha}_t = \alpha_t \bar{\alpha}_{t-1}
$$

Thus, 

$$
\sqrt{\bar{\alpha}_t} = \sqrt{\alpha_t}  \sqrt{\bar{\alpha}_{t-1}}
$$


Substituting $\boldsymbol{x}_0$ from Eq. 294, we get:

$$
\begin{aligned}
\tilde{\boldsymbol{\mu}}_t(\boldsymbol{x}_t, \boldsymbol{\epsilon}) &= \frac{\beta_t}{1 - \bar{\alpha}_t} \frac{1}{\sqrt{{\alpha}_t}} \left( \boldsymbol{x}_t - \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon} \right) + \frac{\sqrt{\alpha_t} (1 - \alpha_{t-1})}{1 - \bar{\alpha}_t} \boldsymbol{x}_t \\
&= \frac{1}{(1 - \bar{\alpha}_t) \sqrt{\alpha_t}} \left( \boldsymbol{x}_t \beta_t - \beta_t \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon} + \alpha_t (1 - \alpha_{t-1}) \boldsymbol{x}_t \right)
\end{aligned}
$$

The numerator $N$ can be simplified by gathering the coefficients of $\boldsymbol{x}_t$:
$$
\begin{aligned}
N &= \boldsymbol{x}_t (\beta_t + \alpha_t - \bar{\alpha}_{t}) - \beta_t \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon} \\
&= \boldsymbol{x}_t (1 - \bar{\alpha}_t) - \beta_t \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon}
\end{aligned}
$$

Substituting the simplified numerator $N$ back into the expression for $\tilde{\boldsymbol{\mu}}_t(\boldsymbol{x}_t, \boldsymbol{\epsilon})$, we get:

$$
\tilde{\boldsymbol{\mu}}_t(\boldsymbol{x}_t) = \frac{N}{(1 - \bar{\alpha}_t) \sqrt{\alpha_t}} = \frac{1}{\sqrt{\alpha_t}} \left( \boldsymbol{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \boldsymbol{\epsilon} \right)
$$

The above equation shows that $\boldsymbol{\mu}_{\theta}$ needs to predict $...$ given $\boldsymbol{x}_t$. Since $\boldsymbol{x}_t$ is available as an input to the model the authors then also re-parameterize the mean of the approximated posterior in terms of the predicted noise $\boldsymbol{\epsilon}$, which simplifies the training objective and allows the model to directly predict the noise added at each timestep.


### Training Objective:

Substituting the re-parameterized mean $\boldsymbol{\mu}_{\theta}(\boldsymbol{x}_t, t)$ into the training objective gives us:

$$
L_t = \mathbb{E}_{\boldsymbol{x}_0, \boldsymbol{\epsilon}} \left[  \frac{\beta_t^2}{2 \sigma^2_t \alpha_t (1 - \bar{\alpha}_t)} \left\| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\theta}(\boldsymbol{x}_t, t) \right\|^2 \right]
$$

where $\boldsymbol{x}_t = \sqrt{\bar{\alpha}_t} \boldsymbol{x}_0 + \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon}$ is the noisy image at timestep $t$ obtained by adding Gaussian noise $\boldsymbol{\epsilon} \sim \mathcal{N}(0, \mathbf{I})$ to the original image $\boldsymbol{x}_0$.

The term $\beta_t^2 / (2 \sigma^2_t \alpha_t (1 - \bar{\alpha}_t))$ acts as a weighting factor for the squared error between the true noise $\boldsymbol{\epsilon}$ and the predicted noise $\boldsymbol{\epsilon}_{\theta}(\boldsymbol{x}_t, t)$ at the given timestep


### Simplified Training Objective

In the DDPM paper, the authors found that dropping the weighting term actually helped with sample quality and of course made the implementation and training easier. So they used the following simplified training objective: 

$$
L_t^{\text{simple}} (\theta) := \mathbb{E}_{\boldsymbol{x}_0, \boldsymbol{\epsilon}} \left[ \left\| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\theta}(\boldsymbol{x}_t, t) \right\|^2 \right]
$$

## Sampling from the Trained DDPM (TODO)

## Resources: 

- [Denoising Diffusion Probabilistic Models (DDPM) Paper](https://arxiv.org/abs/2006.11239)
- [Ritwik Raha's Blog on DDPM](https://blog.ritwikraha.dev/ddpm-explained-for-dummies)
- [AI Summer article on Diffusion Models](https://theaisummer.com/diffusion-models/)