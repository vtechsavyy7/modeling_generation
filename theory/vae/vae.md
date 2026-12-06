# Variational Autoencoders (VAEs)

## Resources

- [Kingma and Welling's Original Paper on VAE's - 2013](https://arxiv.org/abs/1312.6114)
- [DeepMind's Stochastic Backpropagation Paper - 2014](https://arxiv.org/abs/1401.4082)
- [Matthew Bernstein's Article on VAEs](https://mbernste.github.io/posts/vae/)
- [Matthew Bernstein's Article on ELBO](https://mbernste.github.io/posts/elbo/)

## Introduction

Variational Autoencoders (VAEs) are a class of generative models that are called Latent Variable Models, which aim to model the underlying structure of high-dimensional data by introducing latent variables (a.k.a. hidden variables).

<p align="center">
  <img src="../images/vae_latent_variable_model.svg" alt="Latent variable model: latent z and observed data x" width="640">
</p>

The distribution over latent variables is typically chosen to be a simple prior, such as a multivariate Gaussian with zero mean and identity covariance matrix. This choice allows for efficient sampling and facilitates the learning of the generative model.

<p align="center">
  <img src="../images/vae_sampling.svg" alt="Decoding a white-noise latent sample into an image" width="640">
</p>

A VAE consists of two main components: an **encoder** and a **decoder**. The encoder maps the observed data $\mathbf{x}$ to a distribution over the latent variable $\mathbf{z}$, while the decoder maps samples from the latent space back to the data space, reconstructing $\mathbf{x}$. Both the encoder and decoder are neural networks whose parameters are learned during the training process

<p align="center">
  <img src="../images/vae_encoder_decoder.svg" alt="VAE architecture: encoder produces mu and sigma, z is sampled, decoder reconstructs x" width="820">
</p>

### Fun Fact:
- Diedrik Kingma and Max Welling posted the original paper on Variational Autoencoders in December 2013. They were from the University of Amsterdam.
- A team at Google DeepMind in London independently developed a similar approach around the same time. They called their method the "Stochastic Backpropagation" approach and uploaded their paper in January 2014.
- Quote from DeepMind paper: *"Concurrently with this paper, Kingma & Welling (2014) present an alternative discussion of stochastic backpropagation.
  Our approaches were developed simultaneously and provide complementary perspectives on the use and derivation of stochastic backpropagation rules."*

## Problem Formulation

Let $\mathbf{x} = \{x_1, x_2, ..., x_n\}$ be a set of observed data points, where each $x_i$ is a high-dimensional vector.  </br>

The goal of Variational Autoencoders (VAEs), and generative models in general, is to model the underlying distribution of the data and be able to sample from it. 

Let us denote the probabilistic model as $p(\mathbf{x})$ 

In VAE's we use a latent variable model, where we introduce a latent variable $\mathbf{z}$ for each observed data point $\mathbf{x}$. The reason for introducing latent variables is that high-dimensional data often lies on a lower-dimensional manifold. 

By modeling the data with latent variables, we can capture the underlying structure and dependencies in the data more effectively. The latent variable $\mathbf{z}$ serves as a compact representation of the data, allowing the model to generate new samples by first sampling $\mathbf{z}$ from a prior distribution and then mapping it to the data space through the generative model $p(\mathbf{x}|\mathbf{z})$.

More formally we have the following latent variable model for the observed data $\mathbf{x}$:

$$
p(\mathbf{x}) = \int p(\mathbf{x}, \mathbf{z}) \, d\mathbf{z} = \int p(\mathbf{x}|\mathbf{z}) p(\mathbf{z}) \, d\mathbf{z}
$$

Here, $p(\mathbf{z})$ is the prior distribution over the latent variable $\mathbf{z}$, and $p(\mathbf{x}|\mathbf{z})$ is the likelihood of the observed data given the latent variable.

### Maximum Likelihood Estimation (MLE)

- Let's start by defining the log-likelihood of the observed data $\log p(\mathbf{x})$

- The log-likelihood of the observed data can also be expressed as the marginal likelihood over the joint distribution of the observed data and the latent variables:

$$
\log p(\mathbf{x}) = \log \int p(\mathbf{x}, \mathbf{z}) \, d\mathbf{z}
$$

- However, this integral is generally intractable due to the high-dimensional latent variable $\mathbf{z}$ and the complexity of the joint distribution $p(\mathbf{x}, \mathbf{z})$. This makes direct maximization of the log-likelihood difficult, motivating the use of variational inference to approximate the posterior and derive a tractable lower bound.

- Let's introduce a distribution $q_\phi(\mathbf{z}|\mathbf{x})$ that will approximate the true posterior $p(\mathbf{z}|\mathbf{x})$, where $\phi$ represents the parameters of the approximate posterior.

- Now let's expand the log-likelihood using the approximate posterior $q_\phi(\mathbf{z}|\mathbf{x})$:

$$
\log p(\mathbf{x}) = \log \int p(\mathbf{x}, \mathbf{z}) \, d\mathbf{z} = \log \int q_\phi(\mathbf{z}|\mathbf{x}) \frac{p(\mathbf{x}, \mathbf{z})}{q_\phi(\mathbf{z}|\mathbf{x})} \, d\mathbf{z}
$$

- <u>Note</u>: Multiplying and dividing by the approximate posterior $q_\phi(\mathbf{z}|\mathbf{x})$ inside the integral is just a mathematical trick that allows us to introduce the variational distribution into the expression for the log-likelihood, and thereby leads to the derivation of a tractable lower bound (the ELBO) on the log-likelihood.

- Applying Jensen's inequality, we obtain a lower bound on the log-likelihood, which is called the Evidence Lower Bound (ELBO):

$$
\log p(\mathbf{x}) \geq \mathbb{E}_{\mathbf{z} \sim q_\phi(\mathbf{z}|\mathbf{x})} \left[ \log \frac{p(\mathbf{x}, \mathbf{z})}{q_\phi(\mathbf{z}|\mathbf{x})} \right]
$$

<u>Question</u>: Is the ELBO really tractable? Because the first term still involves an expectation over the latent variable $\mathbf{z}$ and the second term is a KL divergence that might not have a closed-form solution in general.

- In practice, we often choose the approximate posterior $q_\phi(\mathbf{z}|\mathbf{x})$ and the prior $p(\mathbf{z})$ such that the KL divergence term has a closed-form solution. Typically both are modeled as Gaussian distributions and the closed-form solution is shown in the section below

- The expectation in the first term is approximated using Monte Carlo sampling, making the ELBO tractable for optimization. The sampling based approximation is explained in the section below


### ELBO Decomposition for VAE loss

- The ELBO can be further decomposed as:

$$
\begin{aligned}
ELBO &= \mathbb{E}_{z \sim q_\phi(z|x)} \left[ \log \frac{p_\theta(x | z) p(z)}{q_\phi(z|x)} \right] \\
&= \mathbb{E}_{z \sim q_\phi(z|x)}[\log p_\theta(x|z)] - \mathbb{E}_{z \sim q_\phi(z|x)} \left[ \log \frac{q_\phi(z|x)}{p(z)} \right] \\
&= \mathbb{E}_{z \sim q_\phi(z|x)}[\log p_\theta(x|z)] - \text{KL}(q_\phi(z|x) \| p(z))
\end{aligned}
$$

- In practice, the VAE loss function is defined as the negative ELBO, which we aim to minimize:

$$
\mathcal{L}_{\text{VAE}} = - \mathbb{E}_{z \sim q_\phi(z|x)}[\log p_\theta(x|z)] + \text{KL}(q_\phi(z|x) \| p(z))
$$

- The first term is the reconstruction loss, encouraging the model to accurately reconstruct the input data from the latent representation.
- The second term is the KL divergence, acting as a regularizer to ensure that the approximate posterior $q_\phi(z|x)$ stays close to the prior $p(z)$. We typically choose a simple prior, such as a standard normal distribution, to make the KL divergence term analytically tractable.

### Regularization loss in VAE

- In the VAE loss equation, we still have to define the generative distribution $p_\theta(x|z)$ and the variational distribution $q_\phi(z|x)$. 
- Let's start by modeling $q_\phi(z|x)$, the variational distribution or the Encoder, as a Multivariate Gaussian distribution with a diagonal covariance matrix. 

$$
q_\phi(z|x) = \mathcal{N}(z; \mu_\phi(x), \Sigma_\phi(x))
$$

- The encoder neural network takes the input data $x$ and outputs two vectors: the mean vector $\mu_\phi(x)$ and the log-variance vector $\log \sigma^2_\phi(x)$ (which defines the diagonal elements of $\Sigma$). 

- Since $q_\phi(z|x)$ and $p(z)$ are both Gaussian distributions, the KL divergence term in the VAE loss can be computed analytically, which simplifies the optimization process. Since $p(z)$ is further assumed to be a *standard normal distribution* $ \mathcal{N}(0, I)$, the KL divergence has a closed-form expression given by:

$$
\text{KL}(q_\phi(z|x) \| p(z)) = \frac{1}{2} \sum_i \left( \sigma^2_{\phi,i}(x) + \mu^2_{\phi,i}(x) - 1 - \log \sigma^2_{\phi,i}(x) \right)
$$

## Reconstruction loss in VAE

- The form chosen for the generative distribution $p_\theta(x|z)$ depends on the type of data being modeled. For continuous data, it is common to assume a Gaussian distribution with a mean given by the output of the decoder network and a fixed variance:

$$
p_\theta(x|z) = \mathcal{N}(x; \mu_\theta(z), \sigma^2 I)
$$

- Now given this form, how do we compute the reconstruction loss term in the VAE loss function?

- We combine a mathematical simplification with a sampling trick called the Monte Carlo approximation.

- Here is the exact step-by-step breakdown of how the expectation $\mathbb{E}_{q_\phi(z \mid x)}[\log p_\theta(x \mid z)]$ transforms into the familiar Mean Squared Error (MSE) loss used in code.

**Step 1**: Write Out the Log-Likelihood of the Gaussian

- Suppose that $D$ is the dimensionality of the data vector $x$. Then the Gaussian likelihood can be written as:

$$
p_{\theta }(x\mid z)=\mathcal{N}(x;\,\mu _{\theta }(z),\,\sigma ^{2}I)=\left(\frac{1}{\sqrt{2\pi \sigma ^{2}}}\right)^{D}\exp \left(-\frac{\|{}x-\mu _{\theta }(z)\|{}^{2}}{2\sigma ^{2}}\right)
$$

- Taking the natural logarithm ($\log $) of both sides converts the product/exponent into a sum:

$$
\log p_{\theta }(x\mid z)=\log \left[\left(2\pi \sigma ^{2}\right)^{-\frac{D}{2}}\right]-\frac{\|{}x-\mu _{\theta }(z)\|{}^{2}}{2\sigma ^{2}}
$$

$$
\log p_{\theta }(x\mid z)=-\frac{D}{2}\log (2\pi \sigma ^{2})-\frac{1}{2\sigma ^{2}}\sum _{i=1}^{D}(x_{i}-\mu _{\theta ,i}(z))^{2}
$$

**Step 2**: Handle the Expectation $\mathbb{E}_{q_{\phi }(z\mid x)}$

- Now we plug this log-likelihood back into the expectation over the encoder's distribution $q_\phi(z \mid x)$:

$$
\mathbb{E}_{q_{\phi }(z\mid x)}[\log p_{\theta }(x\mid z)]=\mathbb{E}_{q_{\phi }(z\mid x)}\left[-\frac{D}{2}\log (2\pi \sigma ^{2})-\frac{1}{2\sigma ^{2}}\|{}x-\mu _{\theta }(z)\|{}^{2}\right]
$$

- Because the first term ($-\frac{D}{2}\log(2\pi\sigma^2)$) and the scalar multiplier ($\frac{1}{2\sigma ^{2}}$) do not depend on $z$, they can be pulled completely out of the expectation:

$$
\mathbb{E}_{q_{\phi }(z\mid x)}[\log p_{\theta }(x\mid z)]=-\frac{D}{2}\log (2\pi \sigma ^{2})-\frac{1}{2\sigma ^{2}}\mathbb{E}_{q_{\phi }(z\mid x)}\left[\|{}x-\mu _{\theta }(z)\|{}^{2}\right]
$$

**Step 3**: Solve the Expectation via Monte Carlo Sampling

- Evaluating the remaining expectation analytically is impossible because $\mu_\theta(z)$ is a complex, non-linear function wrapped inside a deep neural network (the decoder).

- To solve this, we use a Monte Carlo approximation. We draw $L$ random samples of $z$ from our encoder distribution $q_\phi(z \mid x)$ and calculate the average:

$$
\mathbb{E}_{q_{\phi }(z\mid x)}\left[\|{}x-\mu _{\theta }(z)\|{}^{2}\right]\approx \frac{1}{L}\sum _{l=1}^{L}\|{}x-\mu _{\theta }(z^{(l)})\|{}^{2}\quad \text{where\ }z^{(l)}\sim q_{\phi }(z\mid x)
$$

- In practice, when training VAEs with mini-batch stochastic gradient descent, setting $L = 1$ (drawing just one single sample of $z$ per data point per iteration) is completely sufficient. As long as your batch size is reasonably large (e.g., 32, 64, 128), the variations average out across the batch during training.

**Step 4**: Apply the Reparameterization Trick  

- Because the sampling operation $z \sim q_\phi(z \mid x)$ is not differentiable with respect to the encoder parameters $\phi$, we cannot backpropagate through it directly. 
The Reparameterization Trick solves this by expressing $z$ as a differentiable transformation of a noise variable $\epsilon$ that is independent of $\phi$:

$$
z = \mu_\phi(x) + \sigma_\phi(x) \odot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)
$$

- Now that we have a random sample of $z_\phi$ from the encoder, we can feed it to the decoder to get $\mu_\theta(z)$, and evaluate:

$$
\mathbb{E}_{q_{\phi }(z\mid x)}[\log p_{\theta }(x\mid z)]\approx -\frac{D}{2}\log (2\pi \sigma ^{2})-\frac{1}{2\sigma ^{2}}\|{}x-\mu _{\theta }(z_\phi)\|{}^{2}
$$

- *Note:* We use the notation $z_\phi$ to indicate that the sample $z$ is drawn from the encoder distribution parameterized by $\phi$.

**Step 5**: Drop Constants to get the VAE Loss

We can drop the terms that do not contain learnable weights ($\theta$ or $\phi$):

1. $-\frac{D}{2}\log(2\pi\sigma^2)$ is a constant. Its derivative with respect to network parameters is 0. We drop it.
2. The fixed variance is chosen to be $\sigma^2 = 0.5$. This causes the scaling factor $\frac{1}{2\sigma ^{2}}$ to become exactly $\frac{1}{2(0.5)} = 1$.

Thus, 

$$
\mathbb{E}_{q_{\phi }(z\mid x)}[\log p_{\theta }(x\mid z)]\approx -\|{}x-\mu _{\theta }(z_\phi)\|{}^{2}
$$

3. Since we want to minimize the negative ELBO, the reconstruction loss is defined as the squared error between the input and the reconstructed output:

$$
\text{Reconstruction\ Loss} = \|{}x-\mu _{\theta }(z_\phi)\|{}^{2}
$$

This is precisely the Sum of Squared Errors (SSE) or Mean Squared Error (MSE) between the input data and decoded data.


## Sampling from the VAE

Once the VAE is trained, we can generate new data samples by first sampling from the prior distribution over the latent variable $\mathbf{z}$ and then passing it through the decoder:

$$
\mathbf{z} \sim p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I})
$$

$$
\mathbf{x} \sim p_\theta(\mathbf{x}|\mathbf{z}) = \mathcal{N}(\mathbf{x}; \mu_\theta(\mathbf{z}), \sigma^2 \mathbf{I})
$$

In practice, we often take the mean of the decoder distribution as the generated sample:

$$
\mathbf{x} = \mu_\theta(\mathbf{z})
$$


## Bonus: Connections to Variational Calculus

The name comes directly from the **calculus of variations**—a branch of math that optimizes over entire *functions* rather than individual numbers.

* **Optimizing over functions:** In Bayesian inference, our goal is to find a probability density function $q(\boldsymbol{z}| \mathbf{x})$ that best approximates the true posterior. Objectives like the **ELBO** and **KL divergence** are *functionals*—they take an entire function $q(\boldsymbol{z}| \mathbf{x})$ as input and output a single number.
* **Classical "variations":** Historically, finding the optimal distribution $q^*(\boldsymbol{z}| \mathbf{x})$ meant slightly perturbing (varying) the function—written as $q(\boldsymbol{z}| \mathbf{x}) + \epsilon\eta(\boldsymbol{z}| \mathbf{x})$—and setting the functional derivative of the ELBO to zero (similar to solving Euler-Lagrange equations).
* **How VAEs simplify it:** Rather than searching over every possible function in infinite-dimensional space, VAEs restrict $q_\phi(\boldsymbol{z}| \mathbf{x})$ to a specific parameterized family (like a Gaussian predicted by an encoder network). 
* **Stochastic variational optimization:** Even though VAEs use Monte Carlo sampling for the reconstruction term and closed-form Gaussian math for the KL term, the process is still variational inference because we are optimizing the parameters $\phi$ of our approximate distribution $q_\phi(\boldsymbol{z}| \mathbf{x})$ to maximize the full ELBO objective.
