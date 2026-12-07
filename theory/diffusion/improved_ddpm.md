

## Resources: 
- [Improved DDPM Paper](https://arxiv.org/abs/2102.09672)

## TODOs: 

- Understand the extremes of setting $\sigma_t^2 = \beta_t$ and $\sigma_t^2 = \tilde{\beta}_t$ in the improved DDPM formulation. How do they correspond to an isotropic Gaussian noise and a dirac delta distribution respectively?

- Understand how the log-likelihood is calculated as a metric for evaluating generative models.

## Improving the Log-likelihood

### Learning the reverse process variances

The reverse transitions in the Markov chain are approximated as multi-variate Gaussian distributions of the form: 

$$
p_{\theta}(\mathbf{x}_{t-1}|\mathbf{x}_t) = \mathcal{N}(\mathbf{x}_{t-1}; \boldsymbol{\mu}_{\theta}(\mathbf{x}_t, t), \Sigma_{\theta} (\mathbf{x}_t, t)),
$$

where $\boldsymbol{\mu}_{\theta}(\mathbf{x}_t, t)$ is the learned mean function and $\Sigma_{\theta} (\mathbf{x}_t, t)$ is the learned covariance matrix of the reverse process at time step $t$.

In original DDPM paper Ho et. al, fix the reverse process variances to $\Sigma_{\theta} (\mathbf{x}_t, t) = \sigma_t^2 \mathbf{I}$ to pre-determined values, rather than learning them. They choose the value $ \sigma_t^2 = \beta_t$. 

In the improved DDPM formulation, the authors propose to learn the diagonal terms of the covariance matrix $\Sigma_{\theta} (\mathbf{x}_t, t)$, rather than fixing them to pre-determined values. But instead of learning them directly, they parameterize the diagonal varaince terms as an interpolation between $\beta_t$ and $\tilde{\beta}_t$ in the log domain, and then learn the interpolation coefficients $\boldsymbol{v}_t$ instead

Specifically, they define the variance at time step $t$ as:

$$
\log \boldsymbol{\sigma}_t^2 = \boldsymbol{v}_t \log \beta_t + (1 - \boldsymbol{v}_t) \log \tilde{\beta}_t
$$

where $\boldsymbol{v}_t$ is the learned interpolation coefficient at time step $t$.

Strangely, they do not apply any constraint to ensure that the network outputs coefficients between 0 and 1. Theoretically that allows the model to predict variances outside the range defined by $\beta_t$ and $\tilde{\beta}_t$. However, they did not observe the network doing this in practice.

#### Computing the Variational Lower Bound (VLB) with learned variances:

**Network outputs.** The U-Net outputs two things per pixel: the noise prediction $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$ and the interpolation vector $\boldsymbol{v}$. The mean is parameterized through the noise prediction exactly as in the original DDPM:

$$
\boldsymbol{\mu}_\theta(\mathbf{x}_t,t)=\frac{1}{\sqrt{\alpha_t}}\Big(\mathbf{x}_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t)\Big)
$$

and the variance $\Sigma_\theta(\mathbf{x}_t,t)=\exp\big(v\log\beta_t+(1-v)\log\tilde\beta_t\big)$ is built from $\boldsymbol{v}$.

**Why the simple loss is not enough.** $L_{\text{simple}}=\|\boldsymbol{\epsilon}-\boldsymbol{\epsilon}_\theta\|^2$ does not depend on $\Sigma_\theta$, so it can only train the mean. The variance is trained through the variational lower bound:

$$
L_{\text{vlb}} = L_0 + L_1 + \dots + L_{T-1} + L_T
$$

**Closed-form KL between two Gaussians.** For two diagonal Gaussians $\mathcal{N}(\boldsymbol\mu_1,\operatorname{diag}(\sigma_1^2))$ and $\mathcal{N}(\boldsymbol\mu_2,\operatorname{diag}(\sigma_2^2))$ the KL divergence has a closed form, summed over the $D$ dimensions:

$$
D_{KL}\big(\mathcal{N}(\boldsymbol\mu_1,\sigma_1^2)\,\|\,\mathcal{N}(\boldsymbol\mu_2,\sigma_2^2)\big)=\frac12\sum_{i=1}^{D}\Big[\log\frac{\sigma_{2,i}^2}{\sigma_{1,i}^2}+\frac{\sigma_{1,i}^2}{\sigma_{2,i}^2}+\frac{(\mu_{1,i}-\mu_{2,i})^2}{\sigma_{2,i}^2}-1\Big]
$$

**The terms of the bound:**

1. **Intermediate terms $L_{t-1}$ (for $t = 2, \dots, T$):** a KL divergence between the true posterior $q(\mathbf{x}_{t-1}|\mathbf{x}_t,\mathbf{x}_0)=\mathcal{N}(\tilde{\boldsymbol\mu}_t,\tilde\beta_t\mathbf{I})$ and the model $p_\theta(\mathbf{x}_{t-1}|\mathbf{x}_t)=\mathcal{N}(\boldsymbol\mu_\theta,\Sigma_\theta)$. Using the formula above with $(\boldsymbol\mu_1,\sigma_1^2)=(\tilde{\boldsymbol\mu}_t,\tilde\beta_t)$ and $(\boldsymbol\mu_2,\sigma_2^2)=(\boldsymbol\mu_\theta,\Sigma_\theta)$:

$$
L_{t-1}=\frac12\sum_i\Big[\log\frac{\Sigma_{\theta,i}}{\tilde\beta_t}+\frac{\tilde\beta_t}{\Sigma_{\theta,i}}+\frac{(\tilde\mu_{t,i}-\mu_{\theta,i})^2}{\Sigma_{\theta,i}}-1\Big]
$$

   At $t=1$ the posterior variance $\tilde\beta_1$ is 0, so $\log\tilde\beta_1$ is undefined. The implementation substitutes $\tilde\beta_2$ for that single value when building the interpolation.

2. **Decoder term $L_0=-\log p_\theta(\mathbf{x}_0|\mathbf{x}_1)$:** this is not a KL divergence. The pixels are discrete (8-bit values scaled to $[-1,1]$), so the model uses a *discretized Gaussian*, the probability mass of each pixel's bin of half-width $1/255$:

$$
p_\theta(x_0^i|\mathbf{x}_1)=\Phi\!\Big(\tfrac{x_0^i+1/255-\mu^i}{\sigma_1}\Big)-\Phi\!\Big(\tfrac{x_0^i-1/255-\mu^i}{\sigma_1}\Big)
$$

   where $\Phi$ is the standard Gaussian CDF. At the edges the bin extends to infinity (lower bound $-\infty$ for $x_0=-1$, upper bound $+\infty$ for $x_0=+1$). $L_0$ is the sum of the negative log of these probabilities over all dimensions.

3. **Prior term $L_T=D_{KL}\big(q(\mathbf{x}_T|\mathbf{x}_0)\,\|\,p(\mathbf{x}_T)\big)$:** also a closed-form KL, between $\mathcal{N}(\sqrt{\bar\alpha_T}\,\mathbf{x}_0,(1-\bar\alpha_T)\mathbf{I})$ and $\mathcal{N}(\mathbf{0},\mathbf{I})$. It has no learned parameters, so it is a constant with respect to $\theta$. It is left out of the training loss but included when reporting the full bits per dimension. It is tiny when the schedule ends in nearly pure noise.

**In practice:**
- Each training step samples one random $t$ per image and computes only that term, which is an unbiased Monte Carlo estimate of the sum. For $t=1$ the decoder term $L_0$ is used instead of a KL.
- The values are reported in bits per dimension (divided by $\log 2$ and averaged over dimensions).

**The hybrid objective.** Because $L_{\text{vlb}}$ is much larger and noisier than $L_{\text{simple}}$, the paper combines them as

$$
L_{\text{hybrid}}=L_{\text{simple}}+\lambda L_{\text{vlb}},\qquad \lambda=0.001
$$

and applies a **stop-gradient to $\boldsymbol\mu_\theta$ inside $L_{\text{vlb}}$**. This way $L_{\text{vlb}}$ only guides the variance (through $\boldsymbol v$), while $L_{\text{simple}}$ remains the main source of gradient for the mean.

## Improving the noise schedule