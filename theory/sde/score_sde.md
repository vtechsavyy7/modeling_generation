# Score-Based Stochastic Differential Equations (Score SDEs)


## Forward-time SDE: From Data to Noise

$$
d\boldsymbol{x}(t) = f(\boldsymbol{x}(t), t) dt + g(t) d\boldsymbol{w}(t), \quad \boldsymbol{x}(0) \sim p_{\text{data}}(\boldsymbol{x})
$$

where $f(\boldsymbol{x}(t), t)$ is the drift term and $g(t)$ is the scalar diffusion term.

The drift term can be any arbitrary function of the current state $\boldsymbol{x}(t)$ and time $t$, but typically it is chosen to be a time dependent affine function of the $\boldsymbol{x}$:

### TODO: Perturbation Kernels: 

- How does one get the conditional distribution $p_{t|0}(\boldsymbol{x}_t | \boldsymbol{x}_0)$ given the forward SDE?
- Under some assumptions on the form of the SDE, the conditional distribution $p_{t|0}(\boldsymbol{x}_t | \boldsymbol{x}_0)$ can be computed analytically, often resulting in a Gaussian distribution with mean and covariance determined by the drift and diffusion terms.
 - Assumptions: 
   - The drift term $f(\boldsymbol{x}(t), t)$ is linear in $\boldsymbol{x}(t)$.
   - The diffusion term $g(t)$ is a scalar function of time only.
   - The initial distribution $p_{\text{data}}(\boldsymbol{x})$ is known.
- What is the proof for this? 

- TODO: 
  - Notebook demonstrating the computation of $p_{t|0}(\boldsymbol{x}_t | \boldsymbol{x}_0)$ for a linear SDE with scalar diffusion.
  - Simple animation showing the evolution of the conditional distribution over time.



## Reverse-time SDE: From Noise to Data

A foundational result that was first established by Anderson (1982) shows that the reverse-time dynamics of the forward SDE can be described by another SDE, known as the reverse-time SDE:

$$
d\boldsymbol{x}(t) = \left[f(\boldsymbol{x}(t), t) - g(t)^2 \nabla_{\boldsymbol{x}} \log p_t(\boldsymbol{x}(t))\right] dt + g(t) d\boldsymbol{\bar{w}}(t), \quad \boldsymbol{x}(T) \sim p_T(\boldsymbol{x})
$$

This result is crucial for score-based generative modeling, as it allows us to define a generative process that starts from noise and gradually transforms it into samples from the data distribution by following the reverse-time SDE.
Andersen also proved that the marginal densities of the forward SDE and the reverse-time SDE are identical, ensuring that the reverse-time SDE correctly recovers the data distribution when integrated backward from the noise distribution at time $T$. This Andersen guy's paper seems amazing!!! Need to read it in detail to fully understand the derivation and implications of the reverse-time SDE.

Questions: 
- How does one compute the score function $\nabla_{\boldsymbol{x}} \log p_t(\boldsymbol{x}(t))$ in practice?
  - In practice, the score function $\nabla_{\boldsymbol{x}} \log p_t(\boldsymbol{x}(t))$ is typically approximated using a neural network trained with score matching objectives, such as denoising score matching or sliced score matching.