# Probability Flow ODE

The probability flow ODE is a deterministic counterpart to the stochastic differential equation (SDE) used in score-based generative modeling. It describes the evolution of the data distribution in a continuous-time manner, without the stochastic noise term.

Formally, if the forward SDE is given by

$$
d\boldsymbol{x}(t) = f(\boldsymbol{x}(t), t) dt + g(t) d\boldsymbol{w}(t), \quad \boldsymbol{x}(0) \sim p_{\text{data}}(\boldsymbol{x}),
$$

then the corresponding probability flow ODE is

$$
\frac{d\boldsymbol{x}(t)}{dt} = f(\boldsymbol{x}(t), t) - \frac{1}{2} g(t)^2 \nabla_{\boldsymbol{x}} \log p_t(\boldsymbol{x}(t)),
$$

where $p_t(\boldsymbol{x})$ is the marginal distribution of $\boldsymbol{x}(t)$ under the forward SDE.

**Key Insights**

- *The probability flow ODE provides a deterministic trajectory that matches the marginal distributions of the forward SDE at all times. This means that by solving the ODE, one can generate samples from the data distribution without introducing stochastic noise, while still preserving the same distributional properties as the original SDE.*

- *The PF-ODE still does need an oracle score function or at least an accurate estimate of the score function $\nabla_{\boldsymbol{x}} \log p_t(\boldsymbol{x}(t))$ to correctly follow the probability flow and preserve the marginal distributions.*

- *Solving the reverse-time SDE is slow and computationally expensive due to the stochastic nature of the process and the need for small time steps to accurately capture the dynamics. In contrast, the probability flow ODE provides a deterministic alternative that can be more efficient to solve numerically.*

**Question**: 
- How do we ensure that the probability flow ODE preserves the marginal distributions of the forward (and reverse) SDE at all times?
  - By construction, the probability flow ODE is derived from the Fokker-Planck equation associated with the forward SDE. The drift term of the ODE is chosen such that the time evolution of the probability density under the ODE matches the time evolution of the marginal density under the SDE. This guarantees that the marginal distributions are preserved at all times.


## Fokker-Planck Equation

A central concept in diffusion models is that *different stochastic processes can induce the same marginal distributions over time*. The Fokker-Planck equation provides a mathematical framework to describe how the probability density of a stochastic process evolves over time. 

### Theorem (Fokker-Planck Equation for Forward SDE)

For a forward SDE of the form

$$
d\boldsymbol{x}(t) = f(\boldsymbol{x}(t), t) dt + g(t) d\boldsymbol{w}(t), \quad \boldsymbol{x}(0) \sim p_{\text{data}}(\boldsymbol{x}),
$$

the Fokker-Planck equation describes the time evolution of the probability density $p_t(\boldsymbol{x})$ as

$$
\frac{\partial p_t(\boldsymbol{x})}{\partial t} = -\nabla_{\boldsymbol{x}} \cdot \left[f(\boldsymbol{x}, t) p_t(\boldsymbol{x})\right] + \frac{1}{2} \nabla_{\boldsymbol{x}} \cdot \left[g(t)^2 \nabla_{\boldsymbol{x}} p_t(\boldsymbol{x})\right].
$$
