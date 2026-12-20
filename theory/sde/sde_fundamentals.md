# Stochastic Differential Equations (SDE) Fundamentals

Stochastic Differential Equations (SDEs) are used to model systems that evolve over time with inherent randomness. An SDE describes the dynamics of a variable $\boldsymbol{x}(t)$ as a combination of a deterministic drift term and a stochastic diffusion term:

$$
d\boldsymbol{x}(t) = f(\boldsymbol{x}(t), t) dt + g(\boldsymbol{x}(t), t) d\boldsymbol{w}(t)
$$

Here, $f(\boldsymbol{x}(t), t)$ is the drift term, $g(\boldsymbol{x}(t), t)$ is the diffusion term, and $d\boldsymbol{w}(t)$ represents the increment of a Wiener process (standard Brownian motion).

### Wiener Process

The Wiener process, also known as standard Brownian motion, is a continuous-time stochastic process with the following properties:
1. $w(0) = 0$.
2. $w(t)$ has independent increments: for $0 \leq s < t$, $w(t) - w(s)$ is independent of the past.
3. $w(t)$ has normally distributed increments: $w(t) - w(s) \sim \mathcal{N}(0, t-s)$.
4. $w(t)$ has continuous paths with probability 1.

