# Flow Matching Basics

## Introduction


## Change of Variables Formula

For a differentiable and invertible mapping $f: \mathbb{R}^d \to \mathbb{R}^d$, the change of variables formula relates the probability density of a random variable $\boldsymbol{x}$ to the probability density of the transformed variable $\boldsymbol{y} = f(\boldsymbol{x})$ as

$$
p_{\boldsymbol{y}}(\boldsymbol{y}) = p_{\boldsymbol{x}}(\boldsymbol{x}) \left|\det \frac{\partial f^{-1}(\boldsymbol{x})}{\partial \boldsymbol{x}}\right|.
$$

## Change of variable formula: Single Dimension

In the single-dimensional case, the change of variables formula simplifies significantly. For a differentiable and invertible function $f: \mathbb{R} \to \mathbb{R}$, the probability density of the transformed variable $y = f(x)$ is given by:

$$
p_Y(y) = p_X(x) \left| \frac{d f^{-1}(y)}{dy} \right|.
$$

Derivation:

Starting from the definition of the probability density function, we have:

$$
p_Y(y) \, dy = p_X(x) \, dx.
$$

Since $y = f(x)$ and $x = f^{-1}(y)$, we can write $dx = \frac{dx}{dy} \, dy$. Substituting this into the equation above gives:

$$
p_Y(y) \, dy = p_X(x) \left| \frac{dx}{dy} \right| \, dy.
$$

Dividing both sides by $dy$, we obtain the single-dimensional change of variables formula:

$$
p_Y(y) = p_X(x) \left| \frac{dx}{dy} \right| = p_X(x) \left| \frac{d f^{-1}(y)}{dy} \right|.
$$
