# How to Condition Diffusion Models

Conditional diffusion models allow you to guide the generation process based on additional information, such as class labels, text prompts, or other modalities. This is achieved by incorporating the conditioning information into the model's architecture or the denoising process.

## Using a separte classifier: Classifier Guidance (CG)

One way to condition a diffusion model is to use a separate classifier that predicts the class label from the noisy image at each timestep.  The gradient of the classifier's output with respect to the image can then be used to guide the denoising process towards the desired class. This approach is known as **Classifier Guidance**.

### Variational Perspective on Classifier Guidance

- For an unconditional model, during the reverse diffusion process, the goal is to approximate the true posterior distribution $q(\boldsymbol{x}_{t-1} \mid \boldsymbol{x}_t)$, by a parameterized distribution $p_\theta(\boldsymbol{x}_{t-1} \mid \boldsymbol{x}_t)$. 

- In the conditional setting, we aim to approximate the conditional posterior $q(\boldsymbol{x}_{t-1} \mid \boldsymbol{x}_t, y)$, where $y$ represents the conditioning information (e.g., class label). This can be achieved by incorporating $y$ into the model, resulting in a conditional distribution $p_\theta(\boldsymbol{x}_{t-1} \mid \boldsymbol{x}_t, y)$.

It can be shown (proof in Appendix A) that : 

$$
p_\theta(\boldsymbol{x}_{t-1} \mid \boldsymbol{x}_t, y) = Z \cdot p_\theta(\boldsymbol{x}_{t-1} \mid \boldsymbol{x}_t) \cdot p_\phi(y \mid \boldsymbol{x}_{t-1})
$$

where $p_\phi(y \mid \boldsymbol{x}_{t-1})$ is the classifier predicting the class label $y$ from the noisy image $\boldsymbol{x}_{t-1}$ and $Z$ is a normalization constant for the distribution.

To simplify the distribution, we look at it in the log domain.

$$
\log p_\theta(\boldsymbol{x}_{t-1} \mid \boldsymbol{x}_t, y) = \log Z + \log p_\theta(\boldsymbol{x}_{t-1} \mid \boldsymbol{x}_t) + \log p_\phi(y \mid \boldsymbol{x}_{t-1})
$$

For the first term (unconditional model), we have:

$$
\log p_\theta(\boldsymbol{x}_{t-1} \mid \boldsymbol{x}_t) = -\frac{1}{2} (\boldsymbol{x}_{t-1} - \mu_\theta)^T \Sigma_\theta^{-1} (\boldsymbol{x}_{t-1} - \mu_\theta) + C_1
$$

where we have used the shortened notation $\mu_\theta = \mu_\theta(\boldsymbol{x}_t, t)$ for the mean and $\Sigma_\theta = \Sigma_\theta(\boldsymbol{x}_t, t)$ for the covariance predicted by the unconditional model.

For the second term (classifier), we assume that $ \log p_\phi(y \mid \boldsymbol{x}_{t-1})$ can be approximated by a linear function around the current estimate of $\boldsymbol{x}_{t-1}$ which is $\mu_\theta$:

$$
\log p_\phi(y \mid \boldsymbol{x}_{t-1}) \approx \log p_\phi(y \mid \mu_\theta) + \nabla_{\boldsymbol{x}_{t-1}} \log p_\phi(y \mid \boldsymbol{x}_{t-1}) \big|_{\boldsymbol{x}_{t-1} = \mu_\theta} \cdot (\boldsymbol{x}_{t-1} - \mu_\theta)
$$

We use the notation $g=\nabla_{\boldsymbol{x}_{t-1}} \log p_\phi(y \mid \boldsymbol{x}_{t-1}) \big|_{\boldsymbol{x}_{t-1} = \mu_\theta}$ for the gradient of the classifier's log-probability evaluated at the current estimate of $\boldsymbol{x}_{t-1}$.

With this notation, the linear approximation of the classifier term becomes:

$$
\log p_\phi(y \mid \boldsymbol{x}_{t-1}) \approx \log p_\phi(y \mid \mu_\theta) + g \cdot (\boldsymbol{x}_{t-1} - \mu_\theta)
$$

Combining the unconditional model term and the linearized classifier term, we get the approximate log-probability for the conditional model:

$$
\log p_\theta(\boldsymbol{x}_{t-1} \mid \boldsymbol{x}_t, y) \approx -\frac{1}{2} (\boldsymbol{x}_{t-1} - \mu_\theta)^T \Sigma_\theta^{-1} (\boldsymbol{x}_{t-1} - \mu_\theta) + C_1 + \log p_\phi(y \mid \mu_\theta) + g \cdot (\boldsymbol{x}_{t-1} - \mu_\theta)
$$

which can be rewritten as a quadratic form in $\boldsymbol{x}_{t-1}$:

$$
\log p_\theta(\boldsymbol{x}_{t-1} \mid \boldsymbol{x}_t, y) \approx -\frac{1}{2} (\boldsymbol{x}_{t-1} - \mu_\theta)^T \Sigma_\theta^{-1} (\boldsymbol{x}_{t-1} - \mu_\theta) + g \cdot (\boldsymbol{x}_{t-1} - \mu_\theta) + C_2
$$

where $C_2 = C_1 + \log p_\phi(y \mid \mu_\theta)$ is a constant with respect to $\boldsymbol{x}_{t-1}$.

We can further complete the square to express the conditional distribution in the standard Gaussian form:

$$
\log p_\theta(\boldsymbol{x}_{t-1} \mid \boldsymbol{x}_t, y) \approx -\frac{1}{2} (\boldsymbol{x}_{t-1} - \tilde{\mu}_\theta)^T \Sigma_\theta^{-1} (\boldsymbol{x}_{t-1} - \tilde{\mu}_\theta) + C_3
$$

where $\tilde{\mu}_\theta = \mu_\theta + \Sigma_\theta g$ and $C_3$ is a constant with respect to $\boldsymbol{x}_{t-1}$.

**Gradient Scaling**: 




### Score Matching Perspective on Classifier Guidance

## Classifier-Free Guidance


## Appendix A:

