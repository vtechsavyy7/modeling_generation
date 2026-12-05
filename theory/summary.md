
# Generative Modeling

## Problem Formulation

- The objective of generative modeling is to approximate a probability distrbution from a large number of observed data samples 
  that are coming from some underlying unknown probability distribution $p_{\text{data}}(\boldsymbol{x})$.
- Let's define an approximate probability distribution as $p_\theta(\boldsymbol{x})$, where $\theta$ represents the parameters of the model. 
- The goal is to make $p_\theta(\boldsymbol{x})$ as close as possible to the true underlying distribution $p_{\text{data}}(\boldsymbol{x})$.

- In modern Generative Modeling, we often use a neural network to parameterize $p_\theta(x)$ and optimize the parameters $\theta$ to minimize some divergence between $p_\theta(x)$ and $p_{\text{data}}(x)$.

$$
p_\theta(\boldsymbol{x}) \approx p_{\text{data}}(\boldsymbol{x})
$$

## How to Measure Divergence

- How do we measure the difference between the approximated distribution $p_\theta(\boldsymbol{x})$ and the true distribution $p_{\text{data}}(\boldsymbol{x})$?
- The cross-entropy is a common measure used to quantify the difference between two probability distributions. For distributions $p_{\text{data}}(\boldsymbol{x})$ and $p_\theta(\boldsymbol{x})$, the cross-entropy is defined as:

$$
H(p_{\text{data}}, p_\theta) = -\mathbb{E}_{x \sim p_{\text{data}}}[\log p_\theta(x)]
$$

- The expectation integral in the cross-entropy definition is taken over the true data distribution $p_{\text{data}}(\boldsymbol{x})$. In practice, since we have a finite set of observed data samples $\{\boldsymbol{x}_1, \boldsymbol{x}_2, ..., \boldsymbol{x}_n\}$, we can approximate the expectation using the empirical average:

$$
H(p_{\text{data}}, p_\theta) \approx -\frac{1}{n} \sum_{i=1}^{n} \log p_\theta(\boldsymbol{x}_i)
$$

- But now the next question is: How do we define the distribution $p_\theta(\boldsymbol{x})$ using a neural network such that it satisfies the properties of a valid probability distribution?
- One common approach is to use a neural network to output the parameters of a known probability distribution (e.g., mean and variance for a Gaussian distribution) and then define $p_\theta(x)$ based on these parameters. But if we do this we are constraining the form of the approximate distribution to a specific family, which may not fully capture the complexity of the true data distribution.
- A Gaussian distribution is by definition unimodal, meaning it has a single peak. This may not be sufficient to capture the complexity of real-world data distributions, which can be multimodal and have intricate structures.


## How to get a neural network to approximate a valid probability distribution

- **Non-negative:** The probability assigned by the approximate distribution should be non-negative for all possible outcomes.
- **Normalized:** The probabilities should sum to 1 over all possible outcomes, ensuring a valid probability distribution.
- **Smoothness:** The approximate distribution should not have abrupt changes for similar outcomes, promoting generalization and stability.






