# Metrics for Generative Modeling


## Image Generation Metrics

**Resources**: 
- [Nice medium article about inception score](https://medium.com/octavian-ai/a-simple-explanation-of-the-inception-score-372dff6a8c7a)



### Inception Score (IS)
 
The Inception Score (IS) evaluates the quality and diversity of generated images by using a pre-trained Inception network to classify them. It is defined as:

$$\text{IS} = \exp\left( \mathbb{E}_{\mathbf{x} \sim p_g} \left[ D_\text{KL} \left( p(y|\mathbf{x}) \| p(y) \right) \right] \right),$$

where $p(y|\mathbf{x})$ is the conditional label distribution predicted by the Inception network for image $\mathbf{x}$, and $p(y) = \mathbb{E}_{\mathbf{x} \sim p_g}[p(y|\mathbf{x})]$ is the marginal distribution over labels. A higher IS indicates better image quality and diversity.

It was introduced in the OpenAI paper [Improved Techniques for Training GANs - 2016](https://arxiv.org/abs/1606.03498) as a way to quantitatively evaluate the performance of generative models for image synthesis.

Intutitively it measures two things: 

1. Image quality: The generated images should be easily classifiable by the Inception network, leading to low entropy in $p(y|\mathbf{x})$.

2. Image diversity: The generated images should cover a wide range of classes, leading to high entropy in the marginal distribution $p(y)$.

**Questions**: 
- Is the Inception classifier fixed for evaluating all generated images, or is it fine-tuned for each model?
- How many classes does the Inception network have, and does it match the number of classes in the dataset being evaluated? - 1000 classes for ImageNet.
- Does the Inception Score correlate well with human judgment of image quality and diversity?

### Fréchet Inception Distance (FID)

FID also evaluates the quality and diversity of generated images. It was originally introduced in the paper [GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium - 2017](https://arxiv.org/abs/1706.08500) as a way to compare the statistics of generated images with real images in the feature space of a pre-trained Inception network.

The high-level idea is this: 
- Pass the real and generated images through a pre-trained Inception network to extract feature representations at the final layer just before the classification layer.
- Assume these feature representations follow a multivariate Gaussian distribution, with mean and covariance computed separately for real and generated images.
- Compute the Frechet Distance (2-Wasserstein distance) between these two Gaussian distributions to obtain the FID score. A lower FID indicates that the generated images are closer to the real images in the feature space, implying better quality and diversity.

Mathematically, FID is defined as:

$$\text{FID} = \|\mu_r - \mu_g\|^2 + \text{Tr}\left(\Sigma_r + \Sigma_g - 2(\Sigma_r \Sigma_g)^{1/2}\right),$$

where $(\mu_r, \Sigma_r)$ and $(\mu_g, \Sigma_g)$ are the mean and covariance of the real and generated image features, respectively. A lower FID indicates that the generated images are closer to the real images in the feature space, implying better quality and diversity.

**Questions**:
- What exactly is the 'Frechet Distance'? How to compute Frechet Distance between two multivariate Gaussians?
  - Frechet Distance is a symmetric measure of the difference between two probability distributions.
  - For multivariate Gaussians, the Frechet Distance has a closed-form solution. Formula and proof were provided in this 1982 paper by Dowson and Landau: [The Frechet Distance Between Multivariate Normal Distributions](https://doi.org/10.1093/biomet/69.1.59).

- What is the 2-Wasserstein distance, and how is it related to the Frechet Inception Distance?
- How many generated images are needed to obtain a reliable FID score?
  - Note: For the real images, we use the entire training dataset and then cache the mean and covariance of the extracted features to avoid recomputing them for every evaluation.
  - For the generated images, a sufficiently large number of samples should be used to obtain a reliable estimate of the mean and covariance.


### Log-likelihood (LL)

Log-likelihood is a measure of how well a probabilistic model explains the observed data. In the context of generative models, it evaluates the probability assigned by the model to the real data samples. A higher log-likelihood indicates that the model assigns higher probability to the observed data, implying better generative performance.

Mathematically, the log-likelihood of a dataset $\mathcal{D} = \{\boldsymbol{x}_i\}_{i=1}^N$ under a model with parameters $\theta$ is defined as:

$$
\text{LL}(\theta) = \sum_{i=1}^N \log p_\theta(\boldsymbol{x}_i),
$$

where $p_\theta(\boldsymbol{x}_i)$ is the probability density of the data point $\boldsymbol{x}_i$ under the model.