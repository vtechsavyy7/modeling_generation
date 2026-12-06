# How to Condition Diffusion Models

Conditional diffusion models allow you to guide the generation process based on additional information, such as class labels, text prompts, or other modalities. This is achieved by incorporating the conditioning information into the model's architecture or the denoising process.

## Using a separte classifier: Classifier Guidance (CG)

One way to condition a diffusion model is to use a separate classifier that predicts the class label from the noisy image at each timestep.  The gradient of the classifier's output with respect to the image can then be used to guide the denoising process towards the desired class. This approach is known as **Classifier Guidance**.

### TODO: Derivation of Classifier Guidance Sampling Algorithm

- Need to first modify DDPM to also learn the variances of the reverse process at each timestep.
- Then, incorporate the classifier's gradient into the reverse diffusion step to guide the sampling towards the desired class.

