# How to Condition Diffusion Models

Conditional diffusion models allow you to guide the generation process based on additional information, such as class labels, text prompts, or other modalities. This is achieved by incorporating the conditioning information into the model's architecture or the denoising process.

## Using a separte classifier

One way to condition a diffusion model is to use a separate classifier that predicts the class label from the noisy image at each timestep. 
The gradient of the classifier's output with respect to the image can then be used to guide the denoising process towards the desired class.
This approach is known as **classifier guidance**.

