# Neural Ordinary Differential Equations (NODE)


## Introduction

## Problem Formulation

$$
\frac{d\mathbf{x}(t)}{dt} = v_{\phi}(\mathbf{x}(t))
$$

## Loss Function & Computation: 

The loss function is the log-likelihood of the observed data under the model defined by the NODE. To compute the loss, we need to solve the ODE defined by the NODE to obtain the latent trajectory and then evaluate the likelihood of the observed data given this trajectory.
