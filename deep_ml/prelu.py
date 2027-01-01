# Deep-ML 98: PReLU Forward and Backward Pass
# https://www.deep-ml.com/problems/98
# f(x) = x if x > 0 else alpha * x, where alpha is learned
# NOTE: the name and return order of prelu_backward are a guess, check the site

import numpy as np

def prelu(x, alpha=0.25):
    return np.where(x > 0, x, alpha * x)

def prelu_backward(x, alpha, grad_output):
    dx = grad_output * np.where(x > 0, 1, alpha)
    dalpha = np.sum(grad_output * np.where(x > 0, 0, x))  # alpha is shared, so sum
    return dx, dalpha
