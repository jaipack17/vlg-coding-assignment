# Deep-ML 2445: Backpropagate Through the Batch Normalizing Transform
# https://www.deep-ml.com/problems/2445
# Forward: x_hat = (x - mean) / sqrt(var + eps), y = gamma * x_hat + beta
# x, dy: (N, D), gamma: (D,)
# NOTE: the function name, arguments and return order are a guess, check the site

import numpy as np

def batchnorm_backward(dy, x, gamma, eps=1e-5):
    """Returns (dL/dx, dL/dgamma, dL/dbeta), given dy = dL/dy."""
    n = x.shape[0]
    centered = x - x.mean(axis=0)
    var = np.mean(centered**2, axis=0)
    std = np.sqrt(var + eps)
    x_hat = centered / std

    dgamma = np.sum(dy * x_hat, axis=0)
    dbeta = np.sum(dy, axis=0)

    # x reaches y three ways: directly, through the variance and through the mean
    dx_hat = dy * gamma
    dvar = np.sum(dx_hat * centered, axis=0) * -0.5 * (var + eps) ** -1.5
    dmean = -np.sum(dx_hat, axis=0) / std  # the path via var is 0: sum(centered) = 0
    dx = dx_hat / std + dvar * 2 * centered / n + dmean / n
    return dx, dgamma, dbeta
