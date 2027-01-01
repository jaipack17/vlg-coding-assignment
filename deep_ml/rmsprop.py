# Deep-ML 200: RMSProp Optimizer
# https://www.deep-ml.com/problems/200
# NOTE: the function name, argument order and defaults are a guess, check the site

import numpy as np

def rmsprop_update(params, grads, cache, lr=0.001, beta=0.9, eps=1e-8):
    """Returns (new parameters, new cache)."""
    cache = beta * cache + (1 - beta) * grads**2
    params = params - lr * grads / (np.sqrt(cache) + eps)
    return params, cache
