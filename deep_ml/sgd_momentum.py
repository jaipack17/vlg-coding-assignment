# Deep-ML 1235: SGD with Momentum Step
# https://www.deep-ml.com/problems/1235
# NOTE: uses v = mu * v + grad, w = w - lr * v (the PyTorch convention) and
# returns (w, v). Check both against the formula on the site.

import torch

def momentum_step(w, grad, v, lr, mu):
    v = mu * v + grad
    w = w - lr * v
    return w, v
