# Deep-ML 902: BatchNorm2d from Scratch (training mode)
# https://www.deep-ml.com/problems/902
# x: (N, C, H, W), gamma and beta: (C,)

import torch

def batchnorm2d(x, gamma, beta, eps=1e-5):
    # one mean and variance per channel, over the batch and all pixels
    mean = x.mean(dim=(0, 2, 3), keepdim=True)
    var = x.var(dim=(0, 2, 3), keepdim=True, unbiased=False)
    x_hat = (x - mean) / torch.sqrt(var + eps)
    return gamma.view(1, -1, 1, 1) * x_hat + beta.view(1, -1, 1, 1)
