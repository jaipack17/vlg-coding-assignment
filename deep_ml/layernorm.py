# Deep-ML 908: LayerNorm from Scratch
# https://www.deep-ml.com/problems/908
# x: (..., D), gamma and beta: (D,)

import torch

def layer_norm(x, gamma, beta, eps=1e-5):
    # each sample is normalized on its own, over its last dimension
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    return gamma * (x - mean) / torch.sqrt(var + eps) + beta
