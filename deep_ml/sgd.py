# Deep-ML 1234: One SGD Update Step
# https://www.deep-ml.com/problems/1234

import torch

def sgd_step(w, grad, lr):
    return w - lr * grad
