# Deep-ML 151: Dropout Layer
# https://www.deep-ml.com/problems/151
# Inverted dropout: scale by 1 / (1 - p) in training, do nothing at inference

import numpy as np

class DropoutLayer:
    def __init__(self, p: float):
        if p < 0 or p >= 1:
            raise ValueError("p must be in the range [0, 1)")
        self.p = p
        self.mask = None

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        if not training:
            return x
        self.mask = np.random.binomial(1, 1 - self.p, x.shape)  # 1 = keep
        return x * self.mask / (1 - self.p)

    def backward(self, grad: np.ndarray) -> np.ndarray:
        if self.mask is None:
            raise ValueError("call forward with training=True before backward")
        # same mask and same scale as the last training forward pass
        return grad * self.mask / (1 - self.p)
