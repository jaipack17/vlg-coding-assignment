# Deep-ML 172: Muon Optimizer Update with Newton-Schulz Iteration
# https://www.deep-ml.com/problems/172

import numpy as np

def newtonschulz5(G: np.ndarray, steps=5, eps=1e-7) -> np.ndarray:
    """Push every singular value of G towards 1, keeping its singular vectors."""
    a, b, c = 3.4445, -4.7750, 2.0315

    # work on the wide version so that X X^T is the smaller square matrix
    transposed = G.shape[0] > G.shape[1]
    X = G.T if transposed else G

    X = X / (np.linalg.norm(X) + eps)  # singular values now lie in [0, 1]
    for _ in range(steps):
        # maps each singular value s to a*s + b*s^3 + c*s^5
        XXt = X @ X.T
        X = a * X + (b * XXt + c * XXt @ XXt) @ X

    return X.T if transposed else X

def muon_update(theta: np.ndarray, grad: np.ndarray, B_prev: np.ndarray, mu: float, lr: float) -> tuple:
    """Returns (theta_new, B_new, O)."""
    B_new = mu * B_prev + grad       # Step 1: momentum
    O = newtonschulz5(B_new)         # Step 2: orthogonalize it
    theta_new = theta - lr * O       # Step 3: update the parameters
    return theta_new, B_new, O
