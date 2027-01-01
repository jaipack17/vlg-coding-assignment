# Deep-ML 28: SVD of a 2x2 Matrix
# https://www.deep-ml.com/problems/28
# Returns U, s, V with A = U @ diag(s) @ V (so V is what is usually called V^T)

import numpy as np

def svd_2x2(A: np.ndarray) -> tuple:
    A = np.asarray(A, dtype=float)
    (a, b), (c, d) = A

    # A^T A = [[a^2 + c^2, ab + cd], [ab + cd, b^2 + d^2]] is symmetric, so a
    # rotation by theta diagonalizes it. Its eigenvectors are v1 and v2, and
    # this choice of theta puts the larger eigenvalue first.
    theta = 0.5 * np.arctan2(2 * (a * b + c * d), a**2 + c**2 - b**2 - d**2)
    v1 = np.array([np.cos(theta), np.sin(theta)])
    v2 = np.array([-np.sin(theta), np.cos(theta)])

    # A v1 = s1 u1
    Av1 = A @ v1
    s1 = np.linalg.norm(Av1)
    if s1 == 0:  # zero matrix
        return np.eye(2), np.zeros(2), np.eye(2)
    u1 = Av1 / s1

    # |det A| = s1 * s2, and u2 is perpendicular to u1. Getting u2 this way
    # avoids dividing by s2, which is 0 for a singular matrix.
    det = a * d - b * c
    s2 = abs(det) / s1
    sign = -1.0 if det < 0 else 1.0
    u2 = sign * np.array([-u1[1], u1[0]])

    return np.column_stack([u1, u2]), np.array([s1, s2]), np.vstack([v1, v2])
