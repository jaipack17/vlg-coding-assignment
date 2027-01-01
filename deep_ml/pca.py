# Deep-ML 19: Principal Component Analysis
# https://www.deep-ml.com/problems/19
# standardize -> covariance -> eigenvectors of the k largest eigenvalues

import numpy as np

def pca(data: np.ndarray, k: int) -> np.ndarray:
    std = data.std(axis=0)
    std = np.where(std == 0, 1, std)  # a constant feature stays at 0 instead of NaN
    z = (data - data.mean(axis=0)) / std

    cov = np.cov(z, rowvar=False).reshape(data.shape[1], data.shape[1])

    # cov is symmetric, so use eigh. It sorts ascending, so reverse the columns.
    _, vectors = np.linalg.eigh(cov)
    components = vectors[:, ::-1][:, :k]

    # v and -v are both valid eigenvectors: make the first nonzero entry positive
    for j in range(components.shape[1]):
        nonzero = np.flatnonzero(np.abs(components[:, j]) > 1e-10)
        if components[nonzero[0], j] < 0:
            components[:, j] *= -1

    return np.round(components, 4)
