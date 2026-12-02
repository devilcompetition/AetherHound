"""PCA reconstruction baseline (NumPy only).

A linear autoencoder is equivalent to PCA, so this is the baseline the neural
autoencoder is compared against. It also lets the pipeline run without PyTorch.
"""
import numpy as np


class PCAReconstructor:
    def __init__(self, n_components=8):
        self.n_components = n_components

    def fit(self, X):
        self.mean = X.mean(axis=0)
        _, _, vt = np.linalg.svd(X - self.mean, full_matrices=False)
        self.components = vt[:self.n_components]
        return self

    def reconstruct(self, X):
        z = (X - self.mean) @ self.components.T
        return z @ self.components + self.mean
