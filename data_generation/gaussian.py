"""Exact Gaussian simulation by circulant embedding."""
import numpy as np

def embed(cov, clip=1e-8):
    c = np.r_[cov, cov[-2:0:-1]]; lam = np.fft.rfft(c).real
    if lam.min() < -clip * lam.max(): raise ValueError(f"embedding is not nonnegative definite: {lam.min():.3g}")
    return np.sqrt(np.maximum(lam, 0)), len(c)

def sample(emb, n, reps, rng):
    """Rows are independent paths with the target covariance."""
    s, m = emb; Z = np.fft.rfft(rng.standard_normal((reps, m)), axis=1); return np.fft.irfft(Z * s, m, axis=1)[:, :n]
