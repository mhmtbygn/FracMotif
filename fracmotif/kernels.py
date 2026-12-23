"""Fractional kernel and the control kernels."""
import numpy as np
from scipy.special import gammaln, gamma
from ._core import lib

def fractional(alpha, n):
    """w(k) = Gamma(k+alpha)/(Gamma(alpha)Gamma(k+1)), k = 0..n-1, by recurrence."""
    if not 0 < alpha <= 1: raise ValueError("alpha must lie in (0, 1]")
    w = np.empty(n); lib.fm_kernel(float(alpha), n, w); return w

def fractional_gamma(alpha, n):
    k = np.arange(n, dtype=float)
    return np.exp(gammaln(k + alpha) - gammaln(alpha) - gammaln(k + 1))

def mass(alpha, n):
    """Closed form of sum_{k<n} w(k) = Gamma(n+alpha)/(Gamma(alpha+1)Gamma(n))."""
    n = np.asarray(n, float)
    return np.exp(gammaln(n + alpha) - gammaln(alpha + 1) - gammaln(n))

def bank(alphas, n): return np.stack([fractional(a, n) for a in alphas])
def uniform(n): return np.ones(n)
def exponential(lam, n): return np.exp(-lam * np.arange(n))
def sliding(m, n): return (np.arange(n) < m).astype(float)
def effective_size(w): return w.sum() ** 2 / (w ** 2).sum()
