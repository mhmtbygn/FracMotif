"""Fractional motif memory F_m^(alpha)."""
import numpy as np
from scipy.signal import fftconvolve
from ._core import lib
from .kernels import bank

def endpoint(s, M, alphas, W=None):
    s = np.ascontiguousarray(s, np.int32); n = len(s)
    if W is None: W = bank(alphas, n)
    out = np.empty((W.shape[0], M)); lib.fm_memory(s, n, M, np.ascontiguousarray(W), W.shape[0], W.shape[1], out); return out

def trajectory(I, w):
    """F(t) for every t = 1..n of an indicator I (FFT convolution)."""
    n = len(I); w = w[:n]
    return fftconvolve(np.asarray(I, float), w)[:n] / np.cumsum(w)

def trajectory_direct(I, w):
    n = len(I); W = np.cumsum(w)
    return np.array([np.dot(w[:t + 1], I[t::-1]) / W[t] for t in range(n)])
