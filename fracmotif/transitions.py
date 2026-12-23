"""Fractional joint and conditional motif transitions."""
import numpy as np
from ._core import lib
from .kernels import bank

def joint(s, M, alphas, lags, W=None):
    s = np.ascontiguousarray(s, np.int32); n = len(s); lags = np.ascontiguousarray(lags, np.int32)
    if W is None: W = bank(alphas, n)
    out = np.empty((W.shape[0], len(lags), M * M))
    lib.fm_transitions(s, n, M, np.ascontiguousarray(W), W.shape[0], W.shape[1], lags, len(lags), out)
    return out.reshape(W.shape[0], len(lags), M, M)

def conditional(A):
    """Row-normalised P; rows of motifs that were never visited stay zero."""
    r = A.sum(-1, keepdims=True); return np.divide(A, r, out=np.zeros_like(A), where=r > 0)

def persistence(A): return np.trace(A, axis1=-2, axis2=-1)
def concentration(A): return (A ** 2).sum((-1, -2))
