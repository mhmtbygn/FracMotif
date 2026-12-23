"""Fractional motif return statistic E[w_alpha(R_m)]."""
import numpy as np
from ._core import lib
from .kernels import bank

def statistics(s, M, alphas, W=None):
    s = np.ascontiguousarray(s, np.int32); n = len(s)
    if W is None: W = bank(alphas, n)
    c, m, q = np.empty(M), np.empty(M), np.empty(M); out = np.empty((W.shape[0], M))
    lib.fm_returns(s, n, M, np.ascontiguousarray(W), W.shape[0], W.shape[1], c, m, q, out)
    var = np.maximum(q - m ** 2, 0); cv = np.divide(np.sqrt(var), m, out=np.zeros(M), where=m > 0)
    return dict(count=c, mean=m, cv=cv, frac=out)
