"""Fractional motif tensor P_ij(alpha, tau, s) and its compressed fingerprint."""
import math
import numpy as np
from . import motifs, memory, transitions, entropy, irreversibility, graphs, returns
from .kernels import bank

def tensor(x, d, alphas, lags, scales, seed=0, W=None):
    """Joint tensor, shape (S, A, T, M, M). Conditional tensor: transitions.conditional(tensor)."""
    M = math.factorial(d); out = []
    if W is None: W = bank(alphas, len(x))
    for s in scales:
        y = motifs.encode(motifs.coarse_grain(x, s), d, seed=seed + s)
        out.append(transitions.joint(y, M, alphas, lags, W=W[:, :len(y)] if len(y) <= W.shape[1] else None))
    return np.stack(out)

def summaries(x, d, alphas, lags, scales, seed=0, W=None):
    """Compressed profiles over (scale, order, lag)."""
    M = math.factorial(d); R = {}
    if W is None: W = bank(alphas, len(x))
    H, IN = [], []
    HT, IT, PE, CO = [], [], [], []
    for s in scales:
        y = motifs.encode(motifs.coarse_grain(x, s), d, seed=seed + s); w = np.ascontiguousarray(W[:, :len(y)])
        F = memory.endpoint(y, M, alphas, w); H.append(entropy.shannon(F)); IN.append(irreversibility.node(F, d))
        if s == scales[0]: R["F"] = F
        A = transitions.joint(y, M, alphas, lags, w)
        HT.append(entropy.transition_entropy(A)); IT.append(irreversibility.transition(A, d)); PE.append(transitions.persistence(A)); CO.append(transitions.concentration(A))
        if s == scales[0]: R["A"] = A
    R.update(H=np.array(H), I_node=np.array(IN), H_trans=np.array(HT), I_trans=np.array(IT), persist=np.array(PE), conc=np.array(CO)); return R
