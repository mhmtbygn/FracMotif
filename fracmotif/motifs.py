"""Ordinal motif coding, shape classes, reversal map and coarse graining."""
import itertools, math
import numpy as np
from ._core import lib

def patterns(d):
    """Rank vectors in code order: PATTERNS[c][i] is the rank of the i-th sample."""
    return np.array(list(itertools.permutations(range(d))))

def dither(n, seed): return np.random.default_rng(seed).random(n)

def encode(x, d=3, delay=1, u=None, seed=0):
    x = np.ascontiguousarray(x, dtype=np.float64); n = len(x)
    if u is None: u = dither(n, seed)
    s = np.empty(max(n - (d - 1) * delay, 0), np.int32)
    lib.fm_encode(x, np.ascontiguousarray(u, dtype=np.float64), n, d, delay, s); return s

def reversal(d):
    """R[c]: code of the time-reversed pattern."""
    P = patterns(d); idx = {tuple(p): i for i, p in enumerate(P)}
    return np.array([idx[tuple(p[::-1])] for p in P])

def shape_classes():
    """d = 3 shape motifs: 0 monotone, 1 peak, 2 valley; they are the reversal classes."""
    out = []
    for p in patterns(3):
        out.append(1 if p[1] == 2 else 2 if p[1] == 0 else 0)
    return np.array(out)

def coarse_grain(x, s):
    """Means over consecutive non-overlapping blocks of length s; incomplete block dropped at the start."""
    if s == 1: return np.asarray(x, float)
    x = np.asarray(x, float); m = len(x) // s
    return x[len(x) - m * s:].reshape(m, s).mean(1)
