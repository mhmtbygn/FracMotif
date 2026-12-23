"""Fractionally weighted motif entropy (Shannon functional of weighted frequencies)."""
import numpy as np

def shannon(p, axis=-1):
    p = np.asarray(p, float); q = np.where(p > 0, p, 1.0); return -(p * np.log(q)).sum(axis)

def normalized(p, axis=-1): return shannon(p, axis) / np.log(np.shape(p)[axis])

def transition_entropy(A):
    """Conditional entropy H(j | i) of the joint matrix A (nats)."""
    return shannon(A.reshape(A.shape[:-2] + (-1,))) - shannon(A.sum(-1))
