"""Fractional motif irreversibility: Jensen-Shannon divergence between forward and reversed laws."""
import numpy as np
from .entropy import shannon
from .motifs import reversal

def jsd(p, q, axis=-1):
    return np.maximum(shannon((p + q) / 2, axis) - (shannon(p, axis) + shannon(q, axis)) / 2, 0)

def node(F, d):
    return jsd(F, F[..., reversal(d)])

def transition(A, d):
    """Reversal acts on a transition i -> j as R(j) -> R(i); the kernel weight stays with the pair."""
    R = reversal(d); B = np.swapaxes(A, -1, -2)[..., R, :][..., :, R]
    f = lambda Z: Z.reshape(Z.shape[:-2] + (-1,))
    return jsd(f(A), f(B))

