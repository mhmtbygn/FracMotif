"""Directed fractional motif graph."""
import numpy as np, networkx as nx
from .entropy import shannon

def spectral_gap(P):
    ev = np.sort(np.abs(np.linalg.eigvals(P)), axis=-1); return 1 - ev[..., -2]

def digraph(A, tol=0.0):
    G = nx.DiGraph(); M = A.shape[-1]; G.add_nodes_from(range(M))
    for i in range(M):
        for j in range(M):
            if A[i, j] > tol: G.add_edge(i, j, weight=float(A[i, j]))
    return G

def directed_laplacian(P):
    """Chung's symmetric Laplacian of an irreducible chain: I-(S+S^T)/2, S=Phi^{1/2} P Phi^{-1/2}."""
    ev, V = np.linalg.eig(P.T); k = np.argmin(np.abs(ev - 1)); phi = np.abs(np.real(V[:, k])); phi /= phi.sum()
    if phi.min() <= 1e-14: raise ValueError("chain is not irreducible")
    S = np.sqrt(phi)[:, None] * P / np.sqrt(phi)[None, :]; return np.eye(len(P)) - (S + S.T) / 2, phi

def summary(A):
    """Graph quantities on the visited, largest strongly connected motif set."""
    G = digraph(A); scc = max(nx.strongly_connected_components(G), key=lambda c: (A[np.ix_(sorted(c), sorted(c))].sum(), len(c)))
    c = sorted(scc); B = A[np.ix_(c, c)]; r = B.sum(1, keepdims=True); out = {}
    out["nodes"] = int((A.sum(0) + A.sum(1) > 0).sum()); out["edges"] = G.number_of_edges(); out["scc_size"] = len(c)
    out["graph_entropy"] = float(shannon(A.ravel()))
    F = (A - A.T); out["net_flow"] = float(np.abs(F).sum() / 2)
    if len(c) > 1 and (r > 0).all():
        P = B / r; out["spectral_gap"] = float(spectral_gap(P)); L, phi = directed_laplacian(P)
        out["laplacian_l2"] = float(np.linalg.eigvalsh(L)[1])
        out["conditional_entropy"] = float((phi * shannon(P)).sum())
        pr = nx.pagerank(digraph(A), weight="weight"); out["pagerank_max"] = float(max(pr.values()))
    else: out.update(spectral_gap=np.nan, laplacian_l2=np.nan, conditional_entropy=0.0, pagerank_max=np.nan)
    return out
