"""Drift derivative D1 of the motif 1032 for fBm, before (s = 1) and after averaging over two samples (s = 2), by simulation with common random numbers and antithetic pairs. It changes sign near H = 0.906 for s = 1."""
import numpy as np
g = np.random.default_rng(77); Z = np.concatenate([(z := g.standard_normal((4_000_000, 3))), -z])
P = (1, 0, 3, 2)
def corr(H, s):
    r = lambda k: .5 * (abs(k + 1) ** (2 * H) - 2 * abs(k) ** (2 * H) + abs(k - 1) ** (2 * H))
    w = np.convolve(np.ones(s), np.ones(s)); c = lambda k: sum(w[i] * w[j] * r(k * s + i - j) for i in range(len(w)) for j in range(len(w)))
    v = np.array([c(k) for k in range(3)]); return v / v[0]
def D1(H, s):
    v = corr(H, s); S = np.array([[v[abs(i - j)] for j in range(3)] for i in range(3)]); Y = Z @ np.linalg.cholesky(S).T; X = np.concatenate([np.zeros((len(Y), 1)), np.cumsum(Y, 1)], 1)
    o = [sorted(range(4), key=lambda i: P[i])][0]; m = (X[:, o[0]] < X[:, o[1]]) & (X[:, o[1]] < X[:, o[2]]) & (X[:, o[2]] < X[:, o[3]])
    a = Y @ np.linalg.solve(S, np.ones(3)); q = m * a; return q.mean(), q.std() / len(q) ** .5
for s in (1, 2):
    for H in (.70, .7018, .85, .90, .906, .91, .92): print(s, H, *(f"{x:.3e}" for x in D1(H, s)))
