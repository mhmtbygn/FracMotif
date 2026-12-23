"""Control kernels: stationary variance floor and tracking of a regime switch (logistic map, r = 3.7 -> 4.0)."""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from data_generation import systems as S
from fracmotif import kernels as K, motifs as mo
OUT = R / "results"; g = np.random.default_rng(7); N = 4096; M = 6
KS = {("uniform", 0): K.uniform(N)}
for a in [.1, .2, .3, .4, .5, .6, .7, .8, .9]: KS["fractional", a] = K.fractional(a, N)
for h in [16, 32, 64, 128, 256, 512, 1024]: KS["exponential", h] = K.exponential(1 / h, N); KS["sliding", h] = K.sliding(h, N)
keys = list(KS); W = np.stack([KS[k] for k in keys]); rows = []
# stationary part: total variance of the motif vector, r = 4
ns = [2 ** k for k in range(5, 13)]; ref = np.bincount(mo.encode(S.logistic_path(4., .2345, 4 * 10 ** 6), 3), minlength=6) / (4 * 10 ** 6 - 2); pre = np.bincount(mo.encode(S.logistic_path(3.7, .2345, 4 * 10 ** 6), 3), minlength=6) / (4 * 10 ** 6 - 2)
REP = 3000; P4 = [np.eye(6)[mo.encode(S.logistic_path(4., g.uniform(.05, .95), N + 2), 3)][::-1] for _ in range(REP)]
for n in ns:
    w = W[:, :n] / W[:, :n].sum(1, keepdims=True); E = np.array([((w @ z[:n] - ref) ** 2).sum(1) for z in P4]); 
    for i, k in enumerate(keys): rows.append(dict(kernel=k[0], parameter=k[1], n=n, var=E[:, i].mean(), se=E[:, i].std(ddof=1) / REP ** .5))
pd.DataFrame(rows).to_csv(OUT / "E22_kernel_variance.csv", index=False)
# tracking: switch m samples before the end of a record of length n; risk about the current law
rows = []; ws = {n: W[:, :n] / W[:, :n].sum(1, keepdims=True) for n in (1024, 4096)}; REP = 1000
Q = [np.eye(6)[mo.encode(S.logistic_path(3.7, g.uniform(.3, .9), N + 2), 3)][::-1] for _ in range(REP)]
for n in (1024, 4096):
    for m in [2 ** k for k in range(3, int(np.log2(n)) + 1)]:
        E = np.empty((REP, len(keys)))
        for i in range(REP): z = np.concatenate([P4[i][:m], Q[i][:n - m]]); E[i] = ((ws[n] @ z - ref) ** 2).sum(1)
        for i, k in enumerate(keys): rows.append(dict(kernel=k[0], parameter=k[1], n=n, m=m, risk=E[:, i].mean(), se=E[:, i].std(ddof=1) / REP ** .5, moved=ws[n][i, :m].sum()))
pd.DataFrame(rows).to_csv(OUT / "E22_tracking.csv", index=False); print("jump", ((ref - pre) ** 2).sum(), "done")
