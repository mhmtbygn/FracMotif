"""E1, E3, E4: kernel accuracy, independent convergence, (alpha, beta) regimes."""
import sys, json, pathlib; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
import fracmotif as fm
from fracmotif import theory as T, kernels as K
from data_generation import gaussian as G
OUT = R / "results"; AL = fm.ALPHAS; rng = np.random.default_rng(20261)
# ---- kernel
rows = []
for a in AL:
    n = 10 ** 6; w = K.fractional(a, n); g = K.fractional_gamma(a, n)
    f = np.empty(n, np.float32); f[0] = 1; r32 = ((np.arange(1, n, dtype=np.float32) - np.float32(1) + np.float32(a)) / np.arange(1, n, dtype=np.float32)); f[1:] = np.cumprod(r32, dtype=np.float32)
    wL = np.cumprod(np.r_[np.longdouble(1), (np.arange(1, n, dtype=np.longdouble) - 1 + np.longdouble(a)) / np.arange(1, n, dtype=np.longdouble)])
    from math import gamma
    asy = [abs(w[k] / (k ** (a - 1) / gamma(a)) - 1) for k in (10, 100, 1000)]
    rows.append(dict(alpha=a, rec64_vs_longdouble=float(np.max(np.abs(w / wL - 1))), gammaln_vs_longdouble=float(np.max(np.abs(g / wL - 1))), rec32_vs_longdouble=float(np.max(np.abs(f / wL - 1))),
                     mass_rel_err=float(abs(w.sum() / K.mass(a, n) - 1)), asym_err_k10=asy[0], asym_err_k100=asy[1], asym_err_k1000=asy[2],
                     **{f"trunc_mass_L{L}": float(w[:L].sum() / w[:4096].sum()) for L in (64, 256, 1024)}))
pd.DataFrame(rows).to_csv(OUT / "E01_kernel.csv", index=False)
# ---- independent indicators: exact and Monte Carlo
p = 1 / 6; ns = [2 ** k for k in range(4, 21)]; rows = []
nm = [2 ** k for k in range(4, 13)]; reps = 20000; W = {a: K.fractional(a, 4096) for a in AL}
S = {(a, n): [] for a in AL for n in nm}
for b in range(20):
    I = (rng.random((reps // 20, 4096)) < p).astype(np.float64)
    for n in nm:
        w = np.stack([W[a][:n] / W[a][:n].sum() for a in AL]); F = I[:, :n][:, ::-1] @ w.T
        for i, a in enumerate(AL): S[a, n].append((F[:, i] - p) ** 2)
for a in AL:
    gam = np.zeros(ns[-1]); gam[0] = p * (1 - p)
    for n in ns:
        w = K.fractional(a, n); v = p * (1 - p) * (w ** 2).sum() / w.sum() ** 2; asy = T.asymptotic(a, np.inf, 0, gam[:4], n)
        row = dict(alpha=a, n=n, var_exact=v, var_asym=asy, ratio=v / asy)
        if n in nm: e = np.concatenate(S[a, n]); row.update(var_mc=e.mean(), mc_se=e.std(ddof=1) / np.sqrt(len(e)))
        rows.append(row)
pd.DataFrame(rows).to_csv(OUT / "E03_iid.csv", index=False)
# ---- dependent indicators I = 1(xi > 0), corr(xi) = (1+h)^-beta, gamma(h) = asin(rho)/(2 pi) ~ h^-beta/(2 pi)
C = 1 / (2 * np.pi); N = 2 ** 21; h = np.arange(N, dtype=float); rows = []
betas = [round(.1 * i, 1) for i in range(1, 21)]
for be in betas:
    gam = np.arcsin((1 + h) ** -be) / (2 * np.pi)
    for a in AL:
        v = {n: T.var_exact(a, gam, n) for n in (2 ** 10, 2 ** 11, 2 ** 16, 2 ** 17, 2 ** 20, 2 ** 21)}
        n = 2 ** 21; asy = T.asymptotic(a, be, C, gam, n)
        rows.append(dict(alpha=a, beta=be, theory=min(2 * a, be, 1), slope_2_10=-np.log2(v[2 ** 11] / v[2 ** 10]), slope_2_16=-np.log2(v[2 ** 17] / v[2 ** 16]), slope_2_20=-np.log2(v[2 ** 21] / v[2 ** 20]),
                         var_2_21=v[n], asym_2_21=asy, ratio=v[n] / asy, critical=abs(a - min(be, 1) / 2) < 1e-9))
pd.DataFrame(rows).to_csv(OUT / "E04_map_exact.csv", index=False)
# Monte Carlo
Bm, Am = [.2, .4, .6, .8, 1.0, 1.5], [.1, .2, .3, .4, .5, .7, 1.0]; nm = [2 ** k for k in range(6, 15)]; L = 2 ** 14; rows = []
for be in Bm:
    e = G.embed((1 + np.arange(L + 1.)) ** -be); acc = {(a, n): [] for a in Am for n in nm}
    for b in range(40):
        I = (G.sample(e, L, 100, rng) > 0).astype(float)
        for n in nm:
            w = np.stack([K.fractional(a, n) for a in Am]); w /= w.sum(1, keepdims=True); F = I[:, :n][:, ::-1] @ w.T
            for i, a in enumerate(Am): acc[a, n].append((F[:, i] - .5) ** 2)
    gam = np.arcsin((1 + h[:L]) ** -be) / (2 * np.pi)
    for (a, n), q in acc.items():
        q = np.concatenate(q); rows.append(dict(alpha=a, beta=be, n=n, var_mc=q.mean(), se=q.std(ddof=1) / np.sqrt(len(q)), var_exact=T.var_exact(a, gam, n), reps=len(q)))
pd.DataFrame(rows).to_csv(OUT / "E04_mc.csv", index=False)
# antipersistent linear input (theta < 0) and its sign indicator
rows = []
for H in (.1, .2, .3, .4):
    g = T.fgn_cov(H, 2 ** 20)
    # closed covariance loses digits at large lags; use the asymptotic series beyond 1e3
    k = np.arange(1000, 2 ** 20, dtype=float); z = 1 / k ** 2
    g[1000:] = H * (2 * H - 1) * k ** (2 * H - 2) * (1 + (2 * H - 2) * (2 * H - 3) / 12 * z + (2 * H - 2) * (2 * H - 3) * (2 * H - 4) * (2 * H - 5) / 360 * z ** 2)
    gi = np.arcsin(g) / (2 * np.pi)
    for a in AL:
        n = 2 ** 20; f = lambda q: -np.log2(T.var_exact(a, q, n) / T.var_exact(a, q, n // 2))
        be = 2 - 2 * H; const = np.nan
        if a > be / 2 + 1e-9:
            from scipy.special import gamma as Ga
            const = 2 * H * (2 * H - 1) * a ** 2 * Ga(a) * Ga(1 - be) / Ga(a + 1 - be) / (2 * a - be) * n ** (-be)
        rows.append(dict(H=H, alpha=a, theory_linear=min(2 * a, be), slope_linear=f(g), theory_sign=min(2 * a, 1), slope_sign=f(gi), ratio_linear=T.var_exact(a, g, n) / const))
pd.DataFrame(rows).to_csv(OUT / "E04_antipersistent.csv", index=False)
print("done")
