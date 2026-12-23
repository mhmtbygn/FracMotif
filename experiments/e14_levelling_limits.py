"""E27, E28: variance of the contrast between a rising and a falling motif before and after levelling, and the limit law of the fractional average.

For d = 3 the contrast F_012 - F_210 is the mean sign of the increments up to end terms. For Gaussian increments the covariance of two signs is
(2/pi) arcsin(rho), so the variance is a double sum that needs no simulation. After levelling, Z_t = Y_t - mean(Y) has the covariance
r(s-t) - c_s - c_t + v. The part that is linear in rho is rewritten with sum(Z) = 0, so that no large terms cancel. Short lags are summed one by one
and long lags by quadrature on a geometric grid, which allows record lengths far beyond simulation.
"""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from scipy.stats import kstest, skew, kurtosis
from fracmotif import motifs as mo, kernels as ke, theory as T
from data_generation import gaussian as G
OUT = R / "results"
def cov(h, H):
    h = np.abs(np.asarray(h, float)); x = np.maximum(h, 1e-300)
    with np.errstate(all="ignore"): y = np.where(h > 3e4, H * (2 * H - 1) * x ** (2 * H - 2), .5 * ((h + 1) ** (2 * H) - 2 * h ** (2 * H) + np.abs(h - 1) ** (2 * H)))
    return y
def c_(s, n, H): f = lambda x: (x + 1) ** (2 * H) - x ** (2 * H) if x.max() < 1e4 else np.where(x < 1e4, (x + 1) ** (2 * H) - x ** (2 * H), np.exp(2 * H * np.log(np.maximum(x, 1))) * np.expm1(2 * H * np.log1p(1 / np.maximum(x, 1)))); return (f(s) + f(n - 1 - s)) / (2 * n)
def panels(a, b, m, q=8):
    """Gauss-Legendre nodes on m geometric panels of [a, b], for sums over integers replaced by integrals."""
    e = np.geomspace(a, b, m + 1); x, w = np.polynomial.legendre.leggauss(q); lo, hi = e[:-1, None], e[1:, None]; return ((lo + hi) / 2 + (hi - lo) / 2 * x).ravel(), ((hi - lo) / 2 * w).ravel()
def pair(s, t, n, H, lev):
    r = cov(s - t, H)
    if not lev: return np.arcsin(np.clip(r, -1, 1))
    v = n ** (2 * H - 2.); a, b = c_(s, n, H), c_(t, n, H); k = r - a - b + v; ss, st = 1 - 2 * a + v, 1 - 2 * b + v; q = np.clip(k / np.sqrt(ss * st), -1, 1); return np.arcsin(q) - q + k * (ss ** -.5 - 1) * (st ** -.5 - 1)
def variance(n, H, lev, K=2048):
    if n <= 4096:
        t = np.arange(n, dtype=float); return 2 / np.pi / n ** 2 * sum(pair(np.full(n, s), t, n, H, lev).sum() for s in t)
    def inner(h):                                                       # sum over s of the pair (s, s + h), symmetric in time reversal, so twice one half
        m = n - h; e = m / 2.
        if m <= 4000: s = np.arange(int(m), dtype=float); return pair(s, s + h, n, H, lev).sum()
        s0 = np.arange(256.); x, w = panels(255.5, e, 40, 6); return 2 * pair(s0, s0 + h, n, H, lev).sum() + 2 * (w * pair(x, x + h, n, H, lev)).sum()
    d = inner(0.) + 2 * sum(inner(float(h)) for h in range(1, K)); x, w = panels(K - .5, n - 1., 60, 8); return 2 / np.pi / n ** 2 * (d + 2 * sum(b * inner(a) for a, b in zip(x, w)))
def mc(n, H, paths, g):
    e = G.embed(T.fgn_cov(H, n + 1)); Y = np.concatenate([G.sample(e, n, 200, g) for _ in range(paths // 200)]); a, b = np.sign(Y).mean(1), np.sign(Y - Y.mean(1, keepdims=True)).mean(1); return (a ** 2).mean(), (b ** 2).mean()
def limits():
    rows = []; g = np.random.default_rng(28)
    for n in (1024, 16384):
        P = 20000; W = np.array([ke.fractional(a, n) for a in (.2, .3, .4, .5, .6, .7, .8, 1.)]); F = []
        for b in range(P // 500): x = g.random((500, n + 2)); I = ((x[:, :-2] < x[:, 1:-1]) & (x[:, 1:-1] < x[:, 2:])).astype(float); F.append(I[:, ::-1] @ W.T)
        F = np.concatenate(F)
        for j, a in enumerate((.2, .3, .4, .5, .6, .7, .8, 1.)): z = (F[:, j] - F[:, j].mean()) / F[:, j].std(); rows.append(dict(n=n, alpha=a, skewness=skew(z), excess_kurtosis=kurtosis(z), ks_distance=kstest(z, "norm").statistic, inside_95=(np.abs(z) < 1.96).mean()))
    return pd.DataFrame(rows)
if __name__ == "__main__":
    rows = []; g = np.random.default_rng(27)
    for H in (.6, .7, .8, .9, .95):
        s, l = mc(4096, H, 4000, g)
        for k in list(range(8, 41, 2)):
            for lev in (0, 1):
                v, v2 = variance(2 ** k, H, lev), variance(2 ** (k + 1), H, lev); rows.append(dict(H=H, log2_n=k, input=("raw", "levelled")[lev], variance=v, exponent=-np.log2(v2 / v), limit=(2 - 2 * H, min(1, 6 - 6 * H))[lev], simulated=(s, l)[lev] if k == 12 else np.nan))
        print(pd.DataFrame(rows).query("H==@H").pivot(index="log2_n", columns="input", values=["variance", "exponent", "simulated"]).to_string(), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "E27_levelling_exact.csv", index=False); d = limits(); d.to_csv(OUT / "E28_limit_law.csv", index=False); print(d.to_string())
