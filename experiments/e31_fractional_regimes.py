"""E74, E75: dynamical regime of the fractional Lorenz system, and its irreversibility on records of twice the duration.

growth K M : 20 trajectories per order (extended-precision weights); growth rate of a small perturbation at 20 times, and the 0-1 test for chaos
long K M   : records of 4,096 samples at the sampling interval 0.05 (twice that of the benchmark) for the orders above the stability bound
table"""
import sys, pathlib, time; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from fracmotif import nulls as N, surrogates as su
from data_generation import systems as S
from experiments.e17_null_families import NS, OUT
from experiments.e24_fractional_lorenz import x0_of, XEQ
from experiments.e30_surrogate_settings import both
from statistics_tools import wilson
Q = S.SYSTEMS[11][3]; h = .0025; B, M = 1000, 4096; PATHS = OUT / "parts"; PATHS.mkdir(parents=True, exist_ok=True)
def zero_one(x, g, nc=100):
    """0-1 test of Gottwald and Melbourne with the oscillating term removed; median of the correlation coefficient over nc frequencies."""
    n = len(x); m = n // 10; j = np.arange(1, n + 1); k = np.arange(1, m + 1); z = x - x.mean(); o = []
    for c in g.uniform(np.pi / 5, 4 * np.pi / 5, nc):
        p, q = np.cumsum(x * np.cos(j * c)), np.cumsum(x * np.sin(j * c)); D = np.array([((p[i:i + n - m] - p[:n - m]) ** 2 + (q[i:i + n - m] - q[:n - m]) ** 2).mean() for i in k]) - x.mean() ** 2 * (1 - np.cos(k * c)) / (1 - np.cos(c)); o.append(np.corrcoef(k, D)[0, 1])
    return np.median(o)
def growth(k, m, K=3200):
    rows = []; t0 = time.time(); J = [(c, r) for r in range(20) for c in range(10)][k::m]
    for c, r in J:
        n = (B + M) * 10; st = np.linspace(B * 10, n - K, 20).astype(int); X, D = N.fractional_lorenz_growth(Q[c], x0_of(c, r), h, n, st, K); L = np.log(D / D[:, :1]); s = (L[:, 3200] - L[:, 800]) / (2400 * h); x = X[B * 10:n:10, 0]; np.save(PATHS / f"E74_x_c{c}_r{r}.npy", x)
        rows.append(dict(q=Q[c], realisation=r, rate=s.mean(), rate_first=s[:10].mean(), rate_last=s[10:].mean(), k01=zero_one(x[::10], np.random.default_rng([7500, c, r])), swing_last=np.abs(np.abs(x[-1024:]) - XEQ).max()))
    pd.DataFrame(rows).to_csv(PATHS / f"E74_{k}.csv", index=False); print(k, round(time.time() - t0))
def test(x, key): g = np.random.default_rng([7501, *key]); z = su.level(x, g.random(len(x))); sd = int(g.integers(2 ** 60)); V, W = both(z, N.iaaft(z, NS, g), sd); return dict(I1=V[0, 0], p_levelled=N.combined(V), p_joint=N.combined(W))
def long(k, m):
    rows = []; t0 = time.time(); J = [(c, r) for r in range(20) for c in range(3, 10)][k::m]
    for c, r in J:
        n = B * 10 + M * 20; X = N.fractional_lorenz(Q[c], x0_of(c, r), h, n)[:, 0]; rows.append(dict(q=Q[c], realisation=r, record="4,096 samples at 0.05", **test(X[B * 10:n:20], (0, c, r)))); rows.append(dict(q=Q[c], realisation=r, record="4,096 samples at 0.025", **test(X[B * 10:B * 10 + M * 10:10], (1, c, r))))
    pd.DataFrame(rows).to_csv(PATHS / f"E75_{k}.csv", index=False); print(k, round(time.time() - t0))
def table():
    d = pd.concat([pd.read_csv(f) for f in sorted(PATHS.glob("E74_[0-9]*.csv"))]).sort_values(["q", "realisation"]); d.to_csv(OUT / "E74_fractional_regimes_rows.csv", index=False)
    a = d.groupby("q").agg(rate=("rate", "mean"), rate_min=("rate", "min"), rate_max=("rate", "max"), rate_last=("rate_last", "mean"), rate_last_min=("rate_last", "min"), k01=("k01", "median"), k01_min=("k01", "min"), positive=("rate_last", lambda v: (v > .1).mean())).reset_index(); a.to_csv(OUT / "E74_fractional_regimes.csv", index=False); print(a.round(3).to_string())
    e = pd.concat([pd.read_csv(f) for f in sorted(PATHS.glob("E75_*.csv"))]).sort_values(["record", "q", "realisation"]); e.to_csv(OUT / "E75_fractional_duration_rows.csv", index=False); o = []
    for (rc, q), z in list(e.groupby(["record", "q"])) + [((rc, np.nan), z) for rc, z in e.groupby("record")]:
        for c in ("p_levelled", "p_joint"): k = int((z[c] <= .05).sum()); lo, hi = wilson(k, len(z)); o.append(dict(record=rc, q=q, test=c[2:], n=len(z), rejected=k, rate=k / len(z), lo=lo, hi=hi))
    o = pd.DataFrame(o); o.to_csv(OUT / "E75_fractional_duration.csv", index=False); print(o.round(3).to_string())
if __name__ == "__main__": a = sys.argv[1]; table() if a == "table" else dict(growth=growth, long=long)[a](int(sys.argv[2]), int(sys.argv[3]))
