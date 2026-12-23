"""E77: an application without ground truth. Daily closing values that are distributed with the Python package arch (S&P 500, NASDAQ Composite, WTI crude oil and the VIX index).

The logarithm of the closing value is read as a path. 999 surrogates; amplitude-adjusted surrogates and random signs of the increments (see e29)."""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from fracmotif import nulls as N, surrogates as su
from experiments.e29_nongaussian_reversible import shape, sign_surrogates, two_readings
from experiments.e17_null_families import SC, OUT
NS = 999
def load():
    import arch.data.sp500 as a, arch.data.nasdaq as b, arch.data.wti as c, arch.data.vix as d
    return {"S&P 500": a.load()["Adj Close"], "NASDAQ Composite": b.load()["Adj Close"], "WTI crude oil": c.load().iloc[:, 0], "VIX": d.load().iloc[:, 0]}
if __name__ == "__main__":
    rows = []
    for i, (nm, s) in enumerate(load().items()):
        s = s.replace([np.inf, -np.inf], np.nan).dropna(); s = s[s > 0]; x = np.log(s.values.astype(float)); n = len(x); g = np.random.default_rng([7700, i]); sd = int(g.integers(2 ** 60)); lev = su.level(x, g.random(n)); f = lambda Z: np.stack([N.irreversibility(Z, scale=q, seed=sd + q) for q in SC], 1)
        raw = f(np.vstack([x[None], N.iaaft(x, NS, g)])); L, I, J = two_readings(lev, N.iaaft(lev, NS, g), sd); y = np.diff(x); yq = N.iaaft(y, NS, g); Z = np.vstack([y[None], yq]); U = np.stack([N.irreversibility(Z, scale=q, seed=sd + q, increments=True) for q in SC], 1); sl, si, sj = two_readings(lev, sign_surrogates(x, NS, g), sd)
        rows.append(dict(record=nm, first=str(s.index[0])[:10], last=str(s.index[-1])[:10], n=n, H=float(N.hurst(x, sd)[0]), **shape(x), I_raw=raw[0, 0], I_levelled=f(lev[None])[0, 0], p_raw=N.combined(raw), p_levelled=L, p_increments=N.combined(U), p_joint=J, p_signs_levelled=sl, p_signs_increments=si, p_signs_joint=sj))
    d = pd.DataFrame(rows); d.to_csv(OUT / "E77_market_index.csv", index=False); print(d.round(5).T.to_string())
