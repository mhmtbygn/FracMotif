"""E58: is the irreversibility of the driven exclusion process the jump at the seam of the ring?

The uniform measure is stationary, and the time-reversed process is the process with the opposite drive, which is the mirror image of the original one.
A scalar observable that a reflection of the ring leaves unchanged is therefore reversible at every drive. The published observable sum(i n_i)/L changes its
sign under the reflection (up to a constant), so all of its irreversibility is an up-down asymmetry of the scalar series."""
import sys, pathlib, time; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from fracmotif import nulls as N, surrogates as su, motifs as mo, irreversibility as ir
from statistics_tools import wilson
OUT = R / "results"; U = (.5, .55, .6, .65, .7, .75, .8, .85, .9, 1.); NS = 39; REP = 60; n = 4096
OBS = {"sawtooth (published)": 0, "sawtooth, sweeps without a seam crossing": -1, "seam jump removed, levelled": 1, "cosine mode (even)": 3, "occupation of half the ring (even)": 5, "cosine plus second harmonic (not even)": 4}
def no_seam(x, q, seed):
    """Irreversibility of the motif pairs whose four samples contain no net seam crossing, and its floor from random reversal of blocks of 64 pairs."""
    s = mo.encode(x, 3, seed=seed); ok = (q[1:-2] == 0) & (q[2:-1] == 0) & (q[3:] == 0); a, b = s[:-1][ok], s[1:][ok]; Rv = np.array([5, 3, 4, 1, 2, 0]); g = np.random.default_rng(seed); blk = np.arange(len(a)) // 64
    def I(flip): A = np.bincount(np.where(flip, 6 * Rv[b] + Rv[a], 6 * a + b), minlength=36).reshape(6, 6) / len(a); return ir.transition(A, 3)
    v = I(np.zeros(len(a), bool)); Z = np.array([I((g.random(blk[-1] + 1) < .5)[blk]) for _ in range(NS)]); return v, Z.mean(), (1 + (Z >= v).sum()) / (NS + 1), len(a)
if __name__ == "__main__":
    t0 = time.time(); rows = []
    for i, p in enumerate(U):
        for r in range(REP):
            g = np.random.default_rng([5800, i, r]); X = N.asep(p, n, int(g.integers(2 ** 62)))
            for nm, k in OBS.items():
                if k == -1: v, m, pv, c = no_seam(X[0], X[2], int(g.integers(2 ** 31))); rows.append(dict(u=p, observable=nm, realisation=r, I=v, null=m, p=pv, pairs=c, crossing_share=np.mean(X[2] != 0))); continue
                x = su.level(X[k], g.random(n)) if k == 1 else X[k]; Q = N.iaaft(x, NS, g); sd = int(g.integers(2 ** 60)); v = N.irreversibility(np.vstack([x[None], Q]), seed=sd); d = np.diff(x); rows.append(dict(u=p, observable=nm, realisation=r, I=v[0], null=v[1:].mean(), p=N.pvalue(v), pairs=n - 3, crossing_share=np.mean(X[2] != 0), up_share=np.mean(d > 0), skew=((d - d.mean()) ** 3).mean() / d.std() ** 3))
        print(p, round(time.time() - t0), flush=True)
    d = pd.DataFrame(rows); d.to_csv(OUT / "E58_asep_seam_rows.csv", index=False); o = []
    for (nm, u), z in d.groupby(["observable", "u"]): k = int((z.p <= .05).sum()); lo, hi = wilson(k, len(z)); o.append(dict(observable=nm, u=u, I=z.I.mean(), I_se=z.I.std(ddof=1) / len(z) ** .5, null=z.null.mean(), n=len(z), rejected=k, rate=k / len(z), lo=lo, hi=hi, pairs=z.pairs.mean(), crossing_share=z.crossing_share.mean(), skew=z["skew"].mean()))
    for nm, z in d[d.u > .5].groupby("observable"): k = int((z.p <= .05).sum()); lo, hi = wilson(k, len(z)); o.append(dict(observable=nm, u=np.nan, I=z.I.mean(), null=z.null.mean(), n=len(z), rejected=k, rate=k / len(z), lo=lo, hi=hi))
    o = pd.DataFrame(o); o.to_csv(OUT / "E58_asep_seam.csv", index=False); print(o.round(4).to_string())
