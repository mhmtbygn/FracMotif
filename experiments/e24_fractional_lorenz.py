"""E64, E65: motif statistics of the fractional Lorenz system under step halving, and the slow relaxation of its stable foci.

python experiments/e24_fractional_lorenz.py solver Q | foci C | table   (Q = order, C = configuration 0, 1 or 2)
The quadrature weights of the published solver are second differences of k^(q+1) in double precision; their rounding error is compared with weights in extended precision."""
import sys, pathlib, time, math; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from fracmotif import nulls as N, motifs as mo, entropy as en
from data_generation import systems as S
OUT = R / "results"; REP = 6; B, M = 1000, 4096; XEQ = math.sqrt(8 / 3 * 59)
def x0_of(c, r): g = S.rng_of(11, c, r); g.integers(1, 2 ** 62); U = g.random(3); return [1 + U[0], 1 + U[1], 58 + U[2]]
def path(q, sub, x0, exact=True): return N.fractional_lorenz(q, x0, .025 / sub, (B + M) * sub, exact)[::sub, 0][B:B + M]
def slope_v(Xs):
    NS = [61, 127, 251, 509, 1021]; I = np.stack([np.eye(6)[mo.encode(x, 3)] for x in Xs]); p = I.mean((0, 1)); v = [((I[:, :I.shape[1] // n * n] - p).reshape(len(Xs), -1, n, 6).mean(2) ** 2).sum(2).mean() for n in NS]; return -np.polyfit(np.log(NS), np.log(np.maximum(v, 1e-30)), 1)[0]
def solver(c):
    q = S.SYSTEMS[11][3][c]; t0 = time.time(); rows = []
    for sub, ex in ((5, 1), (10, 1), (20, 1), (10, 0)):
        Xs = [path(q, sub, x0_of(c, r), ex) for r in range(REP)]; sl = slope_v(Xs)
        for r, x in enumerate(Xs): I, F = N.irreversibility(x, freq=True); rows.append(dict(q=q, h=.025 / sub, weights="extended precision" if ex else "double precision (published)", realisation=r, entropy=en.shannon(F[0]), turning=F[0, 1:5].sum(), F012=F[0, 0], F210=F[0, 5], I1=I[0], I4=N.irreversibility(x, lag=4)[0], I16=N.irreversibility(x, scale=16)[0], exponent=sl))
        print(q, sub, ex, round(time.time() - t0), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "parts" / f"E64_c{c}.csv", index=False)
def foci(c):
    q = S.SYSTEMS[11][3][c]; P = np.load(OUT / "parents.npy", mmap_mode="r"); X = np.array([path(q, 10, x0_of(c, r)) for r in range(20)]); np.save(OUT / "parts" / f"E65_c{c}.npy", X)
def table():
    d = pd.concat([pd.read_csv(OUT / "parts" / f"E64_c{c}.csv") for c in (0, 2, 4, 6, 8)]); d.to_csv(OUT / "E64_solver_statistics.csv", index=False); pd.set_option("display.width", 250); c_ = ["entropy", "turning", "F012", "F210", "I1", "I4", "I16", "exponent"]; g = d.groupby(["q", "weights", "h"])[c_]; print(g.mean().round(4).to_string()); print(g.std().round(4).to_string()); o = []
    for q, z in d.groupby("q"):
        a = z[z.weights.str.startswith("ext")]
        for k in c_[:-1]: u = a[a.h == .0025].set_index("realisation")[k]; v = a[a.h == .00125].set_index("realisation")[k]; w = z[z.weights.str.startswith("dou")].set_index("realisation")[k]; f = u - v; o.append(dict(q=q, statistic=k, step_0025=u.mean(), step_00125=v.mean(), difference=f.mean(), se=f.std(ddof=1) / len(f) ** .5, sd_between_realisations=v.std(ddof=1), published_weights=w.mean()))
    o = pd.DataFrame(o); o["t"] = o.difference / o.se; o.to_csv(OUT / "E64_solver_halving.csv", index=False); print(o.round(4).to_string())
    P = np.load(OUT / "parents.npy", mmap_mode="r"); rows = []; seg = np.array_split(np.arange(M - 2), 8)
    for c in (0, 1, 2):
        X = np.load(OUT / "parts" / f"E65_c{c}.npy"); Y = P[11, c].astype(float); q = S.SYSTEMS[11][3][c]
        for nm, Z in (("published record", Y), ("extended-precision weights", X)):
            sM = np.array([mo.encode(z, 3) for z in Z]); mono = np.isin(sM, (0, 5)); last = np.array([np.flatnonzero(~m)[-1] if (~m).any() else 0 for m in mono]); big = np.array([(np.flatnonzero(np.abs(np.abs(z) - XEQ) > 5)[-1] if (np.abs(np.abs(z) - XEQ) > 5).any() else 0) for z in Z]); dev = np.abs(np.abs(Z) - XEQ)[:, -1024:]; t = np.arange(B + M - 1024, B + M) * .025
            ok = np.array([m[-1024:].all() for m in mono]); sl = [np.polyfit(np.log(t), np.log(v), 1)[0] for v, k in zip(dev, ok) if k]
            half = [slope_v([z[:2048] for z in Z]), slope_v([z[2048:] for z in Z])] if False else [np.nan] * 2
            rows.append(dict(q=q, record=nm, exponent=slope_v(Z), ties=np.mean(np.diff(Z, axis=1) == 0), monotone_only_last_1024=ok.mean(), last_turning_median=np.median(last), last_large_swing_min=big.min(), last_large_swing_median=np.median(big), last_large_swing_max=big.max(), tail_exponent=np.mean(sl) if sl else np.nan, **{f"monotone_{i + 1}": mono[:, k].mean() for i, k in enumerate(seg)}, **{f"spread_{i + 1}": np.median([np.ptp(z[k] - np.linspace(z[k[0]], z[k[-1]], len(k))) for z in Z]) for i, k in enumerate(seg)}))
    r = pd.DataFrame(rows); r.to_csv(OUT / "E65_stable_foci.csv", index=False); print(r.round(6).T.to_string())
if __name__ == "__main__":
    a = sys.argv[1]; table() if a == "table" else dict(solver=solver, foci=foci)[a](int(sys.argv[2]))
