"""E72, E73: number of surrogates and settings of the amplitude-adjusted surrogates.

count K M : nested tests with 39, 99, 199 and 999 surrogates of the same record
settings  : spectral mismatch after 5 to 100 iterations, in single and in double precision, and rejection with 20 and 100 iterations
table"""
import sys, pathlib, time; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from fracmotif import nulls as N, surrogates as su
from experiments.e17_null_families import SC, NS, OUT, cases, series
from experiments.e29_nongaussian_reversible import record
from statistics_tools import wilson
NSUR = (39, 99, 199, 999)
def path_stats(x, Q, sd, inc=False): Z = np.vstack([x[None], Q]); return np.stack([N.irreversibility(Z, scale=s, seed=sd + s, increments=inc) for s in SC], 1)
def both(x, Q, sd): V = path_stats(x, Q, sd); return V, np.concatenate([V, path_stats(np.diff(x), np.diff(Q, axis=1), sd, True)], 1)
def jobs():
    c = cases(); f = [z for z in c if z[1] == "flows"]; v = [z for z in c if z[1] == "reversible"]; h = [z for z in c if z[1].startswith("fBm") and z[3] in (.7, .8, .9) and z[5][2] < 200]
    v = [v[i] for i in np.random.default_rng(73).choice(len(v), 300, replace=False)]; return [(z[1], z[2], z[3], z[5]) for z in h + v + f] + [("SV walk", "SV walk, s = 0.8", .8, ("svw", 4, r)) for r in range(200)]
def load(k): return record(k[1], k[2]) if k[0] == "svw" else series(k)
def count(k, m):
    J = jobs(); J = [J[i] for i in np.random.default_rng(74).permutation(len(J))][k::m]; rows = []; t0 = time.time()
    for i, (g, s, v, key) in enumerate(J):
        r = np.random.default_rng([7300, sum(map(ord, key[0])), *key[1:]]); x = su.level(load(key), r.random(4096)); sd = int(r.integers(2 ** 60)); V, W = both(x, N.iaaft(x, max(NSUR), r), sd)
        for q in NSUR: rows.append(dict(group=g, system=s, value=v, key="-".join(map(str, key)), surrogates=q, p_levelled=N.combined(V[:q + 1]), p_joint=N.combined(W[:q + 1])))
        if i % 100 == 0: print(i, len(J), round(time.time() - t0), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "parts" / f"E72_{k}.csv", index=False)
def mismatch(x, Q): a = np.abs(np.fft.rfft(x - x.mean()))[1:]; b = np.abs(np.fft.rfft(Q - Q.mean(1, keepdims=True), axis=1))[:, 1:]; return np.sqrt(((b - a) ** 2).sum(1) / (a ** 2).sum())
def settings(reps=100):
    c = cases(); L = [z for z in c if z[2] == "Lorenz system"]; S = {"fBm, H = 0.9": [("fbm", 6, r) for r in range(reps)], "white noise": [("wn", 0, r) for r in range(reps)], "SV walk, s = 0.8": [("svw", 4, r) for r in range(reps)], "Lorenz system": [z[5] for z in L[:reps]]}; rows = []; t0 = time.time()
    for nm, K in S.items():
        for r, key in enumerate(K):
            x = np.random.default_rng([7400, r]).standard_normal(4096) if key[0] == "wn" else load(key); g = np.random.default_rng([7401, r]); x = su.level(x, g.random(4096)); sd = int(g.integers(2 ** 60)); s = int(g.integers(2 ** 60)); ref = np.sort(x)
            for it in (5, 10, 20, 50, 100):
                Q = N.iaaft(x, NS, np.random.default_rng(s), it); d = dict(record=nm, realisation=r, iterations=it, precision="single", mismatch=np.median(mismatch(x, Q)), marginal=np.abs(np.sort(Q, 1) - ref).max())
                if it in (20, 100): V, W = both(x, Q, sd); d.update(p_levelled=N.combined(V), p_joint=N.combined(W))
                rows.append(d)
            Q = su.iaaft(np.repeat(x[None], NS, 0), np.random.default_rng(s), 20); V, W = both(x, Q, sd); rows.append(dict(record=nm, realisation=r, iterations=20, precision="double", mismatch=np.median(mismatch(x, Q)), marginal=np.abs(np.sort(Q, 1) - ref).max(), p_levelled=N.combined(V), p_joint=N.combined(W)))
        print(nm, round(time.time() - t0), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "E73_iaaft_settings_rows.csv", index=False)
def table():
    d = pd.concat([pd.read_csv(f) for f in sorted((OUT / "parts").glob("E72_*.csv"))]).sort_values(["key", "surrogates"]); d.to_csv(OUT / "E72_surrogate_count_rows.csv", index=False); o = []; ref = d[d.surrogates == 999].set_index("key")
    for (g, q), z in d.groupby(["group", "surrogates"]):
        for c in ("p_levelled", "p_joint"): k = int((z[c] <= .05).sum()); lo, hi = wilson(k, len(z)); o.append(dict(group=g, surrogates=q, test=c[2:], n=len(z), rejected=k, rate=k / len(z), lo=lo, hi=hi, agreement=((z.set_index("key")[c] <= .05) == (ref.loc[z.key, c] <= .05)).mean()))
    o = pd.DataFrame(o); o.to_csv(OUT / "E72_surrogate_count.csv", index=False); print(o.round(4).to_string())
    e = pd.read_csv(OUT / "E73_iaaft_settings_rows.csv"); e["r_levelled"] = np.where(e.p_levelled.isna(), np.nan, e.p_levelled <= .05); e["r_joint"] = np.where(e.p_joint.isna(), np.nan, e.p_joint <= .05); a = e.groupby(["record", "precision", "iterations"]).agg(n=("mismatch", "size"), mismatch=("mismatch", "median"), marginal=("marginal", "max"), levelled=("r_levelled", "mean"), joint=("r_joint", "mean")).reset_index(); a.to_csv(OUT / "E73_iaaft_settings.csv", index=False); print(a.round(5).to_string())
if __name__ == "__main__": (OUT / "parts").mkdir(parents=True, exist_ok=True); a = sys.argv[1]; count(int(sys.argv[2]), int(sys.argv[3])) if a == "count" else dict(settings=settings, table=table)[a]()
