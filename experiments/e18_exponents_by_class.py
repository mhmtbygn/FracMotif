"""E51-E53: exponent errors by memory class, against the limit and against the exact finite-n exponent; fresh long-memory records up to 2^18 samples.

python experiments/e18_exponents_by_class.py benchmark | long"""
import sys, pathlib, time, math; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from fracmotif import gauss as Q, theory as T, kernels as K, motifs as mo
from data_generation import gaussian as G, systems as S
OUT = R / "results"; NS = [31, 61, 127, 251, 509, 1021]; AL = [.1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0]
def slope(n, v): return -np.polyfit(np.log(n), np.log(v), 1)[0]
def corr_of(sid, v):
    if sid == "S01": return Q.table_corr(np.r_[1., np.zeros(1100)])
    if sid == "S02":
        M = 8 * 4096; f = np.fft.rfftfreq(M); A = np.zeros(len(f)); A[1:] = f[1:] ** -v; A[-1] /= 2; c = np.fft.irfft(A, M)[:1100]; return Q.table_corr(c / c[0])
    if sid == "S03": return Q.table_corr(T.fgn_cov(v, 1100))
    if sid == "S04": return Q.fgn_corr(v)
    if sid == "S05": return Q.table_corr(T.arfima_cov(v, 1100))
    if sid == "S13": return Q.table_corr(np.exp(-v * np.arange(1100)))
def benchmark():
    e = pd.read_csv(OUT / "E06_benchmark_exponents.csv"); e = e[e.status == "exact"]; P = np.load(OUT / "parents.npy", mmap_mode="r"); rows = []
    rw = {(a, n): T.autocorr(K.fractional(a, n)) for a in AL for n in NS}
    for (sid, c), z in e.groupby(["system_id", "config_id"]):
        v = z.value.iloc[0]
        if sid in ("S06", "S07"):
            s = mo.encode(P[int(sid[1:]) - 1, c, 0].astype(float), 3); L = next(l for l in range(1, 2000) if np.array_equal(s[l:], s[:-l])); I = np.eye(6)[s[:L]]; I = I - I.mean(0); g = np.array([(I * np.roll(I, -h % L, 0)).sum() / L for h in range(L)])[np.arange(1021) % L]; cl = "cyclic"
        else: g = Q.autocovariances(corr_of(sid, v), 1021).sum(0); cl = "long memory" if sid == "S04" and v > .5 else "short memory"
        for q in z.itertuples():
            ex = np.array([(g[0] * rw[q.alpha, n][0] + 2 * np.dot(g[1:n], rw[q.alpha, n][1:])) / T.mass(q.alpha, n) ** 2 for n in NS]); me = np.array([getattr(q, f"V_{n}") for n in NS])
            rows.append(dict(system_id=sid, value=v, memory=cl, alpha=q.alpha, measured=q.exponent, se=q.se, limit=q.theory, exact_finite_n=slope(NS[1:], np.maximum(ex[1:], 1e-30)), variance_ratio=np.exp(np.mean(np.log(np.maximum(me, 1e-30) / np.maximum(ex, 1e-30))))))
    d = pd.DataFrame(rows); d["error_limit"] = (d.measured - d.limit).abs(); d["error_exact"] = (d.measured - d.exact_finite_n).abs(); d["bias_limit"] = d.measured - d.limit; d["bias_exact"] = d.measured - d.exact_finite_n; d.to_csv(OUT / "E51_exponent_by_class_rows.csv", index=False); o = []
    for a, q in (("all orders", d), ("alpha = 1", d[d.alpha == 1])):
        for m, z in list(q.groupby("memory")) + [("all", q)]: o.append(dict(orders=a, memory=m, configurations=z.groupby(["system_id", "value"]).ngroups, pairs=len(z), error_limit=z.error_limit.mean(), max_error_limit=z.error_limit.max(), error_exact=z.error_exact.mean(), max_error_exact=z.error_exact.max(), relative_error_limit=(z.error_limit / z.limit).mean(), relative_error_exact=(z.error_exact / z.exact_finite_n).mean(), bias_limit=z.bias_limit.mean(), bias_exact=z.bias_exact.mean()))
    o = pd.DataFrame(o); o.to_csv(OUT / "E51_exponent_by_class.csv", index=False); print(o.round(4).to_string()); print(d[(d.memory == "long memory") & (d.alpha == 1)].round(3).to_string())
def long(HS=(.55, .65, .75, .85, .95), k1=18, paths=500):
    rows = []; ex = []; N = 2 ** k1; ks = np.arange(6, k1 + 1)
    for H in HS:
        t0 = time.time(); e = G.embed(T.fgn_cov(H, N + 3)); g = np.random.default_rng([5200, int(100 * H)]); p = Q.probabilities(2 ** (2 * H - 1) - 1); V = np.zeros((paths, len(ks)))
        for b in range(paths):
            y = G.sample(e, N + 1, 1, g)[0]; u = y > 0; w = y[:-1] + y[1:] > 0; a, c = u[:-1], u[1:]; s = np.where(w, np.where(a & c, 0, np.where(a, 1, 2)), np.where(a, 3, np.where(c, 4, 5))).astype(np.int8)
            I = np.stack([np.add.reduceat(s == m, np.arange(0, N, 64), dtype=np.int64) for m in range(6)], 1).astype(float)
            for i, k in enumerate(ks): V[b, i] = ((I / 2 ** k - p) ** 2).sum(1).mean(); I = I[0::2] + I[1::2] if len(I) > 1 else I
        m, se = V.mean(0), V.std(0, ddof=1) / paths ** .5; x = Q.variance_uniform(Q.fgn_corr(H), [2 ** int(k) for k in range(6, 42)])
        for i, k in enumerate(ks):
            d = dict(H=H, log2_n=k, variance=m[i], se=se[i], exact=x[i], ratio=m[i] / x[i])
            if i < len(ks) - 1: r = np.log2(V[:, i].mean() / V[:, i + 1].mean()); J = [np.log2(np.delete(V[:, i], z).mean() / np.delete(V[:, i + 1], z).mean()) for z in range(0, paths, 1)] if paths <= 400 else None; bt = np.random.default_rng(0).integers(0, paths, (400, paths)); d.update(local=r, local_se=np.log2(V[:, i][bt].mean(1) / V[:, i + 1][bt].mean(1)).std(), local_exact=np.log2(x[i] / x[i + 1]), limit=2 - 2 * H)
            rows.append(d)
        for i, k in enumerate(range(6, 41)): ex.append(dict(H=H, log2_n=k, exact=x[i], local_exact=np.log2(x[i] / x[i + 1]), limit=2 - 2 * H))
        print(H, round(time.time() - t0), flush=True); q = pd.DataFrame(rows); print(q[q.H == H].round(4).to_string(), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "E52_long_memory_exponents.csv", index=False); pd.DataFrame(ex).to_csv(OUT / "E53_long_memory_exact.csv", index=False)
if __name__ == "__main__": dict(benchmark=benchmark, long=long)[sys.argv[1]]()
