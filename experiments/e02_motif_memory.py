"""E5: overlap dependence and motif memory transfer; entropy bias and irreversibility floor; ordinal stability."""
import sys, pathlib, ctypes as C; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd, math
import fracmotif as fm
from fracmotif import theory as T, kernels as K, motifs as mo, entropy as en, irreversibility as ir, memory as me
from fracmotif._core import lib
from scipy.special import beta as Beta
from data_generation import gaussian as G
OUT = R / "results"; rng = np.random.default_rng(20262)
def mse(I, w, n, p):
    a, b = C.c_double(0), C.c_long(0); lib.fm_block_mse(np.ascontiguousarray(I, np.uint8), len(I), w[:n].copy(), n, p, C.byref(a), C.byref(b)); return a.value / b.value
# ---- exact overlap covariances, i.i.d. source
rows, lagrows = [], []
for d in (3, 4, 5):
    M = math.factorial(d); J = T.iid_joint(d); p = 1 / M; g0 = p * (1 - p); g = np.array([np.diag(J[j]) - p * p for j in range(d - 1)])
    S = g0 + 2 * g.sum(0); r = {a: T.r_inf(a, np.arange(d)) for a in (.1, .2, .3, .4)}
    for m in range(M):
        rows.append(dict(d=d, motif="".join(map(str, mo.patterns(d)[m])), p=p, long_run_ratio=S[m] / g0,
                         **{f"ratio_a{a}": (g0 * r[a][0] + 2 * (g[:, m] * r[a][1:]).sum()) / (g0 * r[a][0]) for a in r}))
        for j in range(d - 1): lagrows.append(dict(d=d, motif=rows[-1]["motif"], lag=j + 1, cov=g[j, m], corr=g[j, m] / g0))
pd.DataFrame(rows).to_csv(OUT / "E05_overlap_exact.csv", index=False); pd.DataFrame(lagrows).to_csv(OUT / "E05_overlap_lags.csv", index=False)
# Monte Carlo check at d = 3
ov = pd.DataFrame(rows); J = T.iid_joint(3); g = np.zeros((6, 4096)); g[:, 0] = 5 / 36; g[:, 1:3] = np.array([np.diag(J[j]) - 1 / 36 for j in range(2)]).T
rows = []; reps = 20000; Al = (.2, .5, .7, 1.0); n = 4096; W = np.stack([K.fractional(a, n) for a in Al]); acc = np.zeros((reps, 4, 6)); cl = np.zeros((reps, 6))
for i in range(reps):
    s = mo.encode(rng.random(n + 2), 3, u=np.zeros(n + 2)); acc[i] = me.endpoint(s, 6, Al, W)
    if i < 2000:
        I = np.eye(6)[s] - 1 / 6
        for h in range(6): cl[i, h] = (I[:n - 6, 0] * I[h:n - 6 + h, 0]).mean()
for a_i, a in enumerate(Al):
    for m in range(6):
        q = (acc[:, a_i, m] - 1 / 6) ** 2; rows.append(dict(alpha=a, motif=ov.motif[m], var_mc=q.mean(), se=q.std(ddof=1) / reps ** .5, var_exact=T.var_exact(a, g[m], n), var_naive=T.var_exact(a, np.r_[5 / 36, np.zeros(n - 1)], n)))
pd.DataFrame(rows).to_csv(OUT / "E05_overlap_mc.csv", index=False)
pd.DataFrame(dict(lag=range(6), cov_mc=cl[:2000].mean(0), se=cl[:2000].std(0, ddof=1) / 2000 ** .5, cov_exact=[g[0, h] for h in range(6)])).to_csv(OUT / "E05_overlap_lag_mc.csv", index=False)
print("overlap")
# ---- memory transfer
Hs = (.6, .7, .8, .9); L = 2 ** 19; reps = 60; hs = np.unique(np.round(2 ** np.arange(0, 10.01, .5)).astype(int)); ns = [2 ** k for k in range(5, 15)]; Al = (.1, .2, .3, .5, .7, 1.0)
W = {a: K.fractional(a, max(ns)) for a in Al}; cov, var = [], []
for H in Hs:
    e = G.embed(T.fgn_cov(H, L + 3)); r1 = 2 ** (2 * H - 1) - 1; pm = .25 + math.asin(r1) / (2 * math.pi); pt = T.turning_probability(H) / 2
    r2 = (T.fgn_cov(H, 5)[2] - T.fgn_cov(H, 5)[1]) / 1
    # stationary input: increments of fGn have lag-one correlation (2r(1)-r(0)-r(2))/(2(r(0)-r(1)))
    c = T.fgn_cov(H, 5); rs = (2 * c[1] - c[0] - c[2]) / (2 * (c[0] - c[1])); pm_s = .25 + math.asin(rs) / (2 * math.pi); pt_s = (.5 - math.asin(rs) / math.pi) / 2
    tab = {}
    for rep in range(reps):
        x = G.sample(e, L + 2, 1, rng)[0]
        for src, y, a1, a2 in (("fBm", np.cumsum(x), pm, pt), ("fGn", x, pm_s, pt_s)):
            s = mo.encode(y, 3, u=np.zeros(L + 2))
            for nm, codes, p in (("012", (0,), a1), ("peak", (1, 3), a2)):
                I = np.isin(s, codes); Z = I - p; f = np.fft.rfft(Z, 2 * L); ac = np.fft.irfft(np.abs(f) ** 2, 2 * L)[hs] / (len(Z) - hs)
                tab.setdefault(("c", src, nm), []).append(ac)
                tab.setdefault(("v", src, nm), []).append([[mse(I, W[a], n, p) for n in ns] for a in Al])
    ry = T.fgn_cov(H, 2000)[hs]; D1 = T.drift_d3(H)[0]; D2 = T.turning_D2(H)
    for (k, src, nm), v in tab.items():
        v = np.array(v); m, se = v.mean(0), v.std(0, ddof=1) / reps ** .5
        if k == "c":
            for i, hh in enumerate(hs): cov.append(dict(H=H, source=src, motif=nm, lag=hh, cov=m[i], se=se[i], theory=np.nan if src == "fGn" else (D1 ** 2 * ry[i] if nm == "012" else D2 ** 2 / 2 * ry[i] ** 2)))
        else:
            rank = 1 if nm == "012" else 2; be = rank * (2 - 2 * H) if src == "fBm" else np.inf; Cc = (D1 ** 2 * H * (2 * H - 1) if rank == 1 else D2 ** 2 / 2 * (H * (2 * H - 1)) ** 2)
            for i, a in enumerate(Al):
                for j, n in enumerate(ns):
                    asy = 2 * Cc * a * a * Beta(a, 1 - be) / (2 * a - be) * n ** -be if be < 1 and a > be / 2 + 1e-9 else np.nan
                    var.append(dict(H=H, source=src, motif=nm, alpha=a, n=n, var=m[i, j], se=se[i, j], theory_exp=min(2 * a, be, 1), asym=asy))
    print(H, flush=True)
pd.DataFrame(cov).to_csv(OUT / "E05_transfer_cov.csv", index=False); pd.DataFrame(var).to_csv(OUT / "E05_transfer_var.csv", index=False)
# ---- entropy bias and irreversibility floor (reversible sources, p known)
rows = []; ns = [2 ** k for k in range(6, 15)]; Al = (.2, .3, .5, .7, 1.0); reps = 4000; W = np.stack([K.fractional(a, max(ns)) for a in Al]); rev = mo.reversal(3); gapmin = []
for src, H in (("white noise", None), ("fBm H=0.7", .7), ("fBm H=0.9", .9)):
    if H is None: p = np.full(6, 1 / 6)
    else:
        r1 = 2 ** (2 * H - 1) - 1; pm = .25 + math.asin(r1) / (2 * math.pi); pt = T.turning_probability(H) / 4; p = np.array([pm, pt, pt, pt, pt, pm]); e = G.embed(T.fgn_cov(H, max(ns) + 3))
    acc = {n: np.zeros((reps, len(Al), 6)) for n in ns}
    for b in range(reps // 50):
        X = rng.standard_normal((50, max(ns) + 2)) if H is None else np.cumsum(G.sample(e, max(ns) + 2, 50, rng), 1)
        for q in range(50):
            s = mo.encode(X[q], 3, u=np.zeros(max(ns) + 2))
            for n in ns: acc[n][b * 50 + q] = me.endpoint(s[:n], 6, Al, W[:, :n].copy())
    for n in ns:
        F = acc[n]; bias = en.shannon(p) - en.shannon(F); I = ir.jsd(F, F[..., rev]); V = ((F - p) ** 2).mean(0); VD = ((F - F[..., rev]) ** 2).mean(0)
        for i, a in enumerate(Al):
            rows.append(dict(source=src, alpha=a, n=n, bias=bias[:, i].mean(), bias_se=bias[:, i].std(ddof=1) / reps ** .5, lower=V[i].sum() / 2, upper=(V[i] / p).sum(), delta=(V[i] / p).sum() / 2,
                             floor=I[:, i].mean(), floor_se=I[:, i].std(ddof=1) / reps ** .5, f_lower=VD[i].sum() / 8, f_upper=(V[i] / p).sum(), f_delta=(VD[i] / p).sum() / 8, exp=min(2 * a, 1 if H is None else min(1, 2 - 2 * H))))
    print(src, flush=True)
pd.DataFrame(rows).to_csv(OUT / "E05_floor.csv", index=False)
# ---- ordinal stability: flips against the pairwise bound
rows = []
from data_generation.systems import logistic_path
base = {"white noise": rng.standard_normal(200000), "fBm H=0.7 (increment scale)": np.cumsum(G.sample(G.embed(T.fgn_cov(.7, 200001)), 200000, 1, rng)[0]), "logistic r=4": logistic_path(4.0, .3123, 200000)}
for nm, x in base.items():
    for snr in (40, 30, 20, 10, 0):
        sd = x.std() * 10 ** (-snr / 20); ep = rng.standard_normal(len(x)) * sd
        for d in (3, 4, 5):
            s, q = mo.encode(x, d, u=np.zeros(len(x))), mo.encode(x + ep, d, u=np.zeros(len(x))); ch = (s != q)
            V = np.lib.stride_tricks.sliding_window_view(x, d); E = np.abs(np.lib.stride_tricks.sliding_window_view(ep, d)).max(1); gap = np.diff(np.sort(V, 1), axis=1).min(1)
            safe = gap > 2 * E; pair = sum((np.sign(V[:, i] - V[:, j]) != np.sign(V[:, i] + 0 - V[:, j] + np.lib.stride_tricks.sliding_window_view(ep, d)[:, i] - np.lib.stride_tricks.sliding_window_view(ep, d)[:, j])).mean() for i in range(d) for j in range(i))
            F, F2 = np.bincount(s, minlength=math.factorial(d)) / len(s), np.bincount(q, minlength=math.factorial(d)) / len(s)
            rows.append(dict(source=nm, snr=snr, d=d, changed=ch.mean(), changed_when_safe=ch[safe].sum(), safe_fraction=safe.mean(), union_bound=pair, tv_shift=np.abs(F - F2).sum() / 2, entropy_shift=en.shannon(F2) - en.shannon(F)))
pd.DataFrame(rows).to_csv(OUT / "E16_stability.csv", index=False); print("done")
