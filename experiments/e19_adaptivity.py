"""E54-E57: where an order below one pays. Signals whose motif law changes at unknown times.

exact : risk of every fixed kernel in the idealised model (independent symbols inside a regime, independent regimes), no simulation
sim K : simulated signals (logistic map, AR(1), fractional Gaussian noise, latent long-memory probability), part K of 3
table : merge, intervals and worst-case ratios"""
import sys, pathlib, time; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd, scipy.fft as sf
from scipy.stats import norm
from scipy.linalg import solve_toeplitz
from fracmotif import kernels as K, theory as T, motifs as mo, nulls as NU, gauss as Q
from data_generation import gaussian as G, systems as S
OUT = R / "results"; AL = (.1, .2, .3, .4, .5, .6, .7, .8, .9); GAPS = 2 ** np.arange(4, 15)
def kernel_set(n, dense=False):
    e = 2. ** np.arange(2, 14.01, .25 if dense else 1); a = np.round(np.arange(.05, 1, .05), 2) if dense else AL
    d = {("uniform", 1.): K.uniform(n)}; d.update({("fractional", float(x)): K.fractional(x, n) for x in a}); d.update({("exponential", float(x)): K.exponential(1 / x, n) for x in e}); d.update({("window", float(x)): K.sliding(int(round(x)), n) for x in e if x < n})
    m = sum(K.exponential(1 / x, n) / K.exponential(1 / x, n).sum() for x in 2. ** np.arange(2, 14)); d["equal mixture of exponentials", 0.] = m; return d
def scale_free(mu, lo=16, hi=16384): g = np.arange(lo, hi + 1); p = g ** (-1. - mu); return g, p / p.sum()
def survival(mode, x, n):
    """Correlation c(h) of the regime law: probability that no change falls between two times h apart."""
    h = np.arange(n)
    if mode == "rate": return np.exp(-h / x) if np.isfinite(x) else np.ones(n)
    if mode == "scale free": g, p = scale_free(x); P = np.zeros(n + g[-1] + 2); P[g] = p; tail = np.cumsum(P[::-1])[::-1]; s = np.cumsum(tail[1:][::-1])[::-1]; return (s / s[0])[:n]
    if mode == "long memory": c = T.arfima_cov(x, n); return c / c[0]
def risks(W, c, snr):
    """Squared error for within-regime variance 1 and between-regime variance snr, for normalised kernels."""
    o = []
    for w in W: r = T.autocorr(w); o.append(r[0] + snr * (c[0] + r[0] * c[0] + 2 * np.dot(r[1:], c[1:len(w)]) - 2 * np.dot(w, c[:len(w)])))
    return np.array(o)
def wiener(c, snr): 
    """Smallest risk of any normalised kernel: Toeplitz system with the constraint sum w = 1."""
    a = snr * c.copy(); a[0] += 1; u = solve_toeplitz(a, np.stack([snr * c, np.ones(len(c))], 1)); w = u[:, 0] + (1 - u[:, 0].sum()) / u[:, 1].sum() * u[:, 1]; return w
def exact():
    """Change points at rate 1/T and with scale-free gaps: records of 2^14 samples. Long-memory probability (d = 2 motif, up or down, of a random walk with a weak fractionally integrated drift): records of 2^12 samples, for which the best linear kernel is also computed."""
    rows = []; LM = [(d, s) for d in (.1, .2, .3, .4, .45) for s in (.003, .01, .03, .1, .3, 1.)]; t0 = time.time()
    for n, cases in ((2 ** 14, [("rate", x, s) for x in list(GAPS.astype(float)) + [np.inf] for s in (.01, .03, .1, .3, 1.)] + [("scale free", x, s) for x in (0., .5, 1.) for s in (.01, .03, .1, .3, 1.)]), (2 ** 12, [("long memory", d, s) for d, s in LM])):
        D = kernel_set(n, True); keys = list(D); W = [w / w.sum() for w in D.values()]
        for mode, x, snr in cases:
            c = survival(mode, x, n); rows += [dict(n=n, snr=snr, change=mode, value=x, kernel=k[0], parameter=k[1], risk=v) for k, v in zip(keys, risks(W, c, snr))]
            if mode == "long memory": rows.append(dict(n=n, snr=snr, change=mode, value=x, kernel="best linear kernel", parameter=0., risk=risks([wiener(c, snr)], c, snr)[0]))
        print(n, round(time.time() - t0), flush=True)
    d = pd.DataFrame(rows); d.to_csv(OUT / "E54_adaptivity_exact.csv", index=False); regret(d)
def regret(d):
    d = d[~d.kernel.str.startswith("best")]; b = d.groupby(["snr", "change", "value"]).risk.min().rename("best"); d = d.join(b, on=["snr", "change", "value"]); d["ratio"] = d.risk / d.best; o = []
    for (s, kn, p), z in d[d.change == "rate"].groupby(["snr", "kernel", "parameter"]): o.append(dict(snr=s, kernel=kn, parameter=p, worst_finite=z[np.isfinite(z.value)].ratio.max(), worst_all=z.ratio.max(), mean_finite=z[np.isfinite(z.value)].ratio.mean()))
    o = pd.DataFrame(o); o.to_csv(OUT / "E55_minimax_exact.csv", index=False)
    for c in ("worst_finite", "worst_all"): i = o.groupby(["snr", "kernel"])[c].idxmin(); print(c); print(o.loc[i].pivot(index="kernel", columns="snr", values=c).round(2).to_string()); print(o.loc[i].pivot(index="kernel", columns="snr", values="parameter").round(2).to_string())
    z = d[d.change != "rate"]; i = z.groupby(["snr", "change", "value", "kernel"]).risk.idxmin(); print(z.loc[i].pivot_table(index=["change", "value", "kernel"], columns="snr", values="ratio").round(3).to_string())
# --- simulation
RS = np.array([3.6, 3.7, 3.8, 3.9, 3.95, 4.0]); GAP = 8
def law_logistic():
    f = OUT / "parts" / "law_logistic.npy"
    if not f.exists(): np.save(f, np.array([np.bincount(mo.encode(S.logistic_path(r, .2345, 4 * 10 ** 6), 3), minlength=6) / (4 * 10 ** 6 - 2) for r in RS]))
    return np.load(f)
def regimes(N, mode, x, g):
    """Regime index path."""
    out = np.empty(N, int); t = 0; k = 0
    if mode == "rate": b = np.flatnonzero(g.random(N) < 1 / x)
    else: a, p = scale_free(x); q = np.cumsum(g.choice(a, size=N // 16 + 2, p=p)) - g.integers(0, 16); b = q[(q < N) & (q >= 0)]
    b = np.r_[0, b, N]; return np.repeat(np.arange(len(b) - 1), np.diff(b))
def signal(kind, mode, x, N, g):
    """Indicator matrix (time x symbols) and the current symbol law."""
    if kind == "latent":
        d, s = x; z = G.sample(_emb(d, N), N, 1, g)[0] / np.sqrt(T.arfima_cov(d, 2)[0]); p = norm.cdf(s * z); I = (g.random(N) < p).astype(np.float32); return np.stack([I, 1 - I], 1), np.stack([p, 1 - p], 1)
    j = regimes(N + 2, mode, x, g); k = j.max() + 1
    if kind == "logistic": u = g.integers(0, len(RS), k); s = NU.parameter_path("logistic", RS[u][j], g); L = law_logistic()[u]
    elif kind == "AR(1)": u = g.uniform(-.9, .95, k); s = NU.parameter_path("ar1", u[j], g); L = np.stack([Q.probabilities(-(1 - f) / 2) for f in u])
    M = mo.encode(s, 3); return np.eye(6, dtype=np.float32)[M], L[j[2:]]
_e = {}
def _emb(d, N):
    if d not in _e: _e[d] = G.embed(T.arfima_cov(d, N + 1))
    return _e[d]
SC = [(k, "rate", float(t)) for t in GAPS for k in ("AR(1)", "logistic")] + [(k, "scale free", m) for m in (0., .5, 1.) for k in ("AR(1)", "logistic")] + [("latent", "long memory", (d, s)) for d in (.15, .3, .45) for s in (.25, 1.)]
def simulate(part, parts=3, reps=60, N=2 ** 15):
    D = kernel_set(N); keys = [k for k in D if k[1] <= 2 ** 14]; W = np.stack([D[k] for k in keys]).astype(np.float32); cw = np.cumsum(W.astype(float), 1).astype(np.float32); m = 2 * N; FW = sf.rfft(W, m, axis=1); rows = []; ev = np.arange(N // 2, N, 8); ie = [i for i, k in enumerate(keys) if k[0] in ("exponential", "uniform")]; ia = [i for i, k in enumerate(keys) if k[0] in ("fractional", "uniform")]; t0 = time.time()
    for si, (kind, mode, x) in enumerate(SC):
        if si % parts != part: continue
        for b in range(reps):
            g = np.random.default_rng([5400, si, b]); I, P = signal(kind, mode, x, N, g); I = np.ascontiguousarray(I.T); P = P.T.astype(np.float32); FI = sf.rfft(I, m, axis=1)
            F = np.stack([sf.irfft(FI * fw, m, axis=1)[:, :N] / c for fw, c in zip(FW, cw)])                                     # kernels x symbols x time
            r = ((F[:, :, ev] - P[:, ev]) ** 2).sum(1).mean(1)
            L = np.zeros((len(keys), N)); L[:, GAP:] = ((F[:, :, :-GAP] - I[:, GAP:]) ** 2).sum(1); L = np.cumsum(L, 1)[:, ev]; o = dict(zip(keys, r)); E = F[:, :, ev]
            for nm, ix in (("exponentials", ie), ("orders", ia), ("all kernels", list(range(len(keys))))):
                q = L[ix] - L[ix].min(0); w = np.exp(-q); w /= w.sum(0); o[f"bank of {nm}, weighted", 0.] = ((np.einsum("kt,kst->st", w, E[ix]) - P[:, ev]) ** 2).sum(0).mean(); o[f"bank of {nm}, selected", 0.] = ((E[ix][L[ix].argmin(0), :, np.arange(len(ev))].T - P[:, ev]) ** 2).sum(0).mean()
            rows += [dict(signal=kind, change=mode, value=str(x), realisation=b, kernel=k[0], parameter=k[1], risk=v) for k, v in o.items()]
        print(kind, mode, x, round(time.time() - t0), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "parts" / f"E56_part{part}.csv", index=False)
def table():
    d = pd.concat([pd.read_csv(OUT / "parts" / f"E56_part{i}.csv", dtype={"value": str}) for i in range(3)]); P = d.pivot_table(index=["signal", "change", "value", "realisation"], columns=["kernel", "parameter"], values="risk"); g = np.random.default_rng(56); rows = []; mm = []
    fixed = [c for c in P.columns if not c[0].startswith("bank")]; tuned = [c for c in fixed if c[0] in ("exponential", "window", "uniform")]; BT = {}
    for k, z in P.groupby(level=[0, 1, 2]):
        A = z.to_numpy(); ix = g.integers(0, len(A), (2000, len(A))); B = A[ix].mean(1); BT[k] = B; bt = [P.columns.get_loc(c) for c in tuned]; bestb = B[:, bt].min(1); m = A.mean(0); best = m[bt].min()
        for j, c in enumerate(P.columns): q = B[:, j] / bestb; rows.append(dict(signal=k[0], change=k[1], value=k[2], kernel=c[0], parameter=c[1], risk=m[j], risk_lo=np.quantile(B[:, j], .025), risk_hi=np.quantile(B[:, j], .975), ratio_to_tuned=m[j] / best, ratio_lo=np.quantile(q, .025), ratio_hi=np.quantile(q, .975), n=len(A)))
    r = pd.DataFrame(rows); r.to_csv(OUT / "E56_adaptivity_sim.csv", index=False)
    for s in ("AR(1)", "logistic"):
        ks = [k for k in BT if k[0] == s and k[1] == "rate"]; bt = [P.columns.get_loc(c) for c in tuned]; Z = np.stack([BT[k] / BT[k][:, bt].min(1)[:, None] for k in ks]).max(0); q = r[(r.signal == s) & (r.change == "rate")].groupby(["kernel", "parameter"]).ratio_to_tuned.max()
        for j, c in enumerate(P.columns): mm.append(dict(signal=s, kernel=c[0], parameter=c[1], worst_ratio=q[c], lo=np.quantile(Z[:, j], .025), hi=np.quantile(Z[:, j], .975)))
    mm = pd.DataFrame(mm); mm.to_csv(OUT / "E57_minimax_sim.csv", index=False); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    i = mm.groupby(["signal", "kernel"]).worst_ratio.idxmin(); print(mm.loc[i].round(3).to_string()); i = r.groupby(["signal", "change", "value", "kernel"]).risk.idxmin(); z = r.loc[i]; z["s"] = z.risk.map("{:.5f}".format) + " (" + z.parameter.astype(str) + ") x" + z.ratio_to_tuned.round(3).astype(str); print(z[z.change != "rate"].pivot(index="kernel", columns=["signal", "change", "value"], values="s").T.to_string()); print(z[z.change == "rate"].pivot(index="kernel", columns=["signal", "value"], values="ratio_to_tuned").round(2).T.to_string())
if __name__ == "__main__":
    a = sys.argv[1]; simulate(int(sys.argv[2])) if a == "sim" else dict(exact=exact, table=table)[a]()
