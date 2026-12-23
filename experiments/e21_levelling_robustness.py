"""E59, E60: levelling with measurement noise, with linear, quadratic and cubic trends, and with orders below one.

trend K : rejection rates and floors, part K of 2      alpha : orders below one      table : summary
joint K : the combined test over three scales for the same records, part K of 2 (E70)      jointtable : its summary"""
import sys, pathlib, time; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from fracmotif import nulls as N, surrogates as su, transitions as tr, motifs as mo, irreversibility as ir, kernels as K
from statistics_tools import wilson
OUT = R / "results"; NS = 39; n = 4096; T_ = np.linspace(-1, 1, n)
CON = [("none", 0.)] + [("white noise", s) for s in (.5, 1., 3.)] + [("linear", s) for s in (.1, .5)] + [("quadratic", s) for s in (.1, .5)] + [("cubic", s) for s in (.1, .5)]
def disturb(x, kind, s, g):
    """x has increments of unit variance. White noise: standard deviation s. Trends: the drift per sample is s times a Legendre polynomial of degree 0, 1 or 2 in time."""
    if kind == "none": return x
    if kind == "white noise": return x + s * g.standard_normal(n)
    d = {"linear": np.ones(n), "quadratic": T_, "cubic": (3 * T_ ** 2 - 1) / 2}[kind]; return x + np.cumsum(s * d)
def trend(part, reps=200):
    t0 = time.time(); rows = []
    for i, (kind, s) in enumerate(CON):
        if i % 2 != part: continue
        for H in (.7, .9):
            for r in range(reps):
                g = np.random.default_rng([5900, i, int(100 * H), r]); x = disturb(N.fbm(H, n, 1, g)[0], kind, s, g); a, b = N.match_ends(x); y = np.diff(x)
                for nm, z in (("raw", x), ("levelled", su.level(x, g.random(n))), ("end-point matched", x[a:b]), ("linear detrending", N.detrend(x)), ("quadratic detrending", N.detrend(x, 2)), ("increments, summed", x)):
                    Q = np.cumsum(N.iaaft(y, NS, g), 1) if nm == "increments, summed" else N.iaaft(z, NS, g); v = np.r_[N.irreversibility(z), N.irreversibility(Q)]; rows.append(dict(disturbance=kind, size=s, H=H, realisation=r, method=nm, I=v[0], null=v[1:].mean(), p=N.pvalue(v)))
        print(kind, s, round(time.time() - t0), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "parts" / f"E59_part{part}.csv", index=False)
def joint(part, reps=200):
    from experiments.e17_null_families import stats
    t0 = time.time(); rows = []
    for i, (kind, s) in enumerate(CON):
        if i % 2 != part: continue
        for H in (.7, .9):
            for r in range(reps):
                x = disturb(N.fbm(H, n, 1, np.random.default_rng([5900, i, int(100 * H), r]))[0], kind, s, np.random.default_rng([5901, i, int(100 * H), r])); g = np.random.default_rng([5902, i, int(100 * H), r]); z = su.level(x, g.random(n)); sd = int(g.integers(2 ** 60)); Q = N.iaaft(z, NS, g)
                V = stats(z, Q, 1, sd, False)[:, :3]; U = stats(np.diff(z), np.diff(Q, axis=1), 1, sd, True)[:, :3]; W = stats(x, N.iaaft(x, NS, g), 1, sd, False)[:, :3]
                rows += [dict(disturbance=kind, size=s, H=H, realisation=r, method=m, p=N.combined(v)) for m, v in (("raw", W), ("levelled", V), ("levelled, path and increments", np.concatenate([V, U], 1)))]
        print(kind, s, round(time.time() - t0), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "parts" / f"E70_part{part}.csv", index=False)
def jointtable():
    d = pd.concat([pd.read_csv(OUT / "parts" / f"E70_part{i}.csv") for i in (0, 1)]); o = []
    for k, z in d.groupby(["disturbance", "size", "H", "method"]): c = int((z.p <= .05).sum()); lo, hi = wilson(c, len(z)); o.append(dict(zip(("disturbance", "size", "H", "method"), k)) | dict(n=len(z), rate=c / len(z), lo=lo, hi=hi))
    o = pd.DataFrame(o); o.to_csv(OUT / "E70_robustness_combined.csv", index=False); print((100 * o.pivot(index=["H", "disturbance", "size"], columns="method", values="rate")).round(1).to_string())
def level_kernel(x, w):
    """Subtract the line whose slope is the kernel-weighted mean increment; at alpha = 1 this is the end-to-end line."""
    y = np.diff(x); v = w[:len(y)][::-1]; b = np.dot(v, y) / v.sum(); return x - b * np.arange(len(x))
def alpha():
    AL = (.5, .6, .7, .8, .9, 1.); ks = range(8, 16); rows = []; t0 = time.time(); M = 2 ** 15; W = K.bank(AL, M)
    def I(x, w): s = mo.encode(x, 3, u=_u[:len(x)]); return ir.transition(tr.joint(s, 6, [1.], [1], np.ascontiguousarray(w[None, :len(s)]))[0, 0], 3)
    _u = np.zeros(M)
    for H in (.7, .9):
        g = np.random.default_rng([6000, int(100 * H)]); X = N.fbm(H, M, 400, g)
        for k in ks:
            m = 2 ** k
            for i, a in enumerate(AL):
                Z = np.array([(I(x[:m], W[i]), I(su.level(x[:m], _u[:m]), W[i]), I(level_kernel(x[:m], W[i]), W[i])) for x in X])
                for j, nm in enumerate(("raw", "end-to-end line", "kernel-weighted line")): rows.append(dict(part="floor", H=H, alpha=a, n=m, method=nm, floor=Z[:, j].mean(), se=Z[:, j].std(ddof=1) / len(Z) ** .5))
        print(H, round(time.time() - t0), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "E60_levelling_alpha.csv", index=False); rows = []
    for H in (.7, .9):
        for r in range(200):
            g = np.random.default_rng([6001, int(100 * H), r]); x = N.fbm(H, n, 1, g)[0]; Q0 = N.iaaft(x, NS, g); L = su.level(x, _u[:n]); Q1 = N.iaaft(L, NS, g)
            for a in (.6, .8):
                w = W[AL.index(a)]; Lk = level_kernel(x, w)
                for nm, z, Q in (("raw", x, Q0), ("end-to-end line", L, Q1), ("kernel-weighted line, both", Lk, np.array([level_kernel(q, w) for q in Q1]))): v = np.array([I(z, w)] + [I(q, w) for q in Q]); rows.append(dict(H=H, alpha=a, realisation=r, method=nm, p=N.pvalue(v)))
        print("test", H, round(time.time() - t0), flush=True)
    d = pd.DataFrame(rows); o = []
    for k, z in d.groupby(["H", "alpha", "method"]): c = int((z.p <= .05).sum()); lo, hi = wilson(c, len(z)); o.append(dict(H=k[0], alpha=k[1], method=k[2], n=len(z), rate=c / len(z), lo=lo, hi=hi))
    pd.DataFrame(o).to_csv(OUT / "E60_levelling_alpha_test.csv", index=False)
def table():
    d = pd.concat([pd.read_csv(OUT / "parts" / f"E59_part{i}.csv") for i in (0, 1)]); o = []
    for k, z in d.groupby(["disturbance", "size", "H", "method"]): c = int((z.p <= .05).sum()); lo, hi = wilson(c, len(z)); o.append(dict(zip(("disturbance", "size", "H", "method"), k)) | dict(n=len(z), rate=c / len(z), lo=lo, hi=hi, I=z.I.mean(), null=z.null.mean()))
    o = pd.DataFrame(o); o.to_csv(OUT / "E59_levelling_robustness.csv", index=False); pd.set_option("display.width", 220); print((100 * o.pivot(index=["H", "disturbance", "size"], columns="method", values="rate")).round(1).to_string()); print(o.pivot(index=["H", "disturbance", "size"], columns="method", values="I").round(5).to_string())
    a = pd.read_csv(OUT / "E60_levelling_alpha.csv"); a = a[a.n >= 512]; print(a.groupby(["H", "method", "alpha"]).apply(lambda z: -np.polyfit(np.log(z.n), np.log(z.floor), 1)[0], include_groups=False).unstack().round(3).to_string()); print(pd.read_csv(OUT / "E60_levelling_alpha.csv").query("n==4096").pivot(index=["H", "method"], columns="alpha", values="floor").round(5).to_string()); print(pd.read_csv(OUT / "E60_levelling_alpha_test.csv").round(3).to_string())
if __name__ == "__main__":
    a = sys.argv[1]; trend(int(sys.argv[2])) if a == "trend" else joint(int(sys.argv[2])) if a == "joint" else dict(alpha=alpha, table=table, jointtable=jointtable)[a]()
