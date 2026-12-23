"""E17, E23, E24, numerical checks, failure conditions, solver verification."""
import sys, pathlib, time, tracemalloc, math; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd, platform, json
import fracmotif as fm
from fracmotif import kernels as K, motifs as mo, memory as me, transitions as tr, irreversibility as ir, entropy as en, theory as T, tensor as te
from data_generation import systems as S, gaussian as G
from baselines import methods as B
OUT = R / "results"; g = np.random.default_rng(8)
# ---- length sensitivity
LN = [256, 512, 1024, 2048, 4096, 8192]; rows = []
W = K.bank([1.0, .5], 8192)
for H in (.2, .5, .8):
    e = G.embed(T.fgn_cov(H, 8193)); est = {(m, n): [] for m in ("turning", "dfa", "lw") for n in LN}
    for r in range(200):
        z = G.sample(e, 8192, 1, g)[0]; x = np.cumsum(z)
        for n in LN:
            s = mo.encode(x[:n], 3); est["turning", n].append(T.hurst_from_turning(np.isin(s, (1, 2, 3, 4)).mean()))
            sc = B.SC[B.SC <= n // 4]; f = [v.mean() for v in B._fluct(z[:n], sc)]; est["dfa", n].append(np.polyfit(np.log(sc), np.log(f), 1)[0] / 2); est["lw", n].append(B.spectrum(z[:n])[3] + .5)
    for (m, n), v in est.items(): v = np.array(v) - H; rows.append(dict(H=H, method=m, n=n, bias=v.mean(), sd=v.std(ddof=1), rmse=np.sqrt((v ** 2).mean()), reps=len(v)))
pd.DataFrame(rows).to_csv(OUT / "E17_length_hurst.csv", index=False); rows = []
for nm, f in (("logistic r=4", lambda n: S.logistic_path(4., g.uniform(.05, .95), n)), ("white noise", lambda n: g.standard_normal(n)), ("fBm H=0.9", lambda n, e=G.embed(T.fgn_cov(.9, 8193)): np.cumsum(G.sample(e, n, 1, g)[0]))):
    for d in (3, 4, 5):
        M = math.factorial(d)
        for n in LN:
            q = []
            for r in range(200):
                s = mo.encode(f(n), d, u=g.random(n)); A = tr.joint(s, M, [1.0, .5], [1], W[:, :len(s)].copy()); q.append([ir.transition(A[0, 0], d), ir.transition(A[1, 0], d), en.shannon(np.bincount(s, minlength=M) / len(s)) / math.log(M)])
            q = np.array(q); rows.append(dict(source=nm, d=d, n=n, I_a1=q[:, 0].mean(), I_a1_sd=q[:, 0].std(ddof=1), I_a05=q[:, 1].mean(), I_a05_sd=q[:, 1].std(ddof=1), H=q[:, 2].mean(), H_sd=q[:, 2].std(ddof=1)))
pd.DataFrame(rows).to_csv(OUT / "E17_length_stats.csv", index=False); print("length", flush=True)
# ---- quantisation and ties (white noise is reversible)
rows = []
for lv in (2, 3, 4, 8, 16, 64, 256, 65536):
    q = []
    for r in range(200):
        z = g.standard_normal(4096); x = np.floor((np.clip(z, -3, 3) + 3) / 6.000001 * lv); u = g.random(4096); a, b = mo.encode(x, 3, u=np.zeros(4096)), mo.encode(x, 3, u=u); pa, pb = np.bincount(a, minlength=6) / 4094, np.bincount(b, minlength=6) / 4094
        q.append([ir.node(pa, 3), ir.node(pb, 3), en.normalized(pa), en.normalized(pb), np.mean(np.diff(x) == 0)])
    q = np.array(q); rows.append(dict(levels=lv, tie_fraction=q[:, 4].mean(), I_order_rule=q[:, 0].mean(), I_dither=q[:, 1].mean(), H_order_rule=q[:, 2].mean(), H_dither=q[:, 3].mean()))
pd.DataFrame(rows).to_csv(OUT / "E42_ties.csv", index=False)
# ---- numerical accuracy of the operator: Float32, FFT, truncation
rows = []; I = (g.random(4096) < 1 / 6).astype(float)
for a in fm.ALPHAS:
    w = K.fractional(a, 4096); t = me.trajectory(I, w); dd = me.trajectory_direct(I, w); w32 = w.astype(np.float32); f32 = np.float32(np.dot(w32, I[::-1].astype(np.float32)) / w32.sum()); r = dict(alpha=a, fft_vs_direct=np.abs(t - dd).max(), float32_abs=abs(float(f32) - dd[-1]))
    for Lm in (64, 256, 1024):
        r[f"trunc_{Lm}"] = float(1 - w[:Lm].sum() / w.sum())
    rows.append(r)
pd.DataFrame(rows).to_csv(OUT / "E31_accuracy.csv", index=False)
# ---- fractional solver
from math import gamma
from scipy.special import gammaln, erfcx
rows = []
for q in (.5, .8, .955, .98, 1.0):
    ml = float(erfcx(1.)) if q == .5 else sum((-1.) ** k * math.exp(-gammaln(q * k + 1)) for k in range(100))
    for h in (.02, .01, .005, .0025): n = round(1 / h); X = np.empty((n + 1, 3)); S.L.sim_frac(2, np.zeros(3), q, np.ones(3), h, n, X); rows.append(dict(test="D^q y = -y, y(0)=1, t=1", q=q, h=h, error=abs(X[-1, 0] - ml)))
x0 = np.array([1., 1., 59.]); p = np.array([10., 60., 8 / 3]); ref = np.empty(41)
def rk(h, n):
    x = x0.copy(); f = lambda y: np.array([10 * (y[1] - y[0]), y[0] * (60 - y[2]) - y[1], y[0] * y[1] - 8 / 3 * y[2]])
    for _ in range(n): k1 = f(x); k2 = f(x + h / 2 * k1); k3 = f(x + h / 2 * k2); k4 = f(x + h * k3); x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x
xr = rk(1e-5, 100000)
for h in (.01, .005, .0025, .00125): n = round(1 / h); X = np.empty((n + 1, 3)); S.L.sim_frac(0, p, 1.0, x0, h, n, X); rows.append(dict(test="Lorenz rho=60, q=1, t=1, against RK4", q=1.0, h=h, error=np.abs(X[-1] - xr).max()))
for q in (.96, .98):
    X = {}
    for h in (.005, .0025, .00125, .000625): n = round(1 / h); Y = np.empty((n + 1, 3)); S.L.sim_frac(0, p, q, x0, h, n, Y); X[h] = Y[-1]
    for h in (.005, .0025, .00125): rows.append(dict(test="Lorenz rho=60, t=1, step halving", q=q, h=h, error=np.abs(X[h] - X[h / 2]).max()))
pd.DataFrame(rows).to_csv(OUT / "E31_solver.csv", index=False); print("solver", flush=True)
# ---- runtime and memory
rows = []; AL, TA, SC = fm.ALPHAS, fm.LAGS, fm.SCALES
def tm(f, k=5):
    f(); q = []
    for _ in range(k): t = time.perf_counter(); f(); q.append(time.perf_counter() - t)
    return float(np.median(q))
for n in [2 ** k for k in range(8, 17)]:
    x = g.standard_normal(n); w = K.bank(AL, n); s = mo.encode(x, 3); I = (s == 0).astype(float); f = lambda op, v: rows.append(dict(operation=op, n=n, seconds=v))
    f("kernel bank, 20 orders", tm(lambda: K.bank(AL, n))); f("motif encoding, d=3", tm(lambda: mo.encode(x, 3))); f("motif encoding, d=5", tm(lambda: mo.encode(x, 5)))
    f("end-point memory, 20 orders", tm(lambda: me.endpoint(s, 6, AL, w[:, :len(s)].copy()))); f("transitions, 20 orders x 8 lags", tm(lambda: tr.joint(s, 6, AL, TA, w[:, :len(s)].copy()))); f("full tensor, d=3", tm(lambda: te.tensor(x, 3, AL, TA, SC, W=w)))
    f("trajectory, FFT", tm(lambda: me.trajectory(I, w[9])))
    if n <= 16384: f("trajectory, direct", tm(lambda: me.trajectory_direct(I, w[9]), 1))
    if n <= 16384: f("sample entropy", tm(lambda: B.sample_entropy(x), 1)); f("recurrence quantification", tm(lambda: B.rqa(x), 1)); f("visibility graphs", tm(lambda: B.visibility(x), 1)); f("DFA", tm(lambda: B.dfa(x)))
pd.DataFrame(rows).to_csv(OUT / "E23_runtime.csv", index=False); rows = []
for n in (4096, 65536):
    x = g.standard_normal(n)
    for nm, f in (("full tensor, d=3", lambda: te.tensor(x, 3, AL, TA, SC)), ("full tensor, d=4", lambda: te.tensor(x, 4, AL, TA, SC)), ("end-point memory, 20 orders", lambda: me.endpoint(mo.encode(x, 3), 6, AL))):
        tracemalloc.start(); f(); rows.append(dict(operation=nm, n=n, peak_MiB=tracemalloc.get_traced_memory()[1] / 2 ** 20)); tracemalloc.stop()
pd.DataFrame(rows).to_csv(OUT / "E24_memory.csv", index=False)
cpu = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if "model name" in l][0]; json.dump(dict(cpu=cpu, python=platform.python_version(), numpy=np.__version__), open(OUT / "environment.json", "w")); print("done")
