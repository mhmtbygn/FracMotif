"""E50: rejection rates of the irreversibility test at nominal 5% for nine treatments, at three scales, with a delay embedding and with combined tests.

Usage: python experiments/e17_null_families.py run   (repeat until it prints 'complete'; each call stops after nine minutes)
       python experiments/e17_null_families.py table | check   (check: why end-point matching fails, and the number of surrogate iterations)
The statistic is the lag-one irreversibility at alpha = 1; 39 surrogates; one-sided rank test."""
import sys, pathlib, time; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from fracmotif import nulls as N, surrogates as su
from data_generation import systems as S
from statistics_tools import wilson
OUT = R / "results"; PART = OUT / "parts" / "E50_rows.csv"; NS = 39; HS = (.6, .65, .7, .75, .8, .85, .9, .95); SC = (1, 4, 16); NFBM, NREV = 400, 20
METHODS = ("raw", "end-point matched", "linear detrending", "levelled", "increments, summed", "increments", "fBm parametric", "fBm parametric, levelled", "levelled, path and increments")
def cases():
    m = pd.read_csv(OUT / "FracMotif15K_metadata.csv", usecols=["noise_level", "system_id", "system", "value", "config_id", "realization_id", "regime", "reversible"]); m = m[(m.noise_level == "noise-free") & (m.realization_id == 0)]; o = []
    for i, H in enumerate(HS): o += [("fBm, H > 1/2", "fBm", H, "persistent", ("fbm", i, r)) for r in range(NFBM)]
    for z in m.itertuples():
        s = int(z.system_id[1:]) - 1
        if z.reversible and not (s == 3 and z.value > .5): o += [("reversible", z.system, z.value, z.regime, ("gen", s, z.config_id, r if r < 20 else 1000 + r)) for r in range(NREV)]
        elif z.system_id in ("S06", "S07", "S08") and z.regime == "chaotic": o += [("maps", z.system, z.value, z.regime, ("gen", s, z.config_id, r)) for r in range(20)]
        elif z.system_id in ("S09", "S10", "S11", "S12") and z.regime in ("chaotic", "fractional chaos"): o += [("flows", z.system, z.value, z.regime, ("gen", s, z.config_id, r)) for r in range(20)]
        elif z.system_id == "S15" and not z.reversible: o += [("ASEP, driven", z.system, z.value, z.regime, ("gen", s, z.config_id, r)) for r in range(20)]
    # interleave, so that every partial file covers all classes
    k = np.random.default_rng(50).permutation(len(o)); return [(int(i),) + o[i] for i in k]
_P = None
def series(key):
    global _P
    if key[0] == "fbm": return N.fbm(HS[key[1]], 4096, 1, np.random.default_rng([1701, key[1], key[2]]))[0]
    if _P is None: _P = np.load(OUT / "parents.npy", mmap_mode="r")
    return _P[key[1], key[2], key[3]].astype(float) if key[3] < 20 else S.generate(*key[1:])[0].astype(np.float32).astype(float)
def stats(x, Q, tau, sd, inc=False):
    Z = np.vstack([x[None], Q]); return np.stack([N.irreversibility(Z, scale=s, seed=sd + s, increments=inc) for s in SC] + [N.irreversibility(Z, delay=tau, lag=tau, seed=sd + 77, increments=inc)], 1)
def analyse(x, key):
    g = np.random.default_rng([1750, int(key[0] == "gen") + 2 * (key[0] == "sv"), *key[1:]]); sd = int(g.integers(2 ** 60)); n = len(x); u = g.random(n); lev = su.level(x, u); a, b = N.match_ends(x); xm = x[a:b]; y = np.diff(x); H = float(N.hurst(x, sd)[0]); rows = []
    fb = N.fbm(H, n, NS, g); line = np.linspace(0, 1, n); fl = fb - line * (fb[:, -1:] - fb[:, :1]); yq = N.iaaft(y, NS, g); xs = np.concatenate([np.zeros((NS, 1)), np.cumsum(yq, 1)], 1) + x[0]; dt = N.detrend(x, u=u); tau = N.first_zero(x)
    for nm, z, Q in (("raw", x, None), ("end-point matched", xm, None), ("linear detrending", dt, None), ("levelled", lev, None), ("increments, summed", x, xs), ("increments", y, yq), ("fBm parametric", x, fb), ("fBm parametric, levelled", lev, fl)):
        if Q is None: Q = N.iaaft(z, NS, g)
        V = stats(z, Q, tau, sd, nm == "increments"); p = N.pvalue(V); rows.append(dict(method=nm, length=len(z), tau=tau, H_hat=H, I1=V[0, 0], I1_null=V[1:, 0].mean(), I16=V[0, 2], p_s1=p[0], p_s4=p[1], p_s16=p[2], p_delay=p[3], p_comb=N.combined(V[:, :3]), p_comb_delay=N.combined(V)))
        if nm == "levelled":                                              # the same surrogates, read as paths and as increments; the two readings are combined as the scales are
            U = stats(np.diff(z), np.diff(Q, axis=1), tau, sd, True); T = lambda *k: N.combined(np.concatenate([V[:, list(k)], U[:, list(k)]], 1)); joint = dict(method="levelled, path and increments", length=len(z), tau=tau, H_hat=H, I1=U[0, 0], I1_null=U[1:, 0].mean(), I16=U[0, 2], p_s1=T(0), p_s4=T(1), p_s16=T(2), p_delay=T(3), p_comb=T(0, 1, 2), p_comb_delay=T(0, 1, 2, 3))
    return rows + [joint]
def run(limit=540):
    t0 = time.time(); PART.parent.mkdir(exist_ok=True); done = set(pd.read_csv(PART, usecols=["case"]).case) if PART.exists() else set(); todo = [c for c in cases() if c[0] not in done]; buf = []; k = 0
    def flush():
        if buf: pd.DataFrame(buf).to_csv(PART, mode="a", header=not PART.exists(), index=False); buf.clear()
    for c in todo:
        for r in analyse(series(c[5]), c[5]): buf.append(dict(case=c[0], group=c[1], system=c[2], value=c[3], regime=c[4], **r))
        k += 1
        if k % 50 == 0: flush()
        if time.time() - t0 > limit: break
    flush(); print("done now", k, "left", len(todo) - k, "complete" if k == len(todo) else "", round(time.time() - t0))
def table():
    d = pd.read_csv(PART); rows = []; T = ("p_s1", "p_s4", "p_s16", "p_delay", "p_comb", "p_comb_delay")
    d.sort_values(["case", "method"]).to_csv(OUT / "E50_null_families_rows.csv", index=False, float_format="%.6g")
    def add(level, key, q):
        for m, z in q.groupby("method"):
            for t in T: k = int((z[t] <= .05).sum()); lo, hi = wilson(k, len(z)); rows.append(dict(level=level, **key, method=m, test=t[2:], n=len(z), rejected=k, rate=k / len(z), lo=lo, hi=hi))
    for g, q in d.groupby("group"): add("class", dict(group=g, system="all", value=np.nan), q)
    for (g, s), q in d.groupby(["group", "system"]): add("system", dict(group=g, system=s, value=np.nan), q)
    for (g, s, v), q in d.groupby(["group", "system", "value"]): add("configuration", dict(group=g, system=s, value=v), q)
    e = pd.DataFrame(rows); e.to_csv(OUT / "E50_null_families.csv", index=False); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 500)
    for t in T: print(t); print((100 * e[(e.level == "class") & (e.test == t[2:])].pivot(index="method", columns="group", values="rate")).round(2).to_string())
    print((100 * e[(e.level == "system") & (e.test == "s1")].pivot(index="method", columns=["group", "system"], values="rate")).round(1).T.to_string())
def check(reps=200):
    """E50c. Residual mismatch after end-point matching when a quarter or 45% of the record may be dropped at each side, and levelled surrogates with 20 and 100 iterations."""
    rows = []; t0 = time.time()
    for H in (.7, .9):
        for r in range(reps):
            g = np.random.default_rng([1760, int(100 * H), r]); x = N.fbm(H, 4096, 1, g)[0]; y = np.diff(x)
            for f in (.25, .45):
                a, b = N.match_ends(x, f); z = x[a:b]; Q = N.iaaft(z, NS, g); rows.append(dict(H=H, realisation=r, method=f"end-point matched, {f:.2f}", length=b - a, jump=abs(z[-1] - z[0]), jump_raw=abs(x[-1] - x[0]), p=N.pvalue(np.r_[N.irreversibility(z), N.irreversibility(Q)])))
            z = su.level(x, g.random(4096))
            for it in (20, 100): Q = N.iaaft(z, NS, g, it); rows.append(dict(H=H, realisation=r, method=f"levelled, {it} iterations", length=4096, jump=abs(z[-1] - z[0]), jump_raw=abs(x[-1] - x[0]), p=N.pvalue(np.r_[N.irreversibility(z), N.irreversibility(Q)])))
        print(H, round(time.time() - t0), flush=True)
    d = pd.DataFrame(rows); d["closed"] = d.jump < 1; o = []
    for (H, m), z in d.groupby(["H", "method"]):
        for nm, q in (("all", z), ("ends matched within one increment", z[z.closed]), ("ends not matched", z[~z.closed])):
            if len(q): k = int((q.p <= .05).sum()); lo, hi = wilson(k, len(q)); o.append(dict(H=H, method=m, records=nm, n=len(q), rate=k / len(q), lo=lo, hi=hi, median_length=q.length.median(), median_jump=q.jump.median(), median_jump_raw=q.jump_raw.median()))
    o = pd.DataFrame(o); o.to_csv(OUT / "E50_check.csv", index=False); print(o.round(3).to_string())
if __name__ == "__main__": dict(run=run, table=table, check=check)[sys.argv[1]]()
