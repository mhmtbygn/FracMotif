"""E68, E69: records on which the treatments can differ.

skewed : reversible signals with a skewed amplitude, x = exp(z / 2) with z a Gaussian AR(1) process, and the Rossler system at c = 18, which the chaos rule leaves out
power  : persistent and truly irreversible records. The increments of a path are fractional Gaussian noise plus an irreversible component whose increments have the
         standard deviation `strength`. Three components: the logistic map at r = 4 and an AR(1) process with exponential innovations, both added to the increments,
         and the same AR(1) process added to the path, where it rises suddenly and relaxes slowly.
power K runs part K of 2; table writes the summaries."""
import sys, pathlib, time; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from fracmotif import nulls as N, surrogates as su
from experiments.e17_null_families import analyse, stats, SC, NS, OUT
from data_generation import systems as S
from statistics_tools import wilson
n = 4096; HS = (.6, .75, .9); ST = (.25, .5, 1., 2.); COMP = ("logistic map in the increments", "skewed AR(1) in the increments", "skewed AR(1) in the path"); REPS = 200
def ar(e, a):
    from scipy.signal import lfilter
    return lfilter([1.], [1., -a], e)
def component(kind, g):
    if kind.startswith("logistic"):
        z = np.empty(n + 200); z[0] = g.uniform(.1, .9)
        for i in range(1, n + 200): z[i] = 3.99999 * z[i - 1] * (1 - z[i - 1])
        z = z[200:]
    else: z = ar(g.exponential(1., n + 400) - 1, .8)[400:]
    if kind.endswith("path"): z = np.diff(z, prepend=z[0])
    return (z - z.mean()) / z.std()
def treatments(x, g):
    sd = int(g.integers(2 ** 60)); lev = su.level(x, g.random(n)); y = np.diff(x); H = float(N.hurst(x, sd)[0]); fb = N.fbm(H, n, NS, g); line = np.linspace(0, 1, n); yq = N.iaaft(y, NS, g); o = {}
    for nm, z, Q in (("raw", x, N.iaaft(x, NS, g)), ("levelled", lev, N.iaaft(lev, NS, g)), ("increments, summed", x, np.concatenate([np.zeros((NS, 1)), np.cumsum(yq, 1)], 1) + x[0]), ("increments", y, yq), ("fBm parametric, levelled", lev, fb - line * (fb[:, -1:] - fb[:, :1]))):
        V = stats(z, Q, 1, sd, nm == "increments")[:, :3]; o[nm] = (N.pvalue(V)[0], N.combined(V))
        if nm == "levelled": U = stats(np.diff(z), np.diff(Q, axis=1), 1, sd, True)[:, :3]; o["levelled, path and increments"] = (N.combined(np.stack([V[:, 0], U[:, 0]], 1)), N.combined(np.concatenate([V, U], 1)))
    return o
def power(part):
    J = [(h, 0, 0., r) for h in range(len(HS)) for r in range(REPS)] + [(h, k, s, r) for h in range(len(HS)) for k in range(3) for s in ST for r in range(REPS)]; J = [J[i] for i in np.random.default_rng(69).permutation(len(J))][part::2]; rows = []; t0 = time.time()
    for i, (h, k, s, r) in enumerate(J):
        g = np.random.default_rng([6900, h, k, int(100 * s), r]); x = np.cumsum(N.fgn(HS[h], n, 1, g)[0][:n] + (s * component(COMP[k], g) if s else 0))
        for nm, (a, b) in treatments(x, g).items(): rows.append(dict(H=HS[h], component=COMP[k] if s else "none", strength=s, realisation=r, method=nm, p_s1=a, p_comb=b))
        if i % 200 == 0: print(i, len(J), round(time.time() - t0), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "parts" / f"E69_part{part}.csv", index=False)
def skewed():
    rows = []
    for a in (.5, .8, .95):
        for r in range(200): g = np.random.default_rng([6800, int(100 * a), r]); x = np.exp(ar(g.standard_normal(n + 400) * (1 - a * a) ** .5, a)[400:] / 2); rows += [dict(signal="exp(AR(1)/2)", value=a, realisation=r, **q) for q in analyse(x, ("skewed", int(100 * a), r))]
        print(a, flush=True)
    m = pd.read_csv(OUT / "FracMotif15K_metadata.csv", usecols=["noise_level", "system_id", "value", "config_id", "realization_id"]); c = int(m[(m.system_id == "S10") & np.isclose(m.value, 18) & (m.realization_id == 0)].config_id.iloc[0]); P = np.load(OUT / "parents.npy", mmap_mode="r")
    for r in range(20): rows += [dict(signal="Rossler system", value=18., realisation=r, **q) for q in analyse(P[9, c, r].astype(float), ("gen", 9, c, r))]
    pd.DataFrame(rows).to_csv(OUT / "E68_skewed_rows.csv", index=False)
def rate(d, by):
    o = []
    for k, z in d.groupby(by):
        for t in ("s1", "comb"): c = int((z["p_" + t] <= .05).sum()); lo, hi = wilson(c, len(z)); o.append(dict(zip(by, k)) | dict(test=t, n=len(z), rejected=c, rate=c / len(z), lo=lo, hi=hi))
    return pd.DataFrame(o)
def table():
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); d = rate(pd.read_csv(OUT / "E68_skewed_rows.csv"), ["signal", "value", "method"]); d.to_csv(OUT / "E68_skewed.csv", index=False); print((100 * d.pivot(index="method", columns=["test", "signal", "value"], values="rate")).round(1).to_string())
    e = pd.concat([pd.read_csv(OUT / "parts" / f"E69_part{i}.csv") for i in (0, 1)]); e.sort_values(["component", "H", "strength", "realisation", "method"]).to_csv(OUT / "E69_power_rows.csv", index=False); e = rate(e, ["component", "H", "strength", "method"]); e.to_csv(OUT / "E69_power.csv", index=False)
    for t in ("s1", "comb"): print(t); print((100 * e[e.test == t].pivot(index=["component", "H", "strength"], columns="method", values="rate")).round(1).to_string())
if __name__ == "__main__": power(int(sys.argv[2])) if sys.argv[1] == "power" else dict(skewed=skewed, table=table)[sys.argv[1]]()
