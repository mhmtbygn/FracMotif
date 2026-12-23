"""E71: reversible processes outside the Gaussian class.

run K M : part K of M of the nine treatments on 14 reversible models, 400 records of 4,096 samples each
length K M : the stochastic-volatility walk at 1,024 and 16,384 samples, 200 records each
signs   : the levelled path and its increments ranked among copies of the record whose increments keep their size and receive random signs, for the models with independent signs
law     : variance of the contrast F012 - F210 of a stochastic-volatility walk before and after levelling, against its closed form
table   : summaries
All models are reversible in the sense used here: the increments, read backwards with changed sign, have the same law."""
import sys, pathlib, time; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from scipy.signal import lfilter
from fracmotif import nulls as N, surrogates as su
from experiments.e17_null_families import analyse, OUT, SC, NS
from statistics_tools import wilson
n0 = 4096; REP = 400
def ar(a, g, n): e = g.standard_normal(n) * np.sqrt(1 - a * a); e[0] = g.standard_normal(); return lfilter([1.], [1., -a], e)
def noise(H, g, n): return N.fgn(H, n, 1, g)[0][:n]
def sv(s, vol, driver): return lambda g, n: np.cumsum(np.exp(s * vol(g, n)) * driver(g, n))
white = lambda g, n: g.standard_normal(n); short = lambda g, n: ar(.98, g, n); longv = lambda g, n: noise(.9, g, n); f8 = lambda g, n: noise(.8, g, n)
MODELS = {"Gaussian random walk": lambda g, n: np.cumsum(white(g, n)), "fBm, H = 0.8": lambda g, n: np.cumsum(f8(g, n)),
          "SV walk, s = 0.2": sv(.2, short, white), "SV walk, s = 0.4": sv(.4, short, white), "SV walk, s = 0.8": sv(.8, short, white), "SV walk, long-memory volatility, s = 0.8": sv(.8, longv, white),
          "volatility-modulated fGn, H = 0.8, s = 0.4": sv(.4, short, f8), "volatility-modulated fGn, H = 0.8, s = 0.8": sv(.8, short, f8),
          "sum of sinh(fGn), H = 0.8": lambda g, n: np.cumsum(np.sinh(f8(g, n))), "sum of cubed fGn, H = 0.8": lambda g, n: np.cumsum(f8(g, n) ** 3),
          "squared AR(1), 0.95": lambda g, n: ar(.95, g, n) ** 2, "squared fGn, H = 0.9": lambda g, n: noise(.9, g, n) ** 2, "exp(AR(1)), 0.95": lambda g, n: np.exp(ar(.95, g, n)), "cubed AR(1), 0.95": lambda g, n: ar(.95, g, n) ** 3}
KEYS = list(MODELS)
def record(i, r, n=n0): return MODELS[KEYS[i]](np.random.default_rng([7100, i, r, n]), n)
def shape(x): y = np.diff(x); z = (y - y.mean()) / y.std(); a = np.abs(z) - np.abs(z).mean(); return dict(kurtosis=(z ** 4).mean() - 3, vol_acf1=(a[1:] * a[:-1]).mean() / a.var())
def job(J, part, name):
    rows = []; t0 = time.time()
    for k, (i, r, n) in enumerate(J):
        x = record(i, r, n); s = shape(x)
        for q in analyse(x, ("sv", i, r, n)): rows.append(dict(model=KEYS[i], n=n, realisation=r, **s, **q))
        if k % 200 == 0: print(k, len(J), round(time.time() - t0), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "parts" / f"{name}_{part}.csv", index=False)
def run(k, m): J = [(i, r, n0) for i in range(len(KEYS)) for r in range(REP)]; job([J[i] for i in np.random.default_rng(71).permutation(len(J))][k::m], k, "E71_run")
def length(k, m): J = [(4, r, n) for n in (1024, 16384) for r in range(200)]; job([J[i] for i in np.random.default_rng(72).permutation(len(J))][k::m], k, "E71_length")
def law(reps=4000, n=n0):
    """n Var of the mean sign of the increments (the contrast up to two end terms): 1 before levelling and 1 - (4/pi) exp(s^2) + (2/pi) exp(3 s^2) after it."""
    rows = []
    for s in (0., .2, .4, .6, .8, 1.):
        g = np.random.default_rng([7200, int(10 * s)]); a, b = [], []
        for _ in range(reps // 200):
            e = g.standard_normal((200, n)) * np.sqrt(1 - .98 ** 2); e[:, 0] = g.standard_normal(200); h = lfilter([1.], [1., -.98], e, axis=1); Y = np.exp(s * h) * g.standard_normal((200, n)); a.append(np.sign(Y).mean(1)); b.append(np.sign(Y - Y.mean(1, keepdims=True)).mean(1))
        a, b = np.concatenate(a), np.concatenate(b); se = lambda v: np.std((v - v.mean()) ** 2, ddof=1) / len(v) ** .5 * n; rows.append(dict(s=s, n=n, reps=len(a), raw=n * a.var(), raw_se=se(a), levelled=n * b.var(), levelled_se=se(b), exact_levelled=1 - 4 / np.pi * np.exp(s * s) + 2 / np.pi * np.exp(3 * s * s)))
    d = pd.DataFrame(rows); d.to_csv(OUT / "E71_sv_variance.csv", index=False); print(d.round(4).to_string())
def sign_surrogates(x, ns, g):
    """Levelled copies of a path whose increments keep their absolute value and receive independent random signs. The rank test is exact if the signs of the increments are independent fair coins given their absolute values."""
    y = np.diff(x); q = np.abs(y) * g.choice([-1., 1.], (ns, len(y))); X = np.concatenate([np.zeros((ns, 1)), np.cumsum(q, 1)], 1); return X - np.linspace(0, 1, len(x)) * X[:, -1:]
def two_readings(x, Q, sd):
    f = lambda Z, inc: np.stack([N.irreversibility(Z, scale=s, seed=sd + s, increments=inc) for s in SC], 1); Z = np.vstack([x[None], Q]); V, U = f(Z, False), f(np.diff(Z, axis=1), True); return N.combined(V), N.combined(U), N.combined(np.concatenate([V, U], 1))
def signs():
    rows = []
    for i in (0, 2, 3, 4, 5):
        for r in range(REP): x = record(i, r); g = np.random.default_rng([7300, i, r]); x = x - np.linspace(0, 1, n0) * (x[-1] - x[0]) - x[0]; a, b, c = two_readings(x, sign_surrogates(record(i, r), NS, g), int(g.integers(2 ** 60))); rows.append(dict(model=KEYS[i], realisation=r, p_levelled=a, p_increments=b, p_joint=c))
    d = pd.DataFrame(rows); d.to_csv(OUT / "E71_signs_rows.csv", index=False); o = [dict(model=m, test=c[2:], records=len(z), rejected=(k := int((z[c] <= .05).sum())), rate=k / len(z), lo=wilson(k, len(z))[0], hi=wilson(k, len(z))[1]) for m, z in d.groupby("model") for c in ("p_levelled", "p_increments", "p_joint")]; o = pd.DataFrame(o); o.to_csv(OUT / "E71_signs.csv", index=False); print(o.round(4).to_string())
def table():
    P = OUT / "parts"; o = []
    for nm in [q for q in ("run", "length") if list(P.glob(f"E71_{q}_*.csv"))]:
        d = pd.concat([pd.read_csv(f) for f in sorted(P.glob(f"E71_{nm}_*.csv"))]).sort_values(["model", "n", "realisation", "method"]); d.to_csv(OUT / f"E71_{nm}_rows.csv", index=False, float_format="%.6g")
        for (m, n, t), z in d.groupby(["model", "n", "method"]):
            for c in ("p_s1", "p_comb"): k = int((z[c] <= .05).sum()); lo, hi = wilson(k, len(z)); o.append(dict(model=m, n=n, method=t, test=c[2:], records=len(z), rejected=k, rate=k / len(z), lo=lo, hi=hi, kurtosis=z["kurtosis"].median(), vol_acf1=z.vol_acf1.median()))
    o = pd.DataFrame(o); o.to_csv(OUT / "E71_nongaussian_reversible.csv", index=False); pd.set_option("display.width", 300); print((100 * o[o.test == "comb"].pivot(index=["n", "model"], columns="method", values="rate")).round(1).to_string()); print(o[o.method == "raw"].drop_duplicates(["model", "n"])[["model", "n", "kurtosis", "vol_acf1"]].round(2).to_string())
if __name__ == "__main__": (OUT / "parts").mkdir(parents=True, exist_ok=True); a = sys.argv[1]; dict(run=run, length=length)[a](int(sys.argv[2]), int(sys.argv[3])) if a in ("run", "length") else dict(law=law, signs=signs, table=table)[a]()
