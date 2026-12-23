"""E61, E62: one-record procedure for the apparent irreversibility. (1) H is estimated from the turning rate. (2) The 95% quantile of the irreversibility of
fractional Brownian motion with that H and that length is read from a table simulated once. (3) Irreversibility is claimed when the record exceeds it.

table : the quantiles      evaluate : size and power on series that were not used for the table"""
import sys, pathlib, time; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from fracmotif import nulls as N, surrogates as su
from statistics_tools import wilson
OUT = R / "results"; HG = np.r_[.02, np.arange(.05, .951, .05), .98].round(2); NG = (512, 1024, 2048, 4096, 8192)
def lev(X): return X - np.linspace(0, 1, X.shape[1]) * (X[:, -1:] - X[:, :1])
def quantiles(reps=4000):
    rows = []; t0 = time.time()
    for n in NG:
        for H in HG:
            g = np.random.default_rng([6100, n, int(100 * H)]); A, B, C = [], [], []
            for b in range(reps // 200): X = N.fbm(H, n, 200, g); A.append(N.irreversibility(X)); B.append(N.irreversibility(lev(X))); C.append(N.irreversibility(lev(X), scale=16))
            for nm, v in (("raw", A), ("levelled", B), ("levelled, s=16", C)): v = np.concatenate(v); rows.append(dict(n=n, H=H, input=nm, mean=v.mean(), q50=np.quantile(v, .5), q95=np.quantile(v, .95), q99=np.quantile(v, .99), theorem5_upper=np.nan))
        for H in (.5, .7, .9):
            g = np.random.default_rng([6101, n, int(100 * H)]); v = N.irreversibility(N.fgn(H, n, reps, g)); rows.append(dict(n=n, H=H, input="fGn", mean=v.mean(), q50=np.quantile(v, .5), q95=np.quantile(v, .95), q99=np.quantile(v, .99)))
        print(n, round(time.time() - t0), flush=True)
    d = pd.DataFrame(rows).drop(columns="theorem5_upper"); d.to_csv(OUT / "E61_floor_quantiles.csv", index=False); print(d[d.input != "fGn"].pivot(index=["input", "H"], columns="n", values="q95").to_string()); print(d[d.input == "fGn"].pivot(index="H", columns="n", values="q95").to_string())
def critical(H, n, inp, T): q = T[(T.n == n) & (T.input == inp)].sort_values("H"); return np.exp(np.interp(H, q.H, np.log(q.q95)))
def evaluate():
    T = pd.read_csv(OUT / "E61_floor_quantiles.csv"); P = np.load(OUT / "parents.npy", mmap_mode="r"); m = pd.read_csv(OUT / "FracMotif15K_metadata.csv", usecols=["noise_level", "system_id", "system", "value", "config_id", "realization_id", "regime", "reversible"]); m = m[(m.noise_level == "noise-free") & (m.realization_id == 0)]; rows = []
    def add(group, system, value, X):
        nonlocal rows
        for n in (1024, 4096):
            Z = np.ascontiguousarray(X[:, :n]); g = np.random.default_rng(0); H = N.hurst(Z); L = np.stack([su.level(z, g.random(n)) for z in Z])
            for nm, inp, Y, s in (("raw", "raw", Z, 1), ("levelled", "levelled", L, 1), ("levelled, s=16", "levelled, s=16", L, 16)): v = N.irreversibility(Y, scale=s); c = critical(H, n, inp, T); rows += [dict(group=group, system=system, value=value, n=n, input=nm, H_hat=h, I=a, critical=b, reject=a > b) for h, a, b in zip(H, v, c)]
            for hh in ("oracle",):
                if group.startswith("fBm"): v = N.irreversibility(Z); c = critical(value, n, "raw", T); rows.extend(dict(group=group, system=system, value=value, n=n, input="raw, true H", H_hat=value, I=a, critical=c, reject=a > c) for a in v)
    for H in (.6, .65, .7, .75, .8, .85, .9, .95): add("fBm, H > 1/2", "fBm", H, N.fbm(H, 4096, 1000, np.random.default_rng([6200, int(100 * H)])))
    for z in m.itertuples():
        s = int(z.system_id[1:]) - 1; X = P[s, z.config_id].astype(float)
        if z.reversible and not (s == 3 and z.value > .5): add("reversible", z.system, z.value, X)
        elif z.system_id in ("S06", "S07", "S08") and z.regime == "chaotic": add("maps", z.system, z.value, X)
        elif z.system_id in ("S09", "S10", "S11", "S12") and z.regime in ("chaotic", "fractional chaos"): add("flows", z.system, z.value, X)
        elif z.system_id == "S15" and not z.reversible: add("ASEP, driven", z.system, z.value, X)
    d = pd.DataFrame(rows); o = []
    for lv, ks in (("class", ["group"]), ("system", ["group", "system"]), ("configuration", ["group", "system", "value"])):
        for k, z in d.groupby(ks + ["n", "input"]): c = int(z.reject.sum()); lo, hi = wilson(c, len(z)); o.append(dict(level=lv, **dict(zip(ks + ["n", "input"], k)), records=len(z), rate=c / len(z), lo=lo, hi=hi, H_hat=z.H_hat.mean(), H_sd=z.H_hat.std()))
    o = pd.DataFrame(o); o.to_csv(OUT / "E62_floor_size_power.csv", index=False); pd.set_option("display.width", 220); print((100 * o[o.level == "class"].pivot(index="group", columns=["n", "input"], values="rate")).round(1).to_string()); print((100 * o[(o.level == "system") & (o.n == 4096)].pivot(index=["group", "system"], columns="input", values="rate")).round(1).to_string()); print((100 * o[(o.level == "configuration") & (o.group == "fBm, H > 1/2")].pivot(index="value", columns=["n", "input"], values="rate")).round(1).to_string())
if __name__ == "__main__": dict(table=quantiles, evaluate=evaluate)[sys.argv[1]]()
