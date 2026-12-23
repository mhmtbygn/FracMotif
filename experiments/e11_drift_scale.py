"""E13, E15, E19: surrogate test after end-point drift removal, and across scales; decay of the floor with and without drift."""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from multiprocessing import Pool
from fracmotif import motifs as mo, transitions as tr, irreversibility as ir, surrogates as su, theory as T
from data_generation import gaussian as G
OUT = R / "results"; PAR = np.load(OUT / "parents.npy", mmap_mode="r"); NS, SC = 39, (1, 4, 16)
def I(x, u):
    o = []
    for s in SC: y = mo.encode(mo.coarse_grain(x, s), 3, u=u[:len(x) // s]); o.append(ir.transition(tr.joint(y, 6, [1.0], [1])[0, 0], 3))
    return np.array(o)
def run(a):
    s, c, r = a; g = np.random.default_rng([78, s, c, r]); x = PAR[s, c, r].astype(float); d = dict(system=s, config_id=c, realization_id=r)
    for nm, z in (("raw", x), ("levelled", su.level(x, g.random(4096)))):
        v = I(z, g.random(4096)); Q = np.array([I(q, g.random(4096)) for q in su.iaaft(np.repeat(z[None], NS, 0), g)]); p = (1 + (Q >= v).sum(0)) / (NS + 1)
        for i, k in enumerate(SC): d.update({f"I_{nm}_s{k}": v[i], f"p_{nm}_s{k}": p[i], f"iaaft_{nm}_s{k}": Q[:, i].mean()})
    return d
def node(x):
    s = mo.encode(x, 3, u=np.zeros(len(x))); return ir.node(np.bincount(s, minlength=6) / len(s), 3)
if __name__ == "__main__":
    g = np.random.default_rng(11); rows = []; ns = [2 ** k for k in range(8, 16)]
    for H in (.6, .7, .8, .9):
        e = G.embed(T.fgn_cov(H, ns[-1] + 1)); acc = {(n, m): [] for n in ns for m in ("raw", "levelled")}
        for b in range(40):
            X = np.cumsum(G.sample(e, ns[-1], 50, g), 1)
            for x in X:
                for n in ns: acc[n, "raw"].append(node(x[:n])); acc[n, "levelled"].append(node(su.level(x[:n], np.zeros(n))))
        for (n, m), v in acc.items(): v = np.array(v); rows.append(dict(H=H, n=n, input=m, floor=v.mean(), se=v.std(ddof=1) / len(v) ** .5))
    pd.DataFrame(rows).to_csv(OUT / "E13_drift_floor.csv", index=False)
    with Pool(2) as P: rows = list(P.imap(run, [(s, c, r) for s in range(15) for c in range(10) for r in range(20)], chunksize=10))
    pd.DataFrame(rows).to_csv(OUT / "E13_surrogates_scale.csv", index=False); print("done")
