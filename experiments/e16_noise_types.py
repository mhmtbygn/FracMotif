"""E30: motif changes and irreversibility of the 3,000 noise-free parents under white, pink, red and impulsive noise, and exact invariance checks."""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from multiprocessing import Pool
from fracmotif import motifs as mo, transitions as tr, irreversibility as ir
OUT = R / "results"; PAR = np.load(OUT / "parents.npy", mmap_mode="r"); N = 4096; KINDS = ("white", "pink", "red", "impulsive")
def noise(kind, g):
    if kind == "white": e = g.standard_normal(N)
    elif kind == "impulsive": e = np.where(g.random(N) < .01, g.standard_normal(N), 0.); e[g.integers(N)] += 1e-3     # one sample in a hundred is hit
    else: f = np.arange(N // 2 + 1); a = np.zeros(len(f)); a[1:] = f[1:] ** (-.5 if kind == "pink" else -1.); e = np.fft.irfft(a * (g.standard_normal(len(f)) + 1j * g.standard_normal(len(f))), N)
    return e / e.std()
I = lambda s: ir.transition(tr.joint(s, 6, [1.0], [1])[0, 0], 3)
def run(a):
    s, c, r = a; g = np.random.default_rng([30, s, c, r]); x = np.asarray(PAR[s, c, r], float); u = g.random(N); m = mo.encode(x, 3, u=u); o = []; z = (x - x.mean()) / x.std()
    for nm, y in (("affine", 3.7 * x - 11.), ("cubic", z ** 3 + z), ("exponential", np.exp(z / 4))): o.append(dict(system=s, config=c, realization=r, kind=nm, snr=np.inf, changed=(mo.encode(y, 3, u=u) != m).mean(), irreversibility=I(mo.encode(y, 3, u=u))))
    o.append(dict(system=s, config=c, realization=r, kind="none", snr=np.inf, changed=0., irreversibility=I(m)))
    for k in KINDS:
        e = noise(k, g) * x.std()
        for q in (20, 10, 0): y = mo.encode(x + e * 10 ** (-q / 20), 3, u=u); o.append(dict(system=s, config=c, realization=r, kind=k, snr=q, changed=(y != m).mean(), irreversibility=I(y)))
    return o
if __name__ == "__main__":
    with Pool(2) as P: d = pd.DataFrame([q for o in P.imap(run, [(s, c, r) for s in range(15) for c in range(10) for r in range(20)], chunksize=50) for q in o])
    fam = {**{i: "stochastic" for i in (0, 1, 2, 3, 4, 12)}, **{i: "maps" for i in (5, 6, 7)}, **{i: "flows" for i in (8, 9, 10, 11)}, **{i: "lattice" for i in (13, 14)}}; d["family"] = d.system.map(fam)
    t = d.groupby(["kind", "snr", "family"])[["changed", "irreversibility"]].agg(["mean", "std"]); t.columns = ["_".join(c) for c in t.columns]; t = t.reset_index(); t.to_csv(OUT / "E30_noise_types.csv", index=False); print(t.pivot(index=["kind", "snr"], columns="family", values=["changed_mean", "irreversibility_mean"]).round(4).to_string())
    print("largest change under increasing maps:", d[d.kind.isin(["affine", "cubic", "exponential"])].changed.max(), (d[d.kind.isin(["affine", "cubic", "exponential"])].changed > 0).sum())
