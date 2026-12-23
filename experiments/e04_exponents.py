"""Variance exponents of F over FracMotif-15K (noise-free parents) against the theory."""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd, math
import fracmotif as fm
from fracmotif import kernels as K, motifs as mo
OUT = R / "results"; PAR = np.load(OUT / "parents.npy", mmap_mode="r"); meta = pd.read_csv(OUT / "FracMotif15K_metadata.csv"); meta = meta[meta.noise_level == "noise-free"]
cfg = meta.drop_duplicates(["system_id", "config_id"]).set_index(["system_id", "config_id"])
AL = [.1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0]; NS = [31, 61, 127, 251, 509, 1021]; W = {(a, n): (lambda w: w[::-1] / w.sum())(K.fractional(a, n)) for a in AL for n in NS}; rows = []
sys_ids = sorted(meta.system_id.unique())
for s, sid in enumerate(sys_ids):
    for c in range(10):
        m = cfg.loc[(sid, c)]; I = np.stack([np.eye(6)[mo.encode(PAR[s, c, r].astype(float), 3, seed=7 * (s * 1000 + c * 100 + r))] for r in range(20)])
        if sid == "S04":
            q = 2 ** (2 * m.value - 1) - 1; a = .25 + math.asin(q) / (2 * math.pi); b = (.5 - math.asin(q) / math.pi) / 4; p = np.array([a, b, b, b, b, a])
        else: p = I.mean((0, 1))
        Z = I - p; V = np.empty((len(AL), len(NS), 20))
        for j, n in enumerate(NS):
            B = Z[:, :Z.shape[1] // n * n].reshape(20, -1, n, 6)
            for i, a in enumerate(AL): V[i, j] = (np.einsum("k,rbkm->rbm", W[a, n], B, optimize=True) ** 2).sum(2).mean(1)
        x = np.log(NS)
        if m.regime == "periodic" or m.regime == "stable focus": th = 1.0 if sid in ("S06", "S07") else np.nan
        elif m.regime == "edge of chaos": th = np.nan
        else: th = 0.0
        if sid == "S04" and m.value > .5: th = -(1 - (2 - 2 * m.value))
        plateau = {1.0: 2.0, 0.0: 1.0}.get(th, 1 + th if th == th else np.nan)
        kn = "exact" if sid in ("S01", "S02", "S03", "S04", "S05", "S13") or th == 1.0 else "mixing assumed" if plateau == plateau else "none"
        for i, a in enumerate(AL):
            v = np.maximum(V[i].mean(1), 1e-30); sl = -np.polyfit(x[1:], np.log(v[1:]), 1)[0]; jk = [-np.polyfit(x[1:], np.log(np.maximum(np.delete(V[i], g, 1).mean(1), 1e-30)[1:]), 1)[0] for g in range(20)]
            rows.append(dict(system_id=sid, system=m.system, config_id=c, value=m.value, regime=m.regime, alpha=a, exponent=sl, se=math.sqrt(19 / 20 * ((np.array(jk) - np.mean(jk)) ** 2).sum()), plateau=plateau, theory=min(2 * a, plateau) if plateau == plateau else np.nan, status=kn, **{f"V_{n}": v[j] for j, n in enumerate(NS)}))
    print(sid, flush=True)
pd.DataFrame(rows).to_csv(OUT / "E06_benchmark_exponents.csv", index=False)
