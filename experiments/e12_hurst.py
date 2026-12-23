"""E6: training-free estimation of H from the fractional Brownian motion parents."""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from fracmotif import motifs as mo, theory as T
from baselines import methods as B
from data_generation import systems as S
OUT = R / "results"; P = np.load(OUT / "parents.npy", mmap_mode="r"); H = np.array(S.SYSTEMS[3][3]); est = {}
for c in range(10):
    for r in range(20):
        x = P[3, c, r].astype(float); z = np.diff(x); q = B.spectrum(z); s = mo.encode(x, 3, seed=c * 100 + r)
        for n, v in (("Turning motifs, closed form", T.hurst_from_turning(np.isin(s, (1, 2, 3, 4)).mean())), ("Higuchi dimension", 2 - B.higuchi(x)), ("DFA of the increments", B.dfa(z)), ("Local Whittle of the increments", q[3] + .5), ("Spectral slope of the increments", (q[1] + 1) / 2)): est.setdefault(n, np.empty((10, 20)))[c, r] = v
rows = []
for n, e in est.items():
    q = e - H[:, None]; rows.append(dict(method=n, bias=q.mean(), sd=q.std(1, ddof=1).mean(), mae=np.abs(q).mean(), rmse=np.sqrt((q ** 2).mean())))
    for c in range(10): rows.append(dict(method=n, H=H[c], bias=q[c].mean(), sd=q[c].std(ddof=1), mae=np.abs(q[c]).mean(), rmse=np.sqrt((q[c] ** 2).mean())))
pd.DataFrame(rows).to_csv(OUT / "E06_hurst_plugin.csv", index=False); print(pd.DataFrame(rows)[lambda d: d.H.isna()].round(4))
