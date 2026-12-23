"""E66, E67: a worked example with eight samples and one path of fractional Brownian motion before and after levelling."""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from fracmotif import motifs as mo, kernels as K, memory as me, nulls as N, surrogates as su, irreversibility as ir
OUT = R / "results"; NAMES = ["012", "021", "102", "120", "201", "210"]
if __name__ == "__main__":
    x = np.array([3, 5, 4, 7, 8, 9, 6, 2.]); s = mo.encode(x, 3); w = K.fractional(.5, len(s)); rows = []
    for t in range(len(s)): rows.append(dict(t=t + 1, window=" ".join(f"{v:g}" for v in x[t:t + 3]), motif=NAMES[s[t]], lag_into_past=len(s) - 1 - t, weight_half=w[len(s) - 1 - t], weight_one=1.0))
    a = pd.DataFrame(rows); a["share_half"] = a.weight_half / a.weight_half.sum(); a["share_one"] = 1 / len(s); a.to_csv(OUT / "E66_worked_motifs.csv", index=False); F = me.endpoint(s, 6, [.5, 1.]); b = pd.DataFrame(dict(motif=NAMES, F_half=F[0], F_one=F[1], count=np.bincount(s, minlength=6))); b.to_csv(OUT / "E66_worked_memory.csv", index=False); print(a.round(4).to_string()); print(b.round(4).to_string(), w.sum())
    n = 4096; X = N.fbm(.9, n, 1000, np.random.default_rng(6700)); L = X - np.linspace(0, 1, n) * (X[:, -1:] - X[:, :1]); rows = []
    for nm, Z in (("raw", X), ("levelled", L)):
        I, G = N.irreversibility(Z, freq=True); C = np.rint(G * (n - 2)).astype(int); rows.append(pd.DataFrame(dict(path=np.arange(1000), record=nm, count_012=C[:, 0], count_210=C[:, 5], peaks=C[:, 1] + C[:, 3], valleys=C[:, 2] + C[:, 4], irreversibility=I)))
    d = pd.concat(rows); d.to_csv(OUT / "E67_fbm_paths.csv", index=False); d["gap"] = (d.count_012 - d.count_210).abs(); print(d.groupby("record")[["gap", "irreversibility"]].median())
    g = d[d.record == "raw"].reset_index(drop=True).gap; k = int((g - g.quantile(.5)).abs().idxmin()); q = d[d.path == k]; print("typical path (median gap)", k); print(q.to_string()); np.save(OUT / "E67_example_path.npy", np.stack([X[k], L[k]]))
