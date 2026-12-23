"""Sensitivity check: noise-free periodic orbits repeat up to their phase, so identical parents exist. The logistic-map identification is repeated without periodic windows."""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import ExtraTreesRegressor
OUT = R / "results"; L = lambda n: np.load(OUT / f"feat_{n}.npy", mmap_mode="r")
H, IN, HT, IT, PE, F, GR, RT, B = [L(n) for n in ("H", "I_node", "H_trans", "I_trans", "persist", "F", "graph", "ret", "base")]
m = pd.read_csv(OUT / "FracMotif15K_metadata.csv"); m = m[m.noise_level == "noise-free"].reset_index(drop=True)
g = m.groupby(["system_id", "value"]).sha256_float32.nunique().reset_index(name="distinct"); g.to_csv(OUT / "E26_distinct_parents.csv", index=False)
reg = m.regime.values.reshape(15, 200)[5]; keep = reg != "periodic"; y = m.value.values.reshape(15, 200)[5]; fold = np.tile(np.arange(20) % 5, 10)
def X(al):
    f = lambda Z: np.asarray(Z).reshape(200, -1); s, k = 5, 0
    return np.hstack([f(np.asarray(F[s, :, :, k])[:, :, al]), f(np.asarray(H[s, :, :, k])[:, :, :, al]), f(np.asarray(HT[s, :, :, k])[:, :, 0][:, :, al]), f(np.asarray(PE[s, :, :, k])[:, :, 0][:, :, al]), f(np.asarray(IT[s, :, :, k])[:, :, 0][:, :, al]), f(np.asarray(IN[s, :, :, k])[:, :, :, al]), f(np.asarray(RT[s, :, :, k])[:, :, al]), np.nan_to_num(f(GR[s, :, :, k]))])
S = {"FracMotif, four orders": X([4, 9, 14, 19]), "FracMotif, uniform order only": X([19]), "all baselines": np.nan_to_num(np.asarray(B[5, :, :, 0]).reshape(200, -1))}; E = {}; rows = []
for n, Z in S.items():
    p = np.full(200, np.nan)
    for q in range(5): a, b = keep & (fold != q), keep & (fold == q); p[b] = ExtraTreesRegressor(200, min_samples_leaf=3, max_features=.4, random_state=0, n_jobs=2).fit(Z[a], y[a]).predict(Z[b])
    e = (p - y)[keep]; E[n] = np.nanmean(np.abs(p - y).reshape(10, 20), 0); rows.append(dict(method=n, n=int(keep.sum()), rmse=np.sqrt((e ** 2).mean()), r2=1 - (e ** 2).sum() / ((y[keep] - y[keep].mean()) ** 2).sum()))
f0 = E["FracMotif, four orders"]
for r in rows: d = E[r["method"]] - f0; r.update(mean_difference=d.mean(), p=stats.wilcoxon(d).pvalue if np.any(d) else np.nan)
pd.DataFrame(rows).to_csv(OUT / "E26_logistic_without_periodic.csv", index=False)
print(g[g.distinct < 20].to_string()); print("distinct parents", m.sha256_float32.nunique()); print(pd.DataFrame(rows).to_string())
