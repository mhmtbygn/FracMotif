"""E6-E8, E10, E11, E25: parameter identification, ablation, associations, noise and grid sensitivity."""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd, math, warnings; warnings.filterwarnings("ignore")
from scipy import stats
from sklearn.ensemble import ExtraTreesRegressor
import fracmotif as fm
from fracmotif import theory as T, entropy as en
from baselines.methods import NAMES
from statistics_tools import holm, score
OUT = R / "results"; L = lambda n: np.load(OUT / f"feat_{n}.npy", mmap_mode="r"); AL, TA, SC = fm.ALPHAS, fm.LAGS, fm.SCALES
H, IN, HT, IT, PE, CO, F, GR, RT, B, D4, D5 = [L(n) for n in ("H", "I_node", "H_trans", "I_trans", "persist", "conc", "F", "graph", "ret", "base", "d4", "d5")]
meta = pd.read_csv(OUT / "FracMotif15K_metadata.csv"); m0 = meta[meta.noise_level == "noise-free"].reset_index(drop=True); val = m0.value.values.reshape(15, 10, 20); A3 = [4, 9, 14, 19]  # orders 0.25, 0.50, 0.75, 1.00
def blocks(s, k, al):
    """Fingerprint blocks of system s at noise level k for the orders al; one row per realisation."""
    f = lambda Z: Z.reshape(200, -1); e = np.asarray
    return dict(memory=f(e(F[s, :, :, k])[:, :, al]), entropy=f(e(H[s, :, :, k])[:, :, :, al]), transition=np.hstack([f(e(HT[s, :, :, k])[:, :, 0][:, :, al]), f(e(PE[s, :, :, k])[:, :, 0][:, :, al])]),
                irreversibility=np.hstack([f(e(IT[s, :, :, k])[:, :, 0][:, :, al]), f(e(IN[s, :, :, k])[:, :, :, al])]), returns=f(e(RT[s, :, :, k])[:, :, al]), graph=np.nan_to_num(f(e(GR[s, :, :, k]))))
fold = np.tile(np.arange(20) % 5, 10); cfgi = np.repeat(np.arange(10), 20)
def cv(X, y, groups=fold, seed=0):
    p = np.empty(len(y))
    for g in np.unique(groups):
        q = groups == g; p[q] = ExtraTreesRegressor(200, min_samples_leaf=3, max_features=1.0 if X.shape[1] < 4 else .4, random_state=seed, n_jobs=2).fit(X[~q], y[~q]).predict(X[q])
    return p
TARGET = [(2, "H (fGn)", 0), (3, "H (fBm)", 0), (4, "d (ARFIMA)", 0), (1, "b (power-law noise)", 0), (12, "log10 theta (OU)", 1), (5, "r (logistic)", 0), (11, "q (fractional Lorenz)", 0), (10, "log10 tau_d (Mackey-Glass)", 1), (14, "p (ASEP)", 0)]
GRP = {"permutation entropy family": [3, 4], "sample and multiscale entropy": [5, 6, 7, 8, 9], "fractal dimensions": [10, 11], "scaling exponents (R/S, DFA, MF-DFA)": [12, 13, 14], "recurrence quantification": [15, 16, 17, 18], "visibility graphs": [19, 20, 21, 22, 23], "spectral and long-memory estimators": [24, 25, 26, 27, 28], "classical motif frequency": [0, 1], "motif transition network": [2]}
rows, abl, pred = [], [], {}
for s, nm, lg in TARGET:
    y = val[s].ravel(); y = np.log10(y) if lg else y.copy()
    for k in (0, 2, 4):
        b4, b1 = blocks(s, k, A3), blocks(s, k, [19]); X = {"FracMotif, four orders": np.hstack(list(b4.values())), "FracMotif, uniform order only": np.hstack(list(b1.values()))}; Bk = np.nan_to_num(np.asarray(B[s, :, :, k]).reshape(200, -1))
        X.update({g: Bk[:, i] for g, i in GRP.items()}); X["all baselines"] = Bk; X["FracMotif + all baselines"] = np.hstack([X["FracMotif, four orders"], Bk])
        for n, Z in X.items():
            p = cv(Z, y); rows.append(dict(target=nm, noise=meta.noise_level.unique()[k], method=n, split="held-out realisations", **score(p, y))); pred[nm, k, n] = p
        for n in ("FracMotif, four orders", "all baselines"):
            inn = (cfgi > 0) & (cfgi < 9); p = np.empty(200)
            for c in range(1, 9): q = cfgi == c; p[q] = ExtraTreesRegressor(200, min_samples_leaf=3, max_features=.4, random_state=0, n_jobs=2).fit(X[n][~q], y[~q]).predict(X[n][q])
            e = (p - y)[inn]; rows.append(dict(target=nm, noise=meta.noise_level.unique()[k], method=n, split="held-out interior parameter values", bias=e.mean(), sd=e.std(ddof=1), mae=np.abs(e).mean(), rmse=np.sqrt((e ** 2).mean())))
        if k == 0:
            full = score(pred[nm, 0, "FracMotif, four orders"], y); e0 = np.abs(pred[nm, 0, "FracMotif, four orders"] - y).reshape(10, 20).mean(0)
            var = {f"without {b}": np.hstack([v for u, v in b4.items() if u != b]) for b in b4}; var.update({f"only {b}": v for b, v in b4.items()}); var["uniform order only"] = X["FracMotif, uniform order only"]; var["order 0.25 only"] = np.hstack(list(blocks(s, 0, [4]).values()))
            abl.append(dict(target=nm, variant="full", rmse=full["rmse"], ratio=1., p=np.nan))
            for v, Z in var.items():
                p = cv(Z, y); e = np.abs(p - y).reshape(10, 20).mean(0); w = stats.wilcoxon(e, e0).pvalue if np.any(e != e0) else 1.; abl.append(dict(target=nm, variant=v, rmse=np.sqrt(((p - y) ** 2).mean()), ratio=np.sqrt(((p - y) ** 2).mean()) / full["rmse"], p=w))
    print(nm, flush=True)
d = pd.DataFrame(rows); d.to_csv(OUT / "E07_identification.csv", index=False); a = pd.DataFrame(abl); ok = a.p.notna(); a.loc[ok, "p_holm"] = holm(a.p[ok]); a.to_csv(OUT / "E25_ablation.csv", index=False)
# paired comparison FracMotif against each baseline family, realisation as the unit (mean absolute error over the ten configurations)
rows = []
for s, nm, lg in TARGET:
    y = val[s].ravel(); y = np.log10(y) if lg else y; f = np.abs(pred[nm, 0, "FracMotif, four orders"] - y).reshape(10, 20).mean(0)
    for g in list(GRP) + ["all baselines", "FracMotif, uniform order only"]:
        e = np.abs(pred[nm, 0, g] - y).reshape(10, 20).mean(0); dd = e - f; rows.append(dict(target=nm, comparator=g, mae_fracmotif=f.mean(), mae_comparator=e.mean(), mean_difference=dd.mean(), cohen_dz=dd.mean() / dd.std(ddof=1), p=stats.wilcoxon(e, f).pvalue))
t = pd.DataFrame(rows); t["p_holm"] = holm(t.p); t.to_csv(OUT / "E24_paired_tests.csv", index=False)
# associations (configuration means as units within a system; realisations for significance are reported separately)
rows = []; S3 = {"entropy": H[:, :, :, 0, 0, 19], "transition entropy": HT[:, :, :, 0, 0, 19, 0], "irreversibility": IT[:, :, :, 0, 0, 19, 0], "persistence": PE[:, :, :, 0, 0, 19, 0], "spectral gap": GR[:, :, :, 0, 6 - 1], "permutation entropy d=5": B[..., 0, 3], "sample entropy": B[..., 0, 5]}
gap_i = 5
ids = m0.system_id.unique(); ly = m0.lyapunov.values.reshape(15, 10, 20)
for s in (5, 6, 7, 8, 9, 10):
    for n, Z in S3.items():
        z = np.asarray(Z[s]).mean(1); l = ly[s].mean(1); ok = np.isfinite(z); r = stats.spearmanr(z[ok], l[ok]); rows.append(dict(association="largest Lyapunov exponent", system=ids[s], statistic=n, spearman=r[0], p=r[1], n=int(ok.sum())))
for s, nm in ((2, "H"), (3, "H"), (4, "d"), (11, "q"), (12, "theta"), (13, "T"), (14, "p")):
    for n, Z in S3.items():
        z = np.asarray(Z[s]).mean(1); ok = np.isfinite(z); r = stats.spearmanr(z[ok], val[s, ok, 0]); rows.append(dict(association=nm, system=ids[s], statistic=n, spearman=r[0], p=r[1], n=int(ok.sum())))
hf = np.asarray(B[..., 0, 10])
for n, Z in S3.items():
    z = np.asarray(Z).mean(2).ravel(); w = hf.mean(2).ravel(); ok = np.isfinite(z); r = stats.spearmanr(z[ok], w[ok]); rows.append(dict(association="Higuchi dimension", system="all", statistic=n, spearman=r[0], p=r[1], n=int(ok.sum())))
a = pd.DataFrame(rows); a["p_holm"] = holm(a.p.fillna(1)); a.to_csv(OUT / "E10_associations.csv", index=False)
# noise, grid and alphabet sensitivity: configuration means
rows = []
for s in range(15):
    for k in range(5):
        r = dict(system=ids[s], noise=meta.noise_level.unique()[k])
        for n, Z in dict(entropy=H[s, :, :, k, 0, 19], transition_entropy=HT[s, :, :, k, 0, 19, 0], irreversibility=IT[s, :, :, k, 0, 19, 0], sample_entropy=B[s, :, :, k, 5]).items(): Z = np.asarray(Z); r[n] = Z.mean(); r[n + "_sd"] = Z.std(1, ddof=1).mean()
        rows.append(r)
pd.DataFrame(rows).to_csv(OUT / "E16_noise.csv", index=False); rows = []
for s in range(15):
    for i, a in enumerate(AL): rows.append(dict(system=ids[s], axis="order", level=a, entropy=np.mean(H[s, :, :, 0, 0, i]), entropy_sd=np.std(H[s, :, :, 0, 0, i], axis=1, ddof=1).mean(), irreversibility=np.mean(IT[s, :, :, 0, 0, i, 0]), irreversibility_sd=np.std(IT[s, :, :, 0, 0, i, 0], axis=1, ddof=1).mean()))
    for i, a in enumerate(SC): rows.append(dict(system=ids[s], axis="scale", level=a, entropy=np.mean(H[s, :, :, 0, i, 19]), entropy_sd=np.std(H[s, :, :, 0, i, 19], axis=1, ddof=1).mean(), irreversibility=np.mean(IT[s, :, :, 0, i, 19, 0]), irreversibility_sd=np.std(IT[s, :, :, 0, i, 19, 0], axis=1, ddof=1).mean()))
    for i, a in enumerate(TA): rows.append(dict(system=ids[s], axis="lag", level=a, entropy=np.mean(HT[s, :, :, 0, 0, 19, i]), entropy_sd=np.std(HT[s, :, :, 0, 0, 19, i], axis=1, ddof=1).mean(), irreversibility=np.mean(IT[s, :, :, 0, 0, 19, i]), irreversibility_sd=np.std(IT[s, :, :, 0, 0, 19, i], axis=1, ddof=1).mean()))
    for d, Z in ((3, None), (4, D4), (5, D5)):
        if d == 3: e, i_ = np.asarray(H[s, :, :, 0, 0, 19]) / math.log(6), np.asarray(IN[s, :, :, 0, 0, 19])
        else: e, i_ = np.asarray(Z[s, :, :, 0, 3, 0]), np.asarray(Z[s, :, :, 0, 3, 1])
        rows.append(dict(system=ids[s], axis="alphabet", level=d, entropy=e.mean(), entropy_sd=e.std(1, ddof=1).mean(), irreversibility=i_.mean(), irreversibility_sd=i_.std(1, ddof=1).mean()))
pd.DataFrame(rows).to_csv(OUT / "E18_sensitivity.csv", index=False); print("done")
