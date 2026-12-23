"""E63: identification with whole parameter values held out, and with phase-shifted copies of one orbit kept in one fold.

python experiments/e23_heldout_values.py 0|2 (noise level index)   then   table"""
import sys, pathlib, time; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from scipy import stats
from sklearn.ensemble import ExtraTreesRegressor
OUT = R / "results"; L = lambda n: np.load(OUT / f"feat_{n}.npy", mmap_mode="r"); A3 = [4, 9, 14, 19]
TARGET = [(2, "H (fGn)", 0), (3, "H (fBm)", 0), (4, "d (ARFIMA)", 0), (1, "b (power-law noise)", 0), (12, "log10 theta (OU)", 1), (5, "r (logistic)", 0), (11, "q (fractional Lorenz)", 0), (10, "log10 tau_d (Mackey-Glass)", 1), (14, "p (ASEP)", 0)]
def feats(s, k, al):
    f = lambda Z: Z.reshape(200, -1); e = lambda n: np.asarray(L(n)[s, :, :, k])
    return np.hstack([f(e("F")[:, :, al]), f(e("H")[:, :, :, al]), f(e("H_trans")[:, :, 0][:, :, al]), f(e("persist")[:, :, 0][:, :, al]), f(e("I_trans")[:, :, 0][:, :, al]), f(e("I_node")[:, :, :, al]), f(e("ret")[:, :, al]), np.nan_to_num(f(e("graph")))])
def orbit_groups(X, tol=1e-4):
    """Realisations of one configuration that are the same orbit up to a shift: the largest circular correlation of two records of a periodic orbit reaches one. Records are cut to a common tail to allow any shift."""
    n = X.shape[1]; g = np.arange(len(X)); Z = X - X.mean(1, keepdims=True)
    if (Z.std(1) == 0).any(): return np.zeros(len(X), int)
    m = n // 2; f = np.fft.rfft(Z, 2 * n, axis=1)
    for i in range(len(X)):
        a = Z[i, :m]; fa = np.fft.rfft(a, 2 * n)
        for j in range(i + 1, len(X)):
            if g[j] != j: continue
            c = np.fft.irfft(f[j] * np.conj(fa), 2 * n)[:n - m]; k = int(np.argmax(c)); b = X[j, k:k + m]; a0 = X[i, :m]
            if np.abs(a0 - b).max() <= tol * np.ptp(X[i]): g[j] = g[i]
    return g
def cv(X, y, fold):
    p = np.full(len(y), np.nan)
    for q in np.unique(fold): t = fold == q; p[t] = ExtraTreesRegressor(200, min_samples_leaf=3, max_features=.4, random_state=0, n_jobs=1).fit(X[~t], y[~t]).predict(X[t])
    return p
def main(k):
    m = pd.read_csv(OUT / "FracMotif15K_metadata.csv", usecols=["noise_level", "system_id", "value"]); lev = m.noise_level.unique()[k]; val = m[m.noise_level == "noise-free"].value.values.reshape(15, 10, 20); P = np.load(OUT / "parents.npy", mmap_mode="r"); rows = []; GR = []; B = L("base"); t0 = time.time()
    for s, nm, lg in TARGET:
        y = val[s].ravel(); y = np.log10(y) if lg else y.copy(); grid = np.unique(y); cfg = np.repeat(np.arange(10), 20); plain = np.tile(np.arange(20) % 5, 10); grp = np.empty(200, int)
        for c in range(10): grp[c * 20:(c + 1) * 20] = 100 * c + orbit_groups(P[s, c].astype(float))
        fold = plain.copy(); ng = []
        for c in range(10):
            u, cnt = np.unique(grp[cfg == c], return_counts=True); ng.append(len(u)); GR.append(dict(target=nm, value=val[s, c, 0], distinct_orbits=len(u)))
            for a, b in zip(u, cnt):
                if b > 1: fold[grp == a] = c % 5                                  # every copy of an orbit in one fold
        Bk = np.nan_to_num(np.asarray(B[s, :, :, k]).reshape(200, -1)); F4, F1 = feats(s, k, A3), feats(s, k, [19]); step = np.array([np.abs(np.delete(grid, i) - v).min() for i, v in enumerate(grid)])
        for n, Z in {"FracMotif, four orders": F4, "FracMotif, uniform order only": F1, "all baselines": Bk, "FracMotif + all baselines": np.hstack([F4, Bk])}.items():
            for sp, fo, keep in (("held-out realisations", plain, np.ones(200, bool)), ("held-out realisations, orbits grouped", fold, np.ones(200, bool)), ("held-out parameter values", cfg, (cfg > 0) & (cfg < 9))):
                if sp.endswith("grouped") and (fold == plain).all(): p = pl
                else: p = cv(Z, y, fo)
                if sp == "held-out realisations": pl = p
                e = (p - y)[keep]; per = np.array([(e.reshape(-1, 20)[:, j] ** 2).mean() for j in range(20)]); bt = np.sqrt(per[np.random.default_rng(0).integers(0, 20, (2000, 20))].mean(1)); r = np.repeat(step, 20)[keep] if sp == "held-out parameter values" else 1.
                rows.append(dict(target=nm, noise=lev, method=n, split=sp, rmse=np.sqrt((e ** 2).mean()), rmse_lo=np.quantile(bt, .025), rmse_hi=np.quantile(bt, .975), r2=1 - (e ** 2).sum() / ((y[keep] - y[keep].mean()) ** 2).sum(), spearman=stats.spearmanr(p[keep], y[keep])[0], rmse_in_grid_steps=np.sqrt(np.mean((e / r) ** 2)) if sp == "held-out parameter values" else np.nan, grid_step=np.median(step), repeated_configurations=sum(z < 20 for z in ng)))
        print(nm, round(time.time() - t0), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "parts" / f"E63_noise{k}.csv", index=False); pd.DataFrame(GR).to_csv(OUT / "E63_orbit_groups.csv", index=False)
def table():
    d = pd.concat([pd.read_csv(OUT / "parts" / f"E63_noise{k}.csv") for k in (0, 2)]); d.to_csv(OUT / "E63_heldout_values.csv", index=False); pd.set_option("display.width", 250)
    for c in ("rmse", "r2"): print(c); print(d.pivot_table(index=["noise", "target"], columns=["split", "method"], values=c, sort=False).round(3).to_string())
if __name__ == "__main__": table() if sys.argv[1] == "table" else main(int(sys.argv[1]))
