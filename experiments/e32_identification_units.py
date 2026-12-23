"""E76: parameter identification with the distinct orbit and the parameter value as resampling units, the features of the regressor, and extended-precision records of the fractional Lorenz system.

extended : features of the fractional Lorenz system from the extended-precision trajectories of e31
run T    : predictions of target T (0..8)
table    : errors with orbit-level and parameter-level intervals, the logistic map split into values that occur and do not occur in training, and the feature table"""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from experiments import e03_benchmark as E3, e23_heldout_values as E23
from data_generation import systems as S
OUT = R / "results"; A3 = E23.A3; SETS = ("FracMotif", "Established")
def extended():
    E3.PAR = {(11, c, r): np.load(OUT / "parts" / f"E74_x_c{c}_r{r}.npy").astype(np.float32) for c in range(10) for r in range(20)}; snr = S.SNR; S.SNR = [None]; acc = {}
    for c in range(10):
        for r in range(20):
            for n, v in E3.features((11, c, r))[0].items():
                if n != "tens": acc.setdefault(n, []).append(v)
    S.SNR = snr; np.savez(OUT / "parts" / "E76_extended.npz", X=np.stack([E3.PAR[11, c, r] for c in range(10) for r in range(20)]), **{n: np.stack(v).reshape((10, 20) + v[0].shape) for n, v in acc.items()})
def design(s, ext=False):
    if not ext: return E23.feats(s, 0, A3), np.nan_to_num(np.asarray(E23.L("base")[s, :, :, 0]).reshape(200, -1)), np.load(OUT / "parents.npy", mmap_mode="r")[s]
    z = np.load(OUT / "parts" / "E76_extended.npz"); L0 = E23.L; E23.L = lambda n: {n: z[n][None, :, :, None]}[n]
    try: F = E23.feats(0, 0, A3)
    finally: E23.L = L0
    return F, np.nan_to_num(z["base"].reshape(200, -1)), z["X"].reshape(10, 20, -1)
def run(t):
    s, nm, lg = E23.TARGET[t]; m = pd.read_csv(OUT / "FracMotif15K_metadata.csv", usecols=["noise_level", "value"]); y = m[m.noise_level == "noise-free"].value.values.reshape(15, 200)[s]; y = np.log10(y) if lg else y; cfg = np.repeat(np.arange(10), 20); rows = []
    for ext in ((False, True) if s == 11 else (False,)):
        F, B, P = design(s, ext); grp = np.concatenate([100 * c + E23.orbit_groups(P[c].astype(float)) for c in range(10)]); fold = np.tile(np.arange(20) % 5, 10)
        for g, n in zip(*np.unique(grp, return_counts=True)):
            if n > 1: fold[grp == g] = (g // 100) % 5
        seen = np.array([((cfg == c) & (fold != f)).any() for c, f in zip(cfg, fold)])
        for name, Z in zip(SETS, (F, B)):
            for sp, fo in (("orbit-grouped", fold), ("held-out parameter", cfg)):
                p = E23.cv(Z, y, fo); keep = np.ones(200, bool) if sp == "orbit-grouped" else (cfg > 0) & (cfg < 9)
                for i in np.flatnonzero(keep): rows.append(dict(target=nm, records="extended precision" if ext else "benchmark", method=name, split=sp, config=cfg[i], realisation=i % 20, orbit=grp[i], value=y[i], prediction=p[i], value_in_training=bool(seen[i]) if sp == "orbit-grouped" else False))
    pd.DataFrame(rows).to_csv(OUT / "parts" / f"E76_{t}.csv", index=False); print(nm, flush=True)
def intervals(z, nb=2000):
    """RMSE; interval from distinct orbits resampled within each parameter value; interval from parameter values resampled first and their orbits second."""
    u = z.assign(e2=(z.prediction - z.value) ** 2).groupby(["config", "orbit"]).e2.agg(["sum", "size"]).reset_index(); G = [(a["sum"].values, a["size"].values) for _, a in u.groupby("config")]; g = np.random.default_rng(76); o, p = [], []
    def draw(a): i = g.integers(0, len(a[0]), len(a[0])); return a[0][i].sum() / a[1][i].sum()
    for _ in range(nb): o.append(np.mean([draw(a) for a in G])); p.append(np.mean([draw(G[i]) for i in g.integers(0, len(G), len(G))]))
    q = lambda v: np.sqrt(np.quantile(v, [.025, .975])); return np.sqrt(((z.prediction - z.value) ** 2).mean()), *q(o), *q(p)
def features():
    k = 0; f = lambda n: np.asarray(E23.L(n)[0, 0, 0, k]); import fracmotif as fm; o4 = "0.25, 0.50, 0.75, 1.00"; sc = ", ".join(map(str, fm.SCALES)); lg = ", ".join(map(str, fm.LAGS)); T = []
    for n, nm, sl, od, l_, s_ in (("F", "motif probabilities", np.s_[A3], o4, "none", "1"), ("H", "motif entropy", np.s_[:, A3], o4, "none", sc), ("H_trans", "transition entropy", np.s_[0, A3], o4, lg, "1"), ("persist", "trace of the transition matrix", np.s_[0, A3], o4, lg, "1"), ("I_trans", "irreversibility of motif pairs", np.s_[0, A3], o4, lg, "1"), ("I_node", "irreversibility of single motifs", np.s_[:, A3], o4, "none", sc), ("ret", "mean kernel weight of return times", np.s_[A3], o4, "none", "1"), ("graph", "graph statistics", np.s_[:], "1", "1", "1")): T.append(dict(feature=nm, orders=od, lags=l_, scales=s_, dimension=int(f(n)[sl].size)))
    T.append(dict(feature="total", orders="", lags="", scales="", dimension=sum(t["dimension"] for t in T))); assert T[-1]["dimension"] == E23.feats(0, 0, A3).shape[1]; d = pd.DataFrame(T); d.to_csv(OUT / "E76_feature_table.csv", index=False); print(d.to_string())
def table():
    d = pd.concat([pd.read_csv(OUT / "parts" / f"E76_{t}.csv") for t in range(9)]); d.to_csv(OUT / "E76_predictions.csv", index=False); o = []
    def add(z, **k): v = intervals(z); o.append(dict(**k, records_n=len(z), values=z.config.nunique(), orbits=z.orbit.nunique(), rmse=v[0], orbit_lo=v[1], orbit_hi=v[2], value_lo=v[3], value_hi=v[4]))
    for (t, r, m, s), z in d.groupby(["target", "records", "method", "split"], sort=False):
        add(z, target=t, records=r, method=m, split=s, subset="all")
        if s == "orbit-grouped" and not z.value_in_training.all():
            for b in (True, False): add(z[z.value_in_training == b], target=t, records=r, method=m, split=s, subset="value in training" if b else "value not in training")
    o = pd.DataFrame(o); o.to_csv(OUT / "E76_identification_units.csv", index=False); pd.set_option("display.width", 300); print(o.round(4).to_string()); features()
if __name__ == "__main__": (OUT / "parts").mkdir(parents=True, exist_ok=True); a = sys.argv[1]; run(int(sys.argv[2])) if a == "run" else dict(extended=extended, table=table, features=features)[a]()
