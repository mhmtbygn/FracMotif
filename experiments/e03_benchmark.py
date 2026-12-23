"""Generate FracMotif-15K, its metadata and all FracMotif statistics; baselines on every series."""
import os, sys, pathlib, time, hashlib, json, math; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from multiprocessing import Pool
import fracmotif as fm
from fracmotif import tensor, kernels as K, motifs as mo, memory as me, transitions as tr, entropy as en, irreversibility as ir, graphs as gr, returns as rt
from data_generation import systems as S
from baselines import methods as B
OUT = R / "results"; AL, TA, SC = fm.ALPHAS, fm.LAGS, fm.SCALES; N = S.N0; W = K.bank(AL, N); A4 = [.25, .5, .75, 1.0]; W4 = K.bank(A4, N); T4 = [1, 8, 64]

def parent(a):
    s, c, r = a; x, m = S.generate(s, c, r); return x.astype(np.float32), m

def features(a):
    s, c, r = a; x0 = PAR[s, c, r].astype(float); out = []
    for k, snr in enumerate(S.SNR):
        x = S.add_noise(x0, snr, s, c, r, k).astype(np.float32).astype(float); sd = 7 * (s * 1000 + c * 100 + r) + k
        q = tensor.summaries(x, 3, AL, TA, SC, seed=sd, W=W); Aa = q["A"]; f = {n: q[n].astype(np.float32) for n in ("H", "I_node", "H_trans", "I_trans", "persist", "conc", "F")}
        f["graph"] = np.array(list(gr.summary(Aa[-1, 0]).values()), np.float32)
        P = tr.conditional(Aa); f["gap"] = gr.spectral_gap(P).astype(np.float32); y = mo.encode(x, 3, seed=sd); z = rt.statistics(y, 6, AL, W=W[:, :len(y)].copy()); f["ret"] = z["frac"].astype(np.float32); f["ret_mean"] = z["mean"].astype(np.float32); f["ret_cv"] = z["cv"].astype(np.float32)
        for d in (4, 5):
            M = math.factorial(d); y = mo.encode(x, d, seed=sd); w = W4[:, :len(y)].copy(); F = me.endpoint(y, M, A4, w); A = tr.joint(y, M, A4, T4, w)
            f[f"d{d}"] = np.concatenate([en.normalized(F)[:, None], ir.node(F, d)[:, None], en.transition_entropy(A), ir.transition(A, d)], 1).astype(np.float32)
        f["base"] = B.all_baselines(x).astype(np.float32); f["ties"] = np.float32(np.mean(np.diff(x) == 0))
        if k == 0: f["tens"] = tr.conditional(tensor.tensor(x, 3, AL, TA, SC, seed=sd, W=W)).astype(np.float32)
        out.append(f)
    return out
if __name__ == "__main__":
    t0 = time.time(); keys = [(s, c, r) for s in range(15) for c in range(10) for r in range(20)]
    PAR = np.empty((15, 10, 20, N), np.float32); meta = []
    with Pool(int(os.environ.get("FM_PROCS", 2))) as p:
        for a, (x, m) in zip(keys, p.imap(parent, keys, chunksize=5)): PAR[a] = x; meta.append(m)
    np.save(OUT / "parents.npy", PAR); pm = pd.DataFrame(meta); pm["sha256_float32"] = [hashlib.sha256(PAR[a].tobytes()).hexdigest() for a in keys]
    # regimes follow the governing equations: sign of the exponent averaged over realisations
    g = pm.groupby(["system_id", "config_id"]).lyapunov.mean(); reg = []
    for i, m in pm.iterrows():
        s, l = m.system_id, g[m.system_id, m.config_id]
        if s in ("S06", "S07", "S08"): z = "edge of chaos" if s == "S06" and m.config_id == 2 else "chaotic" if l > 1e-3 else "periodic"
        elif s in ("S09", "S10"): z = "chaotic" if l > 1e-2 else "periodic"
        elif s == "S11": z = "chaotic" if m.value >= 17 else "periodic"
        elif s == "S12": z = "stable focus" if m.value < .9683218 else "fractional chaos" if m.value < 1 else "chaotic"
        elif s == "S14": z = "ordered" if m.value < 2.26 else "critical" if m.value < 2.3 else "disordered"
        elif s == "S15": z = "equilibrium" if m.value == .5 else "driven"
        elif s in ("S03", "S05"): v = m.value - (.5 if s == "S03" else 0); z = "long memory" if v > 0 else "antipersistent"
        elif s == "S04": z = "persistent increments" if m.value > .5 else "antipersistent increments"
        else: z = {"S01": "independent", "S02": "power-law spectrum", "S13": "exponential memory"}[s]
        reg.append(z)
    pm["regime"] = reg; pm["mean_lyapunov"] = [g[a, b] for a, b in zip(pm.system_id, pm.config_id)]
    pm["reversible"] = pm.system_id.isin(["S01", "S02", "S03", "S04", "S05", "S13", "S14"]) | ((pm.system_id == "S15") & (pm.value == .5))
    full = pd.concat([pm.assign(noise_level=n, snr_db=(np.inf if q is None else q), noise_type="none" if q is None else "additive white Gaussian", series_id=pm.parent_realization_id + f"-N{k}") for k, (n, q) in enumerate(zip(S.NOISE, S.SNR))])
    full.to_csv(OUT / "FracMotif15K_metadata.csv", index=False); print("parents", time.time() - t0, len(full), flush=True)
    acc = {}
    with Pool(int(os.environ.get("FM_PROCS", 2))) as p:
        for i, o in enumerate(p.imap(features, keys, chunksize=5)):
            for k, f in enumerate(o):
                for n, v in f.items(): acc.setdefault(n, []).append(v)
            if i % 300 == 0: print(i, round(time.time() - t0), flush=True)
    sh = (15, 10, 20)
    for n, v in acc.items():
        v = np.stack(v); np.save(OUT / f"feat_{n}.npy", v.reshape(sh + (v.shape[1:] if n == "tens" else (5,) + v.shape[1:])))
    print("done", time.time() - t0)
