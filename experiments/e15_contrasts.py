"""E29: variance of the contrast F_m - F_R(m) before and after levelling for every pair of motifs of length three and four, by simulation."""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from multiprocessing import Pool
from fracmotif import motifs as mo, theory as T
from data_generation import gaussian as G
NS, P = [2 ** k for k in range(10, 17)], 1200
def job(a):
    H, part = a; g = np.random.default_rng([29, int(100 * H), part]); e = G.embed(T.fgn_cov(H, NS[-1] + 1)); pr = {d: [(m, int(mo.reversal(d)[m])) for m in range(len(mo.reversal(d))) if m < mo.reversal(d)[m]] for d in (3, 4)}; S = {}
    for _ in range(P // 2 // 20):
        for y in G.sample(e, NS[-1], 20, g):
            for n in NS:
                z = y[:n]
                for nm, v in (("raw", z), ("levelled", z - z.mean())):
                    x = np.concatenate([[0.], np.cumsum(v)])
                    for d in (3, 4):
                        s = mo.encode(x, d, u=np.zeros(len(x))); f = np.bincount(s, minlength=len(mo.reversal(d))) / len(s)
                        for m, q in pr[d]: S.setdefault((H, n, nm, d, m), []).append(f[m] - f[q])
    return S
if __name__ == "__main__":
    with Pool(2) as pool: out = pool.map(job, [(H, i) for H in (.7, .9, .95) for i in (0, 1)], chunksize=1)
    A = {}
    for S in out:
        for k, v in S.items(): A.setdefault(k, []).extend(v)
    d = pd.DataFrame([dict(H=k[0], n=k[1], input=k[2], d=k[3], motif="".join(map(str, mo.patterns(k[3])[k[4]])), variance=np.mean(np.square(v)), paths=len(v)) for k, v in A.items()]); d.to_csv(R / "results/E29_contrasts.csv", index=False)
    w = d.pivot_table(index=["H", "d", "motif"], columns=["input", "n"], values="variance"); s = {i: np.polyfit(np.log(NS[-4:]), np.log(w[i][NS[-4:]].values.T), 1)[0] * -1 for i in ("raw", "levelled")}; o = pd.DataFrame(dict(raw=s["raw"], levelled=s["levelled"], gain=(w["raw"][NS[-1]] / w["levelled"][NS[-1]]).values), index=w.index); print(o.round(2).to_string())
