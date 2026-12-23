"""E12-E15: irreversibility with reversal, shuffling, phase-randomised and IAAFT controls."""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from multiprocessing import Pool
from fracmotif import kernels as K, motifs as mo, transitions as tr, irreversibility as ir, entropy as en, surrogates as su
OUT = R / "results"; PAR = np.load(OUT / "parents.npy", mmap_mode="r"); AL = [.25, .5, .75, 1.0]; LA = [1, 2, 4, 8]; W = K.bank(AL, 4096); NS = 39
def stat(x, u):
    s = mo.encode(x, 3, u=u); A = tr.joint(s, 6, AL, LA, W[:, :len(s)].copy()); F = np.bincount(s, minlength=6) / len(s); return ir.transition(A, 3), en.shannon(F)
def run(a):
    s, c, r = a; x = PAR[s, c, r].astype(float); g = np.random.default_rng([77, s, c, r]); u = g.random(4096); I, H = stat(x, u); Ir, Hr = stat(x[::-1].copy(), u[::-1].copy()); 
    Sx = su.iaaft(x, g) if False else su.iaaft(np.repeat(x[None], NS, 0), g); Q = np.array([stat(y, g.random(4096))[0] for y in Sx])
    sh = np.array([stat(su.shuffle(x, g), g.random(4096))[0] for _ in range(5)]).mean(0); ph = np.array([stat(su.phase_randomized(x, g), g.random(4096))[0] for _ in range(5)]).mean(0)
    p = (1 + (Q >= I).sum(0)) / (NS + 1); d = dict(system=s, config_id=c, realization_id=r, entropy=H, reversal_gap=abs(I[-1] - Ir[-1]).max(), entropy_reversal_gap=abs(H - Hr))
    for i, al in enumerate(AL):
        for j, t in enumerate(LA): d.update({f"I_a{al}_t{t}": I[i, j], f"p_a{al}_t{t}": p[i, j], f"iaaft_a{al}_t{t}": Q[:, i, j].mean(), f"shuffle_a{al}_t{t}": sh[i, j], f"phase_a{al}_t{t}": ph[i, j]})
    return d
if __name__ == "__main__":
    with Pool(2) as P: rows = list(P.imap(run, [(s, c, r) for s in range(15) for c in range(10) for r in range(20)], chunksize=10))
    pd.DataFrame(rows).to_csv(OUT / "E12_irreversibility.csv", index=False); print("done")
