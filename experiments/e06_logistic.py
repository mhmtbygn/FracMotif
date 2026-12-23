"""E9, E10: logistic-map sweep, r in [3.4, 4.0]."""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from data_generation import systems as S
from fracmotif import kernels as K, motifs as mo, memory as me, transitions as tr, entropy as en, irreversibility as ir, graphs as gr
OUT = R / "results"; rs = np.linspace(3.4, 4.0, 3001); AL = [.25, .5, .75, 1.0]; W = K.bank(AL, 4096); g = np.random.default_rng(6); rows, bif = [], []
for i, r in enumerate(rs):
    o = np.empty(20000); ly = S.L.sim_logistic(r, .05 + .9 * g.random(), 100000, 20000, o); x = o[:4096]; u = g.random(4096); s = mo.encode(x, 3, u=u); F = me.endpoint(s, 6, AL, W[:, :4094].copy()); A = tr.joint(s, 6, AL, [1, 4], W[:, :4094].copy())
    s5 = mo.encode(x, 5, u=u); q = np.bincount(s5, minlength=120) / len(s5)
    try: gap = gr.summary(A[-1, 0])["spectral_gap"]
    except Exception: gap = np.nan
    # block exponent at alpha = 1: total motif variance at n = 31 and n = 509 over 20,000 samples
    z = np.eye(6)[mo.encode(o, 3, u=g.random(20000))]; z = z - z.mean(0); V = [np.mean((z[:len(z) // n * n].reshape(-1, n, 6).mean(1) ** 2).sum(1)) for n in (31, 509)]
    ex = np.log(max(V[0], 1e-30) / max(V[1], 1e-30)) / np.log(509 / 31)
    d = dict(r=r, lyapunov=ly, PE5=en.normalized(q), exponent=ex, gap=gap, distinct=len(np.unique(np.round(x[-1024:], 6))))
    for a, f, B in zip(AL, F, A): d.update({f"H_a{a}": en.shannon(f), f"Hc_a{a}": en.transition_entropy(B[0]), f"I1_a{a}": ir.transition(B[0], 3), f"I4_a{a}": ir.transition(B[1], 3), f"Inode_a{a}": ir.node(f, 3)})
    rows.append(d); bif.append(x[-200:].astype(np.float32))
pd.DataFrame(rows).to_csv(OUT / "E09_logistic.csv", index=False); np.save(OUT / "E09_bifurcation.npy", np.array(bif)); print("done")
