"""Violin plots of the error of each kernel family when the motif law changes; values are read from results/E54_adaptivity_exact.csv."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures.style import *
from figures.fig_violin import violin, frame, V
import numpy as np, pandas as pd, json
KN = [("uniform", "plain\ncount"), ("fractional", "fractional\norder"), ("exponential", "exponential"), ("window", "sliding\nwindow"), ("equal mixture of exponentials", "mixture of\nexponentials")]
def ratios():
    """Risk of the best member of each family divided by the best kernel tested (abrupt changes) or by the best linear kernel (long-memory drift)."""
    d = pd.read_csv(RES / "E54_adaptivity_exact.csv"); d = d[np.isfinite(d.value)]; k = ["change", "snr", "value"]; t = d[~d.kernel.str.startswith("best")]; b = t.groupby(k + ["kernel"]).risk.min().unstack(); lin = d[d.kernel.str.startswith("best")].set_index(k).risk
    A = b.loc[["rate", "scale free"]]; B = b.loc[["long memory"]]; return A.div(A.min(axis=1), axis=0), B.div(lin.reindex(B.index), axis=0)
def main():
    A, B = ratios(); f, ax = plt.subplots(1, 2, figsize=(7.1, 3.2), gridspec_kw=dict(wspace=.28)); N = {}
    for a, D, ti, yl, L in ((ax[0], A, "Abrupt changes", "error / error of the best kernel", "a"), (ax[1], B, "Slow drift with long memory", "error / error of the best linear kernel", "b")):
        for i, ((k, lb), c) in enumerate(zip(KN, V)):
            v = D[k].values
            if v.max() / v.min() < 1.0005: a.plot([i - .3, i + .3], [v.mean()] * 2, color="#333333", lw=2.2, solid_capstyle="butt", zorder=5)
            else: violin(a, i, v, c, .4)
            N[L + "_" + k] = [round(float(q), 3) for q in (v.min(), np.median(v), v.max())]
        a.set_xticks(range(5)); a.set_xticklabels([x[1].replace("\n", " ") for x in KN], fontsize=8.5, rotation=28, ha="right", rotation_mode="anchor"); a.set_ylabel(yl); a.set_xlim(-.6, 4.6); frame(a, f"{ti} (n = {len(D)})"); letter(a, L, -.17, 1.01)
    ax[0].set_ylim(.85, 60); ax[0].set_yticks([1, 2, 5, 10, 20, 50]); ax[0].set_yticklabels([1, 2, 5, 10, 20, 50]); ax[1].set_ylim(.95, 4.4); ax[1].set_yticks([1, 1.5, 2, 3, 4]); ax[1].set_yticklabels(["1", "1.5", "2", "3", "4"]); [x.minorticks_off() for x in ax]
    save(f, "adaptive"); w = B[[k for k, _ in KN]]; z = (w["fractional"] <= w.min(axis=1) + 1e-12).sum(); N["b_fractional_best"] = [int(z), len(B)]; w = A[[k for k, _ in KN]]; N["a_best"] = {k: int((w[k] <= 1 + 1e-9).sum()) for k, _ in KN}; N["a_frac_beats_uniform"] = int((A.fractional < A.uniform).sum()); json.dump(N, open(RES / "E54_summary.json", "w"), indent=1); print(json.dumps(N, indent=0))
if __name__ == "__main__": main()
