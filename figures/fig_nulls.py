"""Rejection of reversibility by treatment and system; every value is read from results/."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures.style import *
import numpy as np, pandas as pd
from matplotlib.colors import LinearSegmentedColormap
MS = [("raw", "raw record", C["grey"], "o", "-"), ("end-point matched", "matched ends", C["orange"], "s", "-"), ("linear detrending", "regression line subtracted", C["purple"], "^", "-"), ("levelled", "levelled record", C["red"], "o", "-"), ("increments, summed", "increments, summed", C["teal"], "D", "--"), ("increments", "test on increments", C["green"], "v", "--"), ("fBm parametric", "fBm surrogates", C["blue"], "<", ":"), ("fBm parametric, levelled", "fBm surrogates, levelled", "#4D4D4D", "X", ":"), ("levelled, path and increments", "levelled, path and increments", "#111111", "p", "-")]
SY = [("fBm, H > 1/2", None, "fBm, $H>1/2$"), ("reversible", None, "other reversible"), ("maps", "Logistic map", "logistic"), ("maps", "Henon map", "Hénon"), ("maps", "Tent map", "tent"), ("ASEP, driven", None, "ASEP"), ("flows", "Lorenz system", "Lorenz"), ("flows", "Rossler system", "Rössler"), ("flows", "Mackey-Glass system", "Mackey–Glass"), ("flows", "Fractional Lorenz system", "frac. Lorenz")]
CM = LinearSegmentedColormap.from_list("w", ["#FFFFFF", "#D6E4F1", "#7FA9D1", "#2B5F9E"])
def heat(a, e, test, title, ylab=True):
    Z = np.array([[100 * e[(e.level == ("class" if s is None else "system")) & (e.group == g) & ((e.system == s) if s else True) & (e.method == m[0]) & (e.test == test)].rate.iloc[0] for g, s, _ in SY] for m in MS])
    a.imshow(Z, cmap=CM, vmin=0, vmax=100, aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]): bad = j < 2 and Z[i, j] > 10; a.text(j, i, f"{Z[i, j]:.0f}" if Z[i, j] >= 9.95 or Z[i, j] == 0 else f"{Z[i, j]:.1f}", ha="center", va="center", fontsize=8, color="w" if Z[i, j] > 85 else "#111111", fontweight="bold" if bad else "normal"); bad and a.add_patch(plt.Rectangle((j - .47, i - .46), .94, .92, fill=False, ec=C["red"], lw=1.6, zorder=5))
    a.axvline(1.5, color="k", lw=1.2); a.set_xticks(range(len(SY))); a.set_xticklabels([z[2] for z in SY], rotation=38, ha="right", rotation_mode="anchor"); a.set_yticks(range(len(MS))); a.set_yticklabels([m[1] for m in MS] if ylab else []); a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()]; a.set_title(title, pad=5)
def nulls():
    e = pd.read_csv(RES / "E50_null_families.csv"); f = plt.figure(figsize=(7.1, 7.0)); G = f.add_gridspec(2, 1, height_ratios=[1, 1.12], hspace=.62); t = G[0].subgridspec(1, 2, wspace=.24); q = e[(e.level == "configuration") & (e.group == "fBm, H > 1/2") & (e.test == "s1")]; HI = MS[:3]; LO = MS[3:]
    for k, (S, top, lt) in enumerate(((HI + [MS[3]], 100, "a"), (LO, 14, "b"))):
        a = f.add_subplot(t[k])
        for m, lb, c, mk, ls in S: z = q[q.method == m].sort_values("value"); a.plot(z.value, 100 * z.rate, ls, marker=mk, color=c, ms=4.5, lw=1.3, label=lb); (k == 0) and a.fill_between(z.value, 100 * z.lo, 100 * z.hi, color=c, alpha=.12, lw=0)
        a.axhline(5, color="k", lw=.8, ls=(0, (1, 2))); a.text(.963, 5, "5%", fontsize=8, va="center", ha="left"); a.set_xlabel("Hurst exponent $H$ of a reversible fBm"); a.set_ylabel("reversibility rejected (%)"); a.set_ylim(0, top); a.set_xlim(.59, .96); a.set_title("Usual corrections and levelling" if k == 0 else "Treatments near the nominal level", pad=5); letter(a, lt, -.17, 1.02); a.legend(loc="upper center", bbox_to_anchor=(.45, -.2), ncol=1 if k == 0 else 2, handlelength=2.4, labelspacing=.35, columnspacing=.9, fontsize=8)
    u = G[1].subgridspec(1, 2, wspace=.06); a = f.add_subplot(u[0]); heat(a, e, "s1", "Scale 1: rejected (%)"); letter(a, "c", -.62, 1.02); a = f.add_subplot(u[1]); heat(a, e, "comb", "Scales 1, 4, 16 combined: rejected (%)", False); letter(a, "d", -.05, 1.02); save(f, "null_families")
def power():
    e = pd.read_csv(RES / "E69_power.csv"); e = e[e.test == "comb"]; KO = [("logistic map in the increments", "logistic steps"), ("skewed AR(1) in the increments", "skewed steps"), ("skewed AR(1) in the path", "sudden rises in the path")]; HS = sorted(e.H.unique()); T = [m for m in MS if m[0] in ("raw", "levelled", "increments", "increments, summed", "levelled, path and increments")]
    f, ax = plt.subplots(len(HS), 3, figsize=(7.1, 4.45), sharex=True, sharey=True, gridspec_kw=dict(wspace=.08, hspace=.12)); z0 = e[e.component == "none"]
    for i, H in enumerate(HS):
        for j, (c0, lb0) in enumerate(KO):
            a = ax[i, j]
            for m, lb, c, mk, ls in T: z = pd.concat([z0[(z0.H == H) & (z0.method == m)], e[(e.H == H) & (e.component == c0) & (e.method == m)].sort_values("strength")]); a.plot(range(len(z)), 100 * z.rate, ls if m != "raw" else ":", marker=mk, color=c, ms=4.5, lw=1.3, label=lb)
            a.axhline(5, color="k", lw=.8, ls=(0, (1, 2))); a.set_xticks(range(5)); a.set_xticklabels(["0", "1/4", "1/2", "1", "2"]); a.set_ylim(-2, 104); a.set_xlim(-.25, 4.25)
            if i == 0: a.set_title("(" + "abc"[j] + ") " + lb0[0].upper() + lb0[1:], pad=5)
            if j == 2: a.text(1.03, .5, f"$H$ = {H:g}", transform=a.transAxes, rotation=270, va="center", fontsize=9)
    ax[1, 0].set_ylabel("reversibility rejected (%)"); ax[-1, 1].set_xlabel("strength of the irreversible part, relative to the steps of the noise"); h, l = ax[0, 0].get_legend_handles_labels(); f.legend(h, l, loc="lower center", bbox_to_anchor=(.5, -.075), ncol=3, handlelength=2.4, fontsize=8.5); save(f, "power")
if __name__ == "__main__": [globals()[n]() for n in sys.argv[1:]]
