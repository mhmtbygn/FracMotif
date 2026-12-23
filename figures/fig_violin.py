"""Violin plots of the lag-one irreversibility, one value per record; every value is read from results/E50_null_families_rows.csv."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures.style import *
import numpy as np, pandas as pd
from scipy.stats import gaussian_kde
V = ["#4D4D54", "#8B5A9B", "#E58E8C", "#FBFACB", "#7CC0BA", "#A9C4E0"]
def violin(a, x, v, color, w=.38):
    """Violin of log10 values, cut at the data range, with quartile box and median."""
    y = np.log10(v); t = np.linspace(y.min(), y.max(), 300); k = gaussian_kde(y)(t); k = w * k / k.max()
    a.fill_betweenx(10 ** t, x - k, x + k, facecolor=color, alpha=.85, edgecolor="#333333", lw=1, zorder=3); q = np.percentile(v, [25, 50, 75])
    a.fill_between([x - .055, x + .055], q[0], q[2], facecolor="w", edgecolor="#333333", lw=.9, zorder=4); a.plot([x - .055, x + .055], [q[1]] * 2, color="k", lw=1.4, zorder=5, solid_capstyle="butt")
def frame(a, title):
    a.set_yscale("log"); a.grid(True, which="major", color="#DDDDDD", lw=.8, zorder=0); a.set_axisbelow(True); [s.set_visible(False) for s in a.spines.values()]; a.tick_params(length=0); a.minorticks_off(); a.set_title(title, loc="center")
def main():
    d = pd.read_csv(RES / "E50_null_families_rows.csv"); f, ax = plt.subplots(2, 1, figsize=(7.1, 5.6), gridspec_kw=dict(hspace=.42))
    a = ax[0]; G = [("reversible", "raw", "other\nreversible"), ("fBm, H > 1/2", "raw", "fBm,\nraw"), ("fBm, H > 1/2", "levelled", "fBm,\nlevelled"), ("flows", "levelled", "flows,\nlevelled"), ("ASEP, driven", "levelled", "driven ASEP,\nlevelled"), ("maps", "levelled", "chaotic maps,\nlevelled")]; T = []
    for i, ((g, m, lb), c) in enumerate(zip(G, V)): v = d[(d.group == g) & (d.method == m)].I1.values; violin(a, i, v, c); T.append(f"{lb}\n$n={len(v):,}$".replace(",", "{,}") if False else f"{lb}\nn = {len(v):,}"); print(g, m, len(v), np.percentile(v, [0, 25, 50, 75, 100]).round(6))
    a.axhline(np.log(2), color="k", lw=.9, ls="--", zorder=1); a.text(-.55, np.log(2) * 1.12, "maximum, ln 2", fontsize=8, va="bottom", ha="left", bbox=dict(fc="w", ec="none", pad=1), zorder=2); a.set_xticks(range(6)); a.set_xticklabels(T); a.set_ylabel("irreversibility (nats)"); a.set_ylim(8e-7, 3); a.set_xlim(-.6, 5.6); frame(a, "Groups of systems"); letter(a, "a", -.1, 1.01)
    a = ax[1]; H = (.6, .7, .8, .9, .95); q = d[d.group == "fBm, H > 1/2"]
    for i, h in enumerate(H):
        for m, c, s in (("raw", V[1], -.21), ("levelled", V[2], .21)): v = q[(q.value == h) & (q.method == m)].I1.values; violin(a, i + s, v, c, .18); print(h, m, len(v), np.percentile(v, [25, 50, 75]).round(6))
    a.set_xticks(range(5)); a.set_xticklabels([f"{h}\nn = {len(q[(q.value == h) & (q.method == 'raw')])}" for h in H]); a.set_xlabel("Hurst exponent $H$ of a reversible fBm"); a.set_ylabel("irreversibility (nats)"); a.set_ylim(4e-5, 1.6); a.set_xlim(-.6, 4.6); frame(a, "Raw and levelled fBm"); letter(a, "b", -.1, 1.01)
    a.legend([plt.Rectangle((0, 0), 1, 1, fc=V[1], ec="#333333", alpha=.85), plt.Rectangle((0, 0), 1, 1, fc=V[2], ec="#333333", alpha=.85)], ["raw record", "levelled record"], loc="upper left", ncol=2, frameon=True, facecolor="w", edgecolor="none", framealpha=1); save(f, "violin")
if __name__ == "__main__": main()
