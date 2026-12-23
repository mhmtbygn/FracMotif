"""Overview diagram and the explanatory figure on inherited memory and levelling."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures.style import *
import numpy as np, pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from fracmotif import motifs as mo, nulls as N
MC = {0: "#B2182B", 5: "#2166AC"}; GREY = "#D9D9D9"; col = lambda m: MC.get(int(m), GREY)
def overview():
    W, H = 170, 84; f = plt.figure(figsize=(W / 25.4, H / 25.4)); a = f.add_axes([0, 0, 1, 1]); a.set_xlim(0, W); a.set_ylim(0, H); a.axis("off")
    pal = dict(b=("#E8F0F8", "#7FA6CC"), g=("#EAF4EC", "#86B794"), o=("#FCF0E3", "#E0AE7A"), p=("#F0EDF7", "#A79BCB"))
    def box(x, y, w, h, t, k, z=9): fc, ec = pal[k]; a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2.6", fc=fc, ec=ec, lw=1.1, zorder=2)); a.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=z, linespacing=1.3, zorder=4)
    def arrow(p, q, rad=0.): a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=4.2,head_width=2.2", lw=1.2, color="#5A5A5A", shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}", zorder=1))
    g = np.random.default_rng(4); x = N.fbm(.8, 26, 1, g)[0]; X = (x - x.min()) / np.ptp(x)
    box(4, 56, 34, 22, "", "b"); a.plot(9 + np.arange(26), 60.5 + 9 * X, "-o", color="#2166AC", lw=1, ms=1.7, zorder=3); a.text(21, 74.3, "Signal", ha="center", va="center", fontsize=9, zorder=4)
    box(50, 56, 34, 22, "", "b"); a.text(67, 74.3, "Motif string", ha="center", va="center", fontsize=9, zorder=4); s = mo.encode(x, 3)[:9]; nm = ["012", "021", "102", "120", "201", "210"]
    for i, m in enumerate(s): a.add_patch(Rectangle((53.6 + 3 * i, 65.2), 2.6, 4.4, fc=col(m), ec="none", zorder=3))
    a.text(67, 60.8, "rising 012, falling 210", ha="center", va="center", fontsize=8, color="#444444", zorder=4)
    box(96, 67.5, 30, 10.5, "Memory of the\nmotif: $h^{-\\beta}$", "g"); box(96, 54.5, 30, 10.5, "Memory of the\ncount: order $\\alpha$", "g"); box(138, 56, 28, 22, "Slower decay\nsets the rate:\nexponent\n$\\min(2\\alpha,\\beta,1)$", "g")
    arrow((38, 67), (49.6, 67)); arrow((84, 70), (95.6, 72.75)); arrow((84, 64), (95.6, 59.75)); arrow((126, 72.75), (137.6, 70)); arrow((126, 59.75), (137.6, 64))
    box(4, 8, 34, 26, "Reversible signal\ndrifts by chance and\nappears irreversible", "o"); box(50, 8, 34, 26, "Levelling:\nsubtract the line\nbetween first and\nlast sample", "o"); box(96, 8, 30, 26, "Joint surrogate\ntest of path\nand increments", "p"); box(138, 22.5, 28, 11.5, "Reversibility\nrejected", "p"); box(138, 8, 28, 11.5, "Not rejected", "p")
    arrow((38, 21), (49.6, 21)); arrow((84, 21), (95.6, 21)); arrow((126, 23.5), (137.6, 28.25)); arrow((126, 18.5), (137.6, 13.75))
    a.plot([152, 152, 21, 21], [55.6, 44.5, 44.5, 37], color="#5A5A5A", lw=1.2, solid_joinstyle="round", zorder=1); arrow((21, 37.5), (21, 34.4)); a.text(86.5, 47.2, "in a finite record, a slow motif can imitate an arrow of time", ha="center", va="center", fontsize=8.5, color="#444444", style="italic")
    save(f, "overview")
def strip(ax, s, x0=0, y=0, h=1): ax.bar(np.arange(len(s)) + x0, h, width=.92, bottom=y, color=[col(m) for m in s], lw=0)
def explain():
    f = plt.figure(figsize=(7.1, 5.0)); G = f.add_gridspec(2, 1, hspace=.42, height_ratios=[1, 1.02]); t = G[0].subgridspec(2, 2, height_ratios=[4, .55], hspace=.12, wspace=.22); b = G[1].subgridspec(1, 3, width_ratios=[1.12, 1.12, 1.25], wspace=.42)
    g = np.random.default_rng(12); y = N.fgn(.9, 4096, 1, g)[0]; z = np.cumsum(y); sg = np.sign(z[2:] - z[:-2]); q = np.array([abs(sg[i:i + 80].sum()) for i in range(4000)]); w = slice(k0 := int(np.flatnonzero(q <= 10)[0]), k0 + 80); rows = []
    for j, (v, ti) in enumerate(((y, "Stationary series"), (z, "Its cumulative sum"))):
        s = mo.encode(v, 3); F = np.bincount(s, minlength=6) / len(s); a = f.add_subplot(t[0, j]); a.plot(np.arange(80), v[w], "-", color="#444444", lw=1); a.set_title(ti, pad=5); a.set_xticklabels([]); a.set_ylabel("value"); a.set_xlim(-1, 80); letter(a, "ab"[j], -.13, 1.03)
        c = f.add_subplot(t[1, j]); strip(c, s[w]); c.set_xlim(-1, 80); c.set_yticks([]); c.spines["left"].set_visible(False); c.set_xlabel("sample"); c.set_ylim(0, 1); rn = lambda q: np.diff(np.flatnonzero(np.diff(np.r_[0, np.isin(q, (0,)), 0]))[:]).reshape(-1)[::2]
        r = np.isin(s, (0,)); e = np.flatnonzero(np.diff(np.r_[0, r.astype(int), 0])); L = e[1::2] - e[::2]; rows.append(dict(series=ti, F012=F[0], F210=F[5], mean_run_012=L.mean(), max_run_012=L.max()))
    pd.DataFrame(rows).to_csv(RES / "E67_explanatory_series.csv", index=False); print(pd.DataFrame(rows))
    X = np.load(RES / "E67_example_path.npy"); n = X.shape[1]; k = np.arange(n) / 1000; ln = np.linspace(X[0, 0], X[0, -1], n)
    a = f.add_subplot(b[0]); a.plot(k, X[0], color="#444444", lw=1); a.plot(k, ln, "--", color=C["orange"], lw=1.4); a.set_xlabel("sample (thousands)"); a.set_ylabel("fBm path, $H=0.9$"); a.text(.42, .1, "end-to-end line", color="#A85806", fontsize=8, transform=a.transAxes, va="center"); letter(a, "c", -.24, 1.03)
    a = f.add_subplot(b[1]); a.plot(k, X[1], color="#444444", lw=1); a.axhline(0, ls="--", color=C["orange"], lw=1.4); a.set_xlabel("sample (thousands)"); a.set_ylabel("levelled path"); letter(a, "d", -.24, 1.03)
    a = f.add_subplot(b[2]); cn = [np.bincount(mo.encode(q, 3), minlength=6) for q in X]
    for j, m in enumerate((0, 5)): v = [q[m] for q in cn]; a.bar(np.arange(2) + (j - .5) * .44, v, .42, color=MC[m], hatch=("", "///")[j], ec="w", lw=0); [a.text(i + (j - .5) * .44, u + 40, f"{u:,}", ha="center", va="bottom", fontsize=8) for i, u in enumerate(v)]
    a.set_xticks([0, 1]); a.set_xticklabels(["raw", "levelled"]); a.set_ylabel("motif count"); a.set_ylim(0, 2500); letter(a, "e", -.26, 1.03)
    h = [Rectangle((0, 0), 1, 1, fc=MC[0]), Rectangle((0, 0), 1, 1, fc=MC[5]), Rectangle((0, 0), 1, 1, fc=GREY)]; f.legend(h, ["rising motif 012", "falling motif 210", "peak or valley"], loc="lower center", ncol=3, bbox_to_anchor=(.5, -.035), handlelength=1.2)
    save(f, "explanation")
if __name__ == "__main__": [globals()[n]() for n in (sys.argv[1:] or ("overview", "explain"))]
