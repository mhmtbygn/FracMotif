"""Theory figures."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures.style import *
import numpy as np, pandas as pd, math
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from fracmotif import kernels as K, theory as T, motifs as mo
import fracmotif as fm
def fig2():
    f = plt.figure(figsize=(7.2, 4.3)); g = f.add_gridspec(2, 6, height_ratios=[1, 1.75], hspace=.55, wspace=.35); P = mo.patterns(3); cls = mo.shape_classes(); order = [0, 5, 1, 3, 2, 4]; col = [C["blue"], C["red"], C["green"]]; nm = ["increasing", "decreasing", "peak", "peak", "valley", "valley"]
    for i, c in enumerate(order):
        ax = f.add_subplot(g[0, i]); ax.plot(range(3), P[c], "-o", color=col[cls[c]], ms=5); ax.set_xlim(-.4, 2.4); ax.set_ylim(-.5, 2.5); ax.set_xticks([]); ax.set_yticks([]); ax.spines[["left", "bottom"]].set_visible(False); ax.set_title(f"$\\pi_{c+1}$ = {''.join(map(str, P[c]))}", loc="center"); ax.text(1, -.95, nm[i], ha="center", fontsize=8, color=col[cls[c]])
        if i == 0: ax.text(-.35, 1.18, "a", transform=ax.transAxes, fontsize=11, fontweight="bold")
        if i % 2 == 0: f.text(ax.get_position().x1 + .012, ax.get_position().y0 + .085, "$\\leftrightarrow$", ha="center", fontsize=13)
    n = 4096; k = np.arange(n); ax = f.add_subplot(g[1, :3]); sty = ["-", "--", "-.", ":"]
    for a, s, c in zip((.2, .5, .8, 1.), sty, (C["blue"], C["red"], C["green"], C["grey"])): ax.loglog(k[1:], K.fractional(a, n)[1:], s, color=c, label=f"$\\alpha$ = {a:g}")
    ax.loglog(k[1:], K.exponential(1 / 64, n)[1:], color=C["light"], lw=1, label="exponential, 64"); ax.set_ylim(1e-4, 2); ax.set_xlabel("lag $k$"); ax.set_ylabel("kernel $w(k)$"); ax.legend(ncol=2, loc="lower left"); letter(ax, "b", -.18)
    ax = f.add_subplot(g[1, 3:]); m = k[1:] / n
    for a, s, c in zip((.2, .5, .8, 1.), sty, (C["blue"], C["red"], C["green"], C["grey"])): w = K.fractional(a, n); ax.plot(m, np.cumsum(w)[:-1] / w.sum(), s, color=c)
    ax.set_xlabel("most recent fraction of the record, $m/n$"); ax.set_ylabel("share of kernel mass, $W_m/W_n$"); ax.text(.3, .87, "$\\alpha=0.2$", color=C["blue"], fontsize=8, ha="right"); ax.text(.55, .19, "classical, $\\alpha=1$", color=C["grey"], fontsize=8); ax.yaxis.set_label_position("right"); ax.yaxis.tick_right(); ax.spines["right"].set_visible(True); ax.spines["left"].set_visible(False); letter(ax, "c", -.06); save(f, "motifs_kernels")
def fig3():
    e = pd.read_csv(RES / "E04_map_exact.csv"); m = pd.read_csv(RES / "E04_mc.csv"); f = plt.figure(figsize=(7.2, 4.6)); g = f.add_gridspec(2, 2, width_ratios=[1.55, 1], hspace=.55, wspace=.42); ax = [f.add_subplot(g[:, 0]), f.add_subplot(g[0, 1]), f.add_subplot(g[1, 1])]; a = ax[0]; al = np.linspace(.02, 1, 200); be = np.linspace(.05, 2, 200); Z = np.minimum(np.minimum(2 * al[:, None], be[None]), 1)
    im = a.imshow(Z, origin="lower", extent=[be[0], be[-1], al[0], al[-1]], aspect="auto", cmap="Blues", vmin=0, vmax=1.15); a.plot(be, np.minimum(be, 1) / 2, color=C["red"], lw=1.8); a.plot(1, .5, "*", color=C["red"], ms=9, mec="w", mew=.5)
    r = []
    for (b, x), q in m.groupby(["beta", "alpha"]): q = q[q.n >= 1024]; r.append((b, x, -np.polyfit(np.log(q.n), np.log(q.var_mc), 1)[0]))
    r = np.array(r); a.scatter(r[:, 0], r[:, 1], c=r[:, 2], cmap="Blues", vmin=0, vmax=1.15, s=26, ec="k", lw=.6, zorder=5); a.set_ylim(.02, 1.04); a.set_xticks([.2, .4, .6, .8, 1, 1.5, 2]); a.set_xlabel("memory exponent $\\beta$"); a.set_ylabel("fractional order $\\alpha$"); cb = f.colorbar(im, ax=a, orientation="horizontal", pad=.14, shrink=.8); cb.set_label("exponent of Var $F$: theory (map) and simulation (circles)", fontsize=8)
    a.text(1.12, .23, "I: $n^{-2\\alpha}$", fontsize=11); a.text(.12, .84, "II: $n^{-\\beta}$", fontsize=11); a.text(1.3, .84, "III: $n^{-1}$", fontsize=11, color="w"); a.text(1.55, .52, "$\\alpha_c=1/2$", fontsize=9, color="w"); a.text(.63, .235, "$\\alpha_c=\\beta/2$", fontsize=8.5); letter(a, "a", -.14)
    a = ax[1]; b = .6
    for x, c, mk in ((.1, C["blue"], "o"), (.3, C["red"], "s"), (.7, C["green"], "^")):
        q = m[(m.beta == b) & (m.alpha == x)]; a.loglog(q.n, q.var_exact, color=c); a.errorbar(q.n, q.var_mc, 1.96 * q.se, fmt=mk, color=c, ms=3.5, mfc="w", lw=.8); a.text(q.n.iloc[-1] * 1.25, q.var_exact.iloc[-1], f"$\\alpha$={x:g}", color=c, fontsize=8, va="center")
    a.set_xlim(45, 1.6e5); a.set_xlabel("sample size $n$"); a.set_ylabel("Var $F$"); a.set_title("$\\beta=0.6$, $\\alpha_c=0.3$"); letter(a, "b", -.3)
    a = ax[2]; st = {.4: (C["blue"], "-"), .8: (C["red"], "--"), 1.5: (C["green"], "-.")}
    for b, (c, s) in st.items():
        q = e[e.beta == b]; a.plot(q.alpha, q.slope_2_20, s, color=c); a.plot(q.alpha, q.theory, color=C["light"], lw=3, zorder=0); a.text(.99, min(b, 1) + .03, f"$\\beta$={b:g}", color=c, fontsize=8, ha="right")
    a.set_ylim(0, 1.15); a.set_xlabel("fractional order $\\alpha$"); a.set_ylabel("local exponent at $n=2^{20}$"); letter(a, "c", -.3); save(f, "alpha_beta_map")
def fig4():
    i = pd.read_csv(RES / "E03_iid.csv"); l = pd.read_csv(RES / "E05_overlap_lag_mc.csv"); o = pd.read_csv(RES / "E05_overlap_exact.csv", dtype={"motif": str}); mc = pd.read_csv(RES / "E05_overlap_mc.csv", dtype={"motif": str}); f, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=.5)); a = ax[0]
    for x, c, mk in ((.2, C["blue"], "o"), (.5, C["red"], "s"), (1., C["grey"], "^")): q = i[i.alpha == x]; a.loglog(q.n, q.var_exact, color=c); a.loglog(q.n, q.var_asym, ":", color=c); p = q.dropna(); a.plot(p.n, p.var_mc, mk, color=c, mfc="w", ms=3.5); a.text(q.n.iloc[-1] * 1.5, q.var_exact.iloc[-1], f"$\\alpha$={x:g}", color=c, fontsize=8, va="center")
    a.set_xlim(10, 6e7); a.set_xticks([1e2, 1e4, 1e6]); a.set_xlabel("sample size $n$"); a.set_ylabel("Var $F$, independent"); letter(a, "a", -.3); a = ax[1]; a.axhline(0, color=C["light"], lw=.8); a.bar(l.lag[1:], l.cov_exact[1:], color=C["blue"], alpha=.35, width=.6); a.errorbar(l.lag[1:], l.cov_mc[1:], 1.96 * l.se[1:], fmt="o", color=C["blue"], ms=3.5, mfc="w"); a.set_xlabel("lag $h$"); a.set_ylabel("Cov, motif 012"); a.set_title("overlap ends at $h=d$"); letter(a, "b", -.38)
    a = ax[2]; r = np.random.default_rng(0)
    for d, c, mk in ((3, C["blue"], "o"), (4, C["red"], "s"), (5, C["green"], "^")): q = o[o.d == d]; a.plot(d + r.uniform(-.16, .16, len(q)), q.long_run_ratio, mk, color=c, ms=3.5, alpha=.6, mec="none")
    a.axhline(1, color=C["grey"], ls="--", lw=.8); a.text(2.6, 1.03, "independence", fontsize=8, color=C["grey"]); a.set_xlim(2.55, 5.4); a.set_xticks([3, 4, 5]); a.set_xlabel("motif length $d$"); a.set_ylabel("$S_m\\,/\\,p_m(1-p_m)$"); letter(a, "c", -.35); save(f, "independent_overlap")
def fig5():
    c0 = pd.read_csv(RES / "E05_transfer_cov.csv", dtype={"motif": str}); v = pd.read_csv(RES / "E05_transfer_var.csv", dtype={"motif": str}); f, ax = plt.subplots(1, 3, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=.48)); a = ax[0]; H = .8
    for (s, m), c, mk, lb in ((("fBm", "012"), C["red"], "o", "integrated, 012"), (("fBm", "peak"), C["blue"], "s", "integrated, peak"), (("fGn", "012"), C["grey"], "^", "stationary, 012")):
        q = c0[(c0.H == H) & (c0.source == s) & (c0.motif == m)]; ok = (q["cov"].abs() > 2 * q.se); a.loglog(q.lag[ok], q["cov"].abs()[ok], mk, color=c, ms=3.8, mfc="w", label=lb)
        if s == "fBm": a.loglog(q.lag, q.theory, color=c, lw=1)
    a.set_ylim(1e-5, .4); a.set_xlabel("lag $h$"); a.set_ylabel("|Cov| of motif indicator"); a.text(30, .035, "integrated, 012", color=C["red"], fontsize=8); a.text(40, 5e-4, "integrated,\npeak", color=C["blue"], fontsize=8); a.text(1.1, 2.2e-5, "stationary, 012", color=C["grey"], fontsize=8); a.set_title("$H=0.8$"); letter(a, "a", -.27); a = ax[1]
    for (s, m), c, mk in ((("fBm", "012"), C["red"], "o"), (("fBm", "peak"), C["blue"], "s"), (("fGn", "012"), C["grey"], "^")):
        q = v[(v.H == H) & (v.source == s) & (v.motif == m) & (v.n >= 512)]; z = q.groupby("alpha").apply(lambda t: -np.polyfit(np.log(t.n), np.log(t["var"]), 1)[0], include_groups=False); be = {"012": 2 - 2 * H, "peak": 4 - 4 * H}[m] if s == "fBm" else 1; x = np.linspace(.05, 1, 100); a.plot(x, np.minimum(2 * x, min(be, 1)), color=c, lw=1); a.plot(z.index, z.values, mk, color=c, ms=4, mfc="w")
    a.text(.62, 1.05, "stationary", color=C["grey"], fontsize=8); a.text(.62, .67, "peak, $\\nu_m=2$", color=C["blue"], fontsize=8); a.text(.62, .27, "012, $\\nu_m=1$", color=C["red"], fontsize=8); a.set_ylim(0, 1.18); a.set_xlabel("fractional order $\\alpha$"); a.set_ylabel("variance exponent"); letter(a, "b", -.27)
    a = ax[2]; h = np.linspace(.01, .99, 200); g = lambda r: np.where(r * (2 - 2 * h) < 1, r * (2 - 2 * h), 1) / 2; a.plot(h, g(1), color=C["red"]); a.plot(h, g(2), "--", color=C["blue"]); a.axhline(.5, color=C["grey"], ls=":", lw=1.2); a.set_ylim(0, .6); a.set_xlabel("Hurst exponent $H$ of the increments"); a.set_ylabel("critical order $\\alpha_c$"); a.text(.03, .52, "stationary input, all $H$", fontsize=8, color=C["grey"]); a.text(.5, .24, "012", fontsize=8, color=C["red"]); a.text(.9, .33, "peak", fontsize=8, color=C["blue"], ha="left"); letter(a, "c", -.27); save(f, "memory_transfer")
def fig6():
    q0 = pd.read_csv(RES / "E05_floor.csv"); f, ax = plt.subplots(1, 3, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=.45)); S = (("white noise", C["grey"], "^"), ("fBm H=0.7", C["blue"], "s"), ("fBm H=0.9", C["red"], "o"))
    for a, (y, se, lo, hi, lab, t) in zip(ax, (("bias", "bias_se", "lower", "upper", "entropy deficit (nats)", "a"), ("floor", "floor_se", "f_lower", "f_upper", "apparent irreversibility (nats)", "b"))):
        for s, c, mk in S:
            q = q0[(q0.source == s) & (q0.alpha == 1)]; a.fill_between(q.n, 2 * q[lo], q[hi], color=c, alpha=.15, lw=0); a.loglog(q.n, q[y], mk + "-", color=c, ms=3.5, mfc="w", lw=1, label=s.replace("H=", "$H$="))
        a.set_xlabel("sample size $n$"); a.set_ylabel(lab); letter(a, t, -.3)
    z = pd.read_csv(RES / "E13_drift_floor.csv"); z = z[(z.H == .9) & (z.input == "levelled") & (z.n <= 16384)]; ax[1].loglog(z.n, z.floor, "o--", color=C["red"], ms=3.5, mfc=C["red"], lw=1); ax[1].text(70, 6e-5, "filled, dashed:\nfBm $H$=0.9\nafter levelling", fontsize=8, color=C["red"], va="bottom", linespacing=1.1)
    ax[0].legend(loc="lower left", fontsize=8, borderaxespad=0); a = ax[2]
    for s, c, mk in S:
        q = q0[(q0.source == s) & (q0.n == 16384)]; a.semilogy(q.alpha, q.floor, mk + "-", color=c, ms=4, mfc="w", lw=1)
    a.set_xlabel("fractional order $\\alpha$"); a.set_ylabel("floor at $n=2^{14}$ (nats)"); letter(a, "c", -.3); save(f, "bias_floor")
if __name__ == "__main__":
    for g in sys.argv[1:] or ["fig2", "fig3", "fig4", "fig5", "fig6"]: globals()[g]()
