"""Result figures; every value is read from results/."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures.style import *
import numpy as np, pandas as pd, math
import fracmotif as fm
from fracmotif import motifs as mo
SHORT = ["White", "Power law", "fGn", "fBm", "ARFIMA", "Logistic", "Hénon", "Tent", "Lorenz", "Rössler", "Mackey–Glass", "Frac. Lorenz", "OU", "Ising", "ASEP"]; IDS = [f"S{i:02d}" for i in range(1, 16)]; NM = dict(zip(IDS, SHORT))
FAM = {**{i: C["blue"] for i in ("S01", "S02", "S03", "S04", "S05", "S13")}, **{i: C["red"] for i in ("S06", "S07", "S08", "S09", "S10", "S11", "S12")}, "S14": C["green"], "S15": C["green"]}
def fig8():
    d = pd.read_csv(RES / "E06_benchmark_exponents.csv"); f, ax = plt.subplots(1, 2, figsize=(7.2, 3.5), gridspec_kw=dict(width_ratios=[1, 1.45], wspace=.32)); a = ax[0]; q = d[d.status == "exact"]
    for (nm, sel, c, mk) in (("short memory", q.plateau == 1, C["blue"], "o"), ("long memory (fBm, $H>1/2$)", (q.plateau < 1), C["red"], "s"), ("cycles", q.plateau == 2, C["green"], "^")): z = q[sel]; a.plot(z.theory, z.exponent, mk, color=c, ms=3.2, alpha=.45, mec="none", label=nm)
    a.plot([0, 2.1], [0, 2.1], color=C["grey"], lw=.8, ls="--"); a.set_xlabel("theoretical exponent"); a.set_ylabel("measured exponent"); a.legend(loc="upper left", handletextpad=.1, borderaxespad=0); a.set_xlim(0, 2.1); a.set_ylim(-.1, 2.6); letter(a, "a", -.18)
    a = ax[1]; r = np.random.default_rng(1); u = d[d.alpha == 1.]
    for i, s in enumerate(IDS):
        z = u[u.system_id == s]; per = z.regime.isin(["periodic", "stable focus"]); a.plot(i + r.uniform(-.18, .18, (~per).sum()), z.exponent[~per], "o", color=FAM[s], ms=4, mfc="w", mew=1); a.plot(i + r.uniform(-.18, .18, per.sum()), z.exponent[per], "^", color=C["orange"], ms=4.2, mfc="w", mew=1)
    for y in (1, 2): a.axhline(y, color=C["light"], lw=.9, zorder=0)
    a.plot([], [], "o", color=C["grey"], mfc="w", label="stochastic, chaotic or lattice"); a.plot([], [], "^", color=C["orange"], mfc="w", label="periodic or stable focus"); a.legend(loc="upper left", ncol=1, borderaxespad=0); a.set_ylim(-.1, 3.1); a.set_xticks(range(15)); a.set_xticklabels(SHORT, rotation=55, ha="right"); a.set_ylabel("measured exponent, $\\alpha=1$"); letter(a, "b", -.12); save(f, "benchmark_exponents")
def fig9():
    d = pd.read_csv(RES / "E09_logistic.csv"); B = np.load(RES / "E09_bifurcation.npy"); f, ax = plt.subplots(6, 1, figsize=(7.2, 5.9), sharex=True, gridspec_kw=dict(hspace=.16, height_ratios=[1.7, 1, 1, 1, 1, 1])); r = d.r.values; a = ax[0]; a.plot(np.repeat(r, 60), B[:, ::-1][:, :60].ravel(), ".", ms=.45, mew=0, color="k", alpha=.55, rasterized=True); a.set_ylabel("$x$")
    a = ax[1]; a.axhline(0, color=C["light"], lw=.8); a.plot(r, d.lyapunov, color=C["red"], lw=.6); a.set_ylim(-1.2, .8); a.set_ylabel("$\\Lambda$"); a = ax[2]; a.plot(r, d["H_a0.5"], color=C["light"], lw=.6); a.plot(r, d["H_a1.0"], color=C["blue"], lw=.7); a.set_ylabel("$\\mathcal{H}_\\alpha$ (nats)"); a = ax[3]; a.plot(r, d["I4_a0.5"], color=C["light"], lw=.6); a.plot(r, d["I4_a1.0"], color=C["purple"], lw=.7); a.set_ylabel("$\\mathcal{I}_{\\alpha,4}$ (nats)")
    a = ax[4]; a.plot(r, d.gap, color=C["teal"], lw=.7); a.set_ylabel("spectral gap"); a = ax[5]; a.axhline(1, color=C["light"], lw=.8); a.axhline(2, color=C["light"], lw=.8); a.plot(r, d.exponent, color=C["orange"], lw=.6); a.set_ylabel("exponent"); a.set_xlabel("control parameter $r$"); a.set_xlim(3.4, 4); ax[0].set_ylim(-.05, 1.35); ax[1].set_ylim(-1.2, 1.6); ax[2].set_ylim(1, 1.95); ax[3].set_ylim(-.05, 1.1); ax[4].set_ylim(-.04, .95); a.set_ylim(.5, 3)
    for x, s in zip(ax, "abcdef"): x.axvspan(1 + math.sqrt(8), 3.8495, color=C["orange"], alpha=.12, lw=0); x.axvline(3.5699457, color=C["grey"], lw=.7, ls=":"); x.text(.006, .80, "("+s+") "+dict(a="bifurcation diagram",b="Lyapunov exponent",c="motif entropy",d="irreversibility, lag 4",e="spectral gap",f="exponent of the total variance")[s], transform=x.transAxes, fontsize=8.5, bbox=dict(fc="w", ec="none", pad=.6, alpha=.85), zorder=9)
    f.align_ylabels(ax); save(f, "logistic_atlas")
def fig10():
    d = pd.read_csv(RES / "E12_irreversibility.csv"); m = pd.read_csv(RES / "FracMotif15K_metadata.csv"); m = m[m.noise_level == "noise-free"].reset_index(drop=True); d["rev"] = m.reversible.values; d["value"] = m.value.values; d["sid"] = m.system_id.values
    f, ax = plt.subplots(1, 3, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1.7, 1, 1], wspace=.42)); a = ax[0]; r = np.random.default_rng(2)
    for i, s in enumerate(IDS):
        z = d[d.sid == s].groupby("config_id")[["I_a1.0_t1", "iaaft_a1.0_t1"]].mean(); a.semilogy(i - .17 + r.uniform(-.08, .08, len(z)), z.iloc[:, 0], "o", color=FAM[s], ms=3.4, mfc="w", mew=.9); a.semilogy(i + .17 + r.uniform(-.08, .08, len(z)), z.iloc[:, 1], "x", color=C["grey"], ms=3, mew=.8)
    a.axhline(math.log(2), color=C["light"], lw=.9); a.text(14.6, math.log(2) * 1.12, "ln 2", fontsize=8, ha="right", color=C["grey"]); a.plot([], [], "o", color=C["grey"], mfc="w", label="signal"); a.plot([], [], "x", color=C["grey"], label="IAAFT surrogate"); a.set_ylim(8e-5, 1.6); a.legend(loc="lower left", ncol=2, handletextpad=.1, borderaxespad=.2, columnspacing=1); a.set_xticks(range(15)); a.set_xticklabels(SHORT, rotation=60, ha="right"); a.set_ylabel("$\\mathcal{I}_{1,1}$ (nats)"); letter(a, "a", -.17)
    a = ax[1]; z = d[d.sid == "S15"]
    for al, c, mk in ((1.0, C["green"], "o"), (.5, C["orange"], "s")):
        g = z.groupby("value")[f"I_a{al}_t1"].agg(["mean", "std"]); a.errorbar(2 * g.index - 1, g["mean"], 1.96 * g["std"] / 20 ** .5, fmt=mk + "-", color=c, ms=3.6, mfc="w", lw=1, label=f"$\\alpha$ = {al:g}")
    g = z.groupby("value")["iaaft_a1.0_t1"].mean(); a.plot(2 * g.index - 1, g, "x:", color=C["grey"], ms=3.5, lw=.8, label="surrogate"); a.set_yscale("log"); a.set_ylim(8e-5, 1.6); a.set_xlabel("driving asymmetry $2u-1$"); a.set_ylabel("$\\mathcal{I}_{\\alpha,1}$, ASEP (nats)"); a.legend(loc="lower left", handletextpad=.3, borderaxespad=.2); letter(a, "b", -.32)
    a = ax[2]; q = pd.read_csv(RES / "E05_floor.csv"); z = d[(d.sid == "S04")].groupby("value")[["I_a1.0_t1", "iaaft_a1.0_t1"]].mean(); a.semilogy(z.index, z.iloc[:, 0], "o-", color=C["blue"], ms=3.6, mfc="w", lw=1, label="fBm"); L = pd.read_csv(RES / "E13_surrogates_scale.csv"); L = L[L.system == 3].groupby("config_id").I_levelled_s1.mean(); a.semilogy(z.index, L.values, "s--", color=C["red"], ms=3.4, mfc="w", lw=1, label="fBm, levelled"); w = d[d.sid == "S03"].groupby("value")["I_a1.0_t1"].mean(); a.semilogy(w.index, w, "^-", color=C["grey"], ms=3.6, mfc="w", lw=1, label="fGn"); a.set_xlabel("Hurst exponent $H$"); a.set_ylabel("apparent $\\mathcal{I}_{1,1}$ (nats)"); a.legend(loc="upper left", borderaxespad=0); letter(a, "c", -.32); save(f, "irreversibility")
def fig11():
    v = pd.read_csv(RES / "E22_kernel_variance.csv"); t = pd.read_csv(RES / "E22_tracking.csv"); f, ax = plt.subplots(1, 3, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=.45)); S = [("uniform", 0, C["grey"], "-", "uniform"), ("fractional", .6, C["red"], "-", "fractional 0.6"), ("fractional", .3, C["orange"], "-", "fractional 0.3"), ("exponential", 128, C["blue"], "--", "exponential 128"), ("sliding", 256, C["green"], ":", "sliding 256")]
    a = ax[0]
    for k, p, c, s, l in S: q = v[(v.kernel == k) & (v.parameter == p)]; a.loglog(q.n, q["var"], s, color=c, label=l)
    a.set_xlabel("sample size $n$"); a.set_ylabel("total motif variance"); letter(a, "a", -.3); a = ax[1]; q0 = t[t.n == 4096]
    for k, p, c, s, l in S: q = q0[(q0.kernel == k) & (q0.parameter == p)]; a.loglog(q.m, q.risk, s, color=c, label=l)
    a.set_xlabel("samples since the switch, $m$"); a.set_ylabel("squared error"); letter(a, "b", -.3); a = ax[2]; u = q0[q0.kernel == "uniform"].set_index("m").risk
    for p, c in ((.3, C["orange"]), (.5, C["purple"]), (.6, C["red"]), (.8, C["teal"])): q = q0[(q0.kernel == "fractional") & (q0.parameter == p)].set_index("m").risk; a.semilogx(q.index, q / u, color=c, marker="o", ms=3, mfc="w", lw=1, label=f"$\\alpha$ = {p:g}")
    a.axhline(1, color=C["grey"], lw=.8, ls="--"); a.set_ylim(0, 3); a.set_xlabel("samples since the switch, $m$"); a.set_ylabel("error relative to uniform"); a.legend(loc="upper left", borderaxespad=0, handlelength=1.4); letter(a, "c", -.3)
    h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(.5, -.16), columnspacing=1.2, handlelength=1.8); save(f, "kernel_controls")
def fig12():
    d = pd.read_csv(RES / "E07_identification.csv"); d = d[(d.split == "held-out realisations") & (d.noise == "noise-free")]; M = ["FracMotif, four orders", "FracMotif, uniform order only", "motif transition network", "classical motif frequency", "permutation entropy family", "sample and multiscale entropy", "fractal dimensions", "scaling exponents (R/S, DFA, MF-DFA)", "recurrence quantification", "visibility graphs", "spectral and long-memory estimators", "all baselines", "FracMotif + all baselines"]; T0 = list(d.target.unique())
    lab = ["FracMotif, four orders", "FracMotif, $\\alpha=1$ only", "motif transition network", "classical motif frequency", "permutation entropies", "sample and multiscale entropy", "fractal dimensions", "scaling exponents", "recurrence quantification", "visibility graphs", "spectral, long memory", "all baselines", "FracMotif and all baselines"]
    Z = np.array([[d[(d.target == t) & (d.method == m)].r2.iloc[0] for t in T0] for m in M]); f, a = plt.subplots(figsize=(7.2, 4.6)); im = a.imshow(np.clip(Z, 0, 1), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]): a.text(j, i, f"{Z[i, j]:.3f}".replace("-", "−"), ha="center", va="center", fontsize=8, color="w" if Z[i, j] > .6 else "k")
    a.set_xticks(range(len(T0))); a.set_xticklabels(["$H$\nfGn", "$H$\nfBm", "$\\delta$\nARFIMA", "$b$\npower law", "$\\log_{10}\\kappa$\nOU", "$r$\nlogistic", "$q$\nfrac.\nLorenz", "$\\log_{10}\\tau_d$\nMackey–\nGlass", "$u$\nASEP"]); a.set_yticks(range(len(M))); a.set_yticklabels(lab); a.spines[:].set_visible(False); a.tick_params(length=0); cb = f.colorbar(im, ax=a, pad=.02, fraction=.03); cb.set_label("$R^2$, held-out realisations"); save(f, "identification")
def fig13():
    n = pd.read_csv(RES / "E16_noise.csv"); L = pd.read_csv(RES / "E17_length_hurst.csv"); s = pd.read_csv(RES / "E17_length_stats.csv"); t = pd.read_csv(RES / "E42_ties.csv"); f, ax = plt.subplots(2, 2, figsize=(7.2, 5), gridspec_kw=dict(wspace=.34, hspace=.5)); a = ax[0, 0]; lv = ["none", "30", "20", "10", "0"]
    for k, c, mk in (("S06", C["red"], "o"), ("S09", C["orange"], "s"), ("S15", C["green"], "^"), ("S04", C["blue"], "D"), ("S01", C["grey"], "v")): q = n[n.system == k]; a.semilogy(range(5), q.irreversibility, mk + "-", color=c, ms=4, mfc="w", lw=1, label=NM[k])
    a.set_xticks(range(5)); a.set_xticklabels(lv); a.set_xlabel("signal-to-noise ratio (dB)"); a.set_ylabel("$\\mathcal{I}_{1,1}$ (nats)"); a.legend(ncol=2, loc="lower left", borderaxespad=0, columnspacing=.8, handletextpad=.3); a.set_ylim(3e-5, 1); letter(a, "a", -.2)
    a = ax[0, 1]
    for m, c, mk, lb in (("turning", C["red"], "o", "turning motifs"), ("dfa", C["blue"], "s", "DFA"), ("lw", C["grey"], "^", "local Whittle")): q = L[(L.method == m) & (L.H == .5)]; a.loglog(q.n, q.rmse, mk + "-", color=c, ms=4, mfc="w", lw=1, label=lb)
    a.set_xlabel("sample size $N$"); a.set_ylabel("RMSE of $H$, $H=0.5$"); a.legend(borderaxespad=0); letter(a, "b", -.2); a = ax[1, 0]
    for d, c, mk in ((3, C["blue"], "o"), (4, C["red"], "s"), (5, C["green"], "^")):
        q = s[(s.d == d) & (s.source == "white noise")]; a.loglog(q.n, q.I_a1, mk + "-", color=c, ms=4, mfc="w", lw=1, label=f"$d$ = {d}")
    q = s[(s.d == 3) & (s.source == "fBm H=0.9")]; a.loglog(q.n, q.I_a1, "D--", color=C["purple"], ms=3.6, mfc="w", lw=1, label="fBm, $H=0.9$, $d=3$"); a.set_xlabel("sample size $N$"); a.set_ylabel("apparent $\\mathcal{I}_{1,1}$ (nats)"); a.set_ylim(8e-5, 1); a.legend(borderaxespad=0, loc="lower left", ncol=2, columnspacing=.8); letter(a, "c", -.2); a = ax[1, 1]; a.loglog(t.levels, t.I_order_rule, "o-", color=C["red"], ms=4, mfc="w", lw=1, label="ties by order of appearance"); a.loglog(t.levels, t.I_dither, "s-", color=C["blue"], ms=4, mfc="w", lw=1, label="seeded dither"); a.set_xlabel("quantisation levels"); a.set_ylabel("apparent irreversibility (nats)"); a.legend(borderaxespad=0); letter(a, "d", -.2)
    from matplotlib.ticker import NullFormatter, FixedLocator
    for a in (ax[0, 1], ax[1, 0]): a.xaxis.set_major_locator(FixedLocator([256, 1024, 4096])); a.set_xticklabels(["256", "1024", "4096"]); a.xaxis.set_minor_formatter(NullFormatter())
    ax[0, 1].yaxis.set_major_locator(FixedLocator([.01, .02, .05, .1])); ax[0, 1].set_yticklabels(["0.01", "0.02", "0.05", "0.10"]); ax[0, 1].yaxis.set_minor_formatter(NullFormatter()); save(f, "robustness")
def fig14():
    H, IT, HT, PE, G = [np.load(RES / f"feat_{n}.npy", mmap_mode="r") for n in ("H", "I_trans", "H_trans", "persist", "graph")]; F = np.load(RES / "feat_F.npy", mmap_mode="r"); ex = pd.read_csv(RES / "E06_benchmark_exponents.csv"); x = ex[ex.alpha == 1].groupby("system_id").exponent.mean().reindex(IDS).values; m = lambda Z: np.nanmean(np.asarray(Z).reshape(15, -1), 1)
    cols = [("monotone\nshare", m(F[:, :, :, 0, 19, 0] + F[:, :, :, 0, 19, 5])), ("$\\mathcal{H}_{0.25}$", m(H[:, :, :, 0, 0, 4])), ("$\\mathcal{H}_{1}$", m(H[:, :, :, 0, 0, 19])), ("$\\mathcal{H}_{1}$\n$s=16$", m(H[:, :, :, 0, 4, 19])), ("transition\nentropy", m(HT[:, :, :, 0, 0, 19, 0])), ("$\\mathcal{I}_{1,1}$", m(IT[:, :, :, 0, 0, 19, 0])), ("$\\mathcal{I}_{1,1}$\n$s=16$", m(IT[:, :, :, 0, 4, 19, 0])), ("persist.\n$\\tau=1$", m(PE[:, :, :, 0, 0, 19, 0])), ("persist.\n$\\tau=128$", m(PE[:, :, :, 0, 0, 19, 7])), ("spectral\ngap", m(G[:, :, :, 0, 5])), ("exponent\n$\\alpha=1$", x)]
    V = np.array([c[1] for c in cols]).T; Z = (V - V.min(0)) / np.ptp(V, axis=0); f = plt.figure(figsize=(7.2, 8.6)); g = f.add_gridspec(3, 6, height_ratios=[2.9, 1.25, 1.25], hspace=.12, wspace=.25); a = f.add_subplot(g[0, :]); a.imshow(Z, cmap="Blues", aspect="auto", vmin=0, vmax=1.1)
    for i in range(15):
        for j in range(V.shape[1]): a.text(j, i, f"{V[i, j]:.3f}" if V[i, j] < 9.5 else f"{V[i, j]:.1f}", ha="center", va="center", fontsize=8, color="w" if Z[i, j] > .62 else "k")
    a.set_xticks(range(len(cols))); a.set_xticklabels([c[0] for c in cols]); a.set_yticks(range(15)); a.set_yticklabels(SHORT); a.xaxis.tick_top(); a.tick_params(length=0); a.spines[:].set_visible(False); a.text(-.115, 1.09, "a", transform=a.transAxes, fontsize=11, fontweight="bold")
    T = np.load(RES / "feat_tens.npy", mmap_mode="r"); P = mo.patterns(3); ang = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, 7)[:-1]; order = [0, 1, 3, 5, 4, 2]; pos = {c: (np.cos(ang[k]), np.sin(ang[k])) for k, c in enumerate(order)}; from matplotlib.patches import FancyArrowPatch
    for k, (s, c, t) in enumerate(((0, 0, "White noise"), (3, 8, "fBm, $H=0.85$"), (5, 9, "Logistic, $r=4$"), (5, 6, "Logistic, $r=3.83$"), (8, 0, "Lorenz, $\\rho=28$"), (14, 9, "ASEP, $u=1$"))):
        a = f.add_subplot(g[1 + k // 3, 2 * (k % 3):2 * (k % 3) + 2]); a.set_xlim(-1.75, 1.75); a.set_ylim(-1.6, 1.75); a.set_aspect("equal"); a.axis("off"); p = np.asarray(T[s, c, :, 0, 19, 0]).mean(0); w = np.asarray(F[s, c, :, 0, 19]).mean(0); J = p * w[:, None]
        for i in range(6):
            for j in range(6):
                if J[i, j] < .004: continue
                if i == j: x0, y0 = pos[i]; a.add_patch(plt.Circle((x0 * 1.13, y0 * 1.13), .15, fill=False, ec=FAM[IDS[s]], lw=.5 + 7 * J[i, j], zorder=4)); continue
                a.add_patch(FancyArrowPatch(pos[i], pos[j], connectionstyle="arc3,rad=.18", arrowstyle="-|>", mutation_scale=5, lw=.4 + 7 * J[i, j], color=FAM[IDS[s]], alpha=.75, shrinkA=5, shrinkB=5))
        for c_, (x0, y0) in pos.items(): a.plot(x0, y0, "o", ms=2.5 + 14 * w[c_] ** .5 if w[c_] > 0 else 2.5, color="w" if w[c_] > 0 else C["light"], mec=INK if w[c_] > 0 else C["light"], mew=.9, zorder=5); a.text(x0 * 1.52, y0 * 1.42, "".join(map(str, P[c_])), ha="center", va="center", fontsize=7.6, color=INK if w[c_] > 0 else C["grey"], zorder=6)
        a.set_title(t, loc="center", fontsize=9, y=.99)
        if k == 0: a.text(-.12, 1.0, "b", transform=a.transAxes, fontsize=11, fontweight="bold")
    save(f, "atlas")
INK = "#222222"
def figS1():
    d = pd.read_csv(RES / "E23_runtime.csv"); f, a = plt.subplots(figsize=(6, 3.8)); mk = "os^Dv<>Pp*Xh"
    for i, (n, q) in enumerate(d.groupby("operation", sort=False)): a.loglog(q.n, q.seconds, mk[i] + "-", ms=4, mfc="w", lw=1, label=n, color=plt.cm.tab20(i / 12))
    a.set_xlabel("series length $N$"); a.set_ylabel("median wall time (s)"); a.legend(loc="center left", bbox_to_anchor=(1.01, .5)); save(f, "runtime")
def figS2():
    d = pd.read_csv(RES / "E18_sensitivity.csv"); f, ax = plt.subplots(2, 4, figsize=(7.2, 4.4), gridspec_kw=dict(wspace=.4, hspace=.32), sharex="col"); K = (("S01", C["grey"]), ("S04", C["blue"]), ("S06", C["red"]), ("S09", C["orange"]), ("S14", C["green"]), ("S15", C["purple"]))
    for j, (x, l) in enumerate((("order", "order $\\alpha$"), ("scale", "scale $s$"), ("lag", "lag $\\tau$"), ("alphabet", "length $d$"))):
        for i, y in enumerate(("entropy", "irreversibility")):
            a = ax[i, j]
            for s, c in K: q = d[(d.axis == x) & (d.system == s)]; a.plot(q.level, q[y], "o-", ms=2.8, mfc="w", lw=1, color=c, label=NM[s])
            if x in ("scale", "lag"): a.set_xscale("log", base=2)
            if i: a.set_yscale("log"); a.set_xlabel(l)
            if j == 0: a.set_ylabel(y + " (nats)")
            if i == 0: a.set_title(dict(order="(a) Entropy, order", scale="(b) Entropy, scale", lag="(c) Transition entropy", alphabet="(d) Normalized entropy")[x], fontsize=9.5)
            if i == 1: a.set_title("("+"efgh"[j]+") Irreversibility", fontsize=9.5)
    h, l = ax[0, 0].get_legend_handles_labels(); f.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(.5, -.06)); save(f, "sensitivity")
def figS3():
    d = pd.read_csv(RES / "E05_overlap_exact.csv"); c = pd.read_csv(RES / "E04_antipersistent.csv"); f, ax = plt.subplots(1, 2, figsize=(7.2, 3), gridspec_kw=dict(wspace=.3)); a = ax[0]
    for h, k in ((.1, C["blue"]), (.2, C["red"]), (.3, C["green"]), (.4, C["orange"])): q = c[c.H == h]; a.plot(q.alpha, q.theory_linear, color=C["light"], lw=3); a.plot(q.alpha, q.slope_linear, color=k, label=f"$H$ = {h:g}")
    a.legend(); a.set_xlabel("fractional order $\\alpha$"); a.set_ylabel("exponent, linear input"); letter(a, "a", -.14); a = ax[1]
    for h, k in ((.1, C["blue"]), (.2, C["red"]), (.3, C["green"]), (.4, C["orange"])): q = c[c.H == h]; a.plot(q.alpha, q.theory_sign, color=C["light"], lw=3); a.plot(q.alpha, q.slope_sign, color=k)
    a.set_ylim(ax[0].get_ylim()); a.set_xlabel("fractional order $\\alpha$"); a.set_ylabel("exponent, sign indicator"); letter(a, "b", -.14); save(f, "antipersistent")
if __name__ == "__main__":
    for g in sys.argv[1:] or ["fig8", "fig9", "fig10", "fig11", "fig12", "fig13", "fig14", "figS1", "figS2", "figS3"]: globals()[g]()
