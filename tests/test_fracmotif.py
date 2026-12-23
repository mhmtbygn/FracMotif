import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import math, numpy as np
import fracmotif as fm
from fracmotif import kernels as K, motifs as mo, memory as me, transitions as tr, entropy as en, irreversibility as ir, graphs as gr, theory as T, returns as rt, surrogates as su, tensor as te
from data_generation import systems as S, gaussian as G
rng = np.random.default_rng(1)

def test_kernel_recurrence():
    for a in fm.ALPHAS: assert np.allclose(K.fractional(a, 5000), K.fractional_gamma(a, 5000), rtol=1e-9)
def test_kernel_known(): assert np.allclose(K.fractional(.5, 5), [1, .5, .375, .3125, .2734375])
def test_kernel_mass():
    for a in fm.ALPHAS: assert np.isclose(K.fractional(a, 3000).sum(), K.mass(a, 3000), rtol=1e-10)
def test_normalisation_positivity_bounds():
    s = mo.encode(rng.standard_normal(500), 3); F = me.endpoint(s, 6, fm.ALPHAS); assert np.allclose(F.sum(1), 1) and F.min() >= 0 and F.max() <= 1
def test_alpha_one_is_classical():
    s = mo.encode(rng.standard_normal(500), 3); assert np.allclose(me.endpoint(s, 6, [1.0])[0], np.bincount(s, minlength=6) / len(s), atol=1e-14)
    A = tr.joint(s, 6, [1.0], [3])[0, 0]; B = np.zeros((6, 6)); np.add.at(B, (s[:-3], s[3:]), 1); assert np.allclose(A, B / B.sum(), atol=1e-14)
def test_encoding_against_argsort():
    for d in (3, 4, 5):
        x = rng.standard_normal(300); s = mo.encode(x, d); P = mo.patterns(d)
        for t in range(len(s)): assert tuple(P[s[t]]) == tuple(np.argsort(np.argsort(x[t:t + d])))
def test_embedding_delay(): x = rng.standard_normal(60); assert np.array_equal(mo.encode(x, 3, delay=2)[::2], mo.encode(x[::2], 3)[:len(mo.encode(x, 3, delay=2)[::2])])
def test_reversal_equivariance_with_ties():
    x = rng.integers(0, 3, 400).astype(float); u = rng.random(400)
    for d in (3, 4, 5): assert np.array_equal(mo.encode(x[::-1].copy(), d, u=u[::-1].copy()), mo.reversal(d)[mo.encode(x, d, u=u)[::-1]])
def test_time_reversal_transitions():
    x = rng.standard_normal(400); s = mo.encode(x, 3); q = mo.encode(x[::-1].copy(), 3); R = mo.reversal(3); A, B = tr.joint(s, 6, [1.0], [4])[0, 0], tr.joint(q, 6, [1.0], [4])[0, 0]
    assert np.allclose(B, A.T[R][:, R]); assert np.isclose(ir.transition(A, 3), ir.transition(B, 3))
def test_irreversibility_bounds():
    s = mo.encode(np.tile([0, 1, 2, 3, 4, 5.], 50), 3); A = tr.joint(s, 6, [.5], [1])[0, 0]; v = ir.transition(A, 3); assert 0 <= v <= math.log(2) + 1e-12
    assert np.isclose(ir.jsd(np.array([1., 0]), np.array([0, 1.])), math.log(2))
def test_tie_rule_and_palindrome():
    x = np.tile([0, 1, 2, 1.], 2000); f = lambda u: ir.node(np.bincount(mo.encode(x, 3, u=u)[:7996], minlength=6) / 7996, 3)
    assert np.isclose(f(np.zeros(8000)), math.log(2) / 2)  # order-of-appearance ties create false irreversibility
    assert f(rng.random(8000)) < 1e-3                       # sample-attached dither does not
def test_conditional_rows(): A = tr.joint(mo.encode(rng.standard_normal(900), 3), 6, [.3], [1])[0, 0]; assert np.allclose(tr.conditional(A).sum(1), 1)
def test_entropy_bounds(): assert np.isclose(en.shannon(np.ones(6) / 6), math.log(6)); assert en.shannon(np.eye(6)[0]) == 0; assert np.isclose(en.normalized(np.ones(24) / 24), 1)
def test_graph():
    A = np.zeros((3, 3)); A[0, 1] = A[1, 2] = A[2, 0] = 1 / 3; g = gr.summary(A); assert g["scc_size"] == 3 and abs(g["spectral_gap"]) < 1e-9 and np.isclose(g["graph_entropy"], math.log(3))
    P = rng.random((5, 5)); P /= P.sum(1, keepdims=True); Lp, phi = gr.directed_laplacian(P); assert np.allclose(phi @ P, phi) and np.linalg.eigvalsh(Lp).min() > -1e-12
def test_deterministic_sequence(): s = mo.encode(np.arange(100.), 3); F = me.endpoint(s, 6, [.2, 1.])
def test_monotone_series(): F = me.endpoint(mo.encode(np.arange(100.), 3), 6, [.2, 1.]); assert np.allclose(F[:, 0], 1) and np.allclose(en.shannon(F), 0)
def test_affine_monotone_invariance():
    x = rng.standard_normal(500); s = mo.encode(x, 4); assert np.array_equal(s, mo.encode(3 * x + 7, 4)) and np.array_equal(s, mo.encode(np.exp(x), 4))
def test_stability_condition():
    x = rng.standard_normal(2000); e = rng.uniform(-.05, .05, 2000); V = np.lib.stride_tricks.sliding_window_view(x, 4); gap = np.diff(np.sort(V, 1), axis=1).min(1); ok = gap > .1
    assert np.array_equal(mo.encode(x, 4)[ok], mo.encode(x + e, 4)[ok])
def test_trajectory(): I = (rng.random(300) < .3).astype(float); w = K.fractional(.4, 300); a, b = me.trajectory(I, w), me.trajectory_direct(I, w); assert np.allclose(a, b, atol=1e-12); s = I.astype(int); assert np.isclose(a[-1], me.endpoint(s, 2, [.4])[0, 1])
def test_returns():
    s = np.tile([0, 1, 2], 100); r = rt.statistics(s, 3, [.5, 1.]); assert np.allclose(r["mean"], 3) and np.allclose(r["frac"][0], K.fractional(.5, 5)[3]) and np.allclose(r["frac"][1], 1)
def test_iid_overlap():
    J = T.iid_joint(3); assert np.allclose(J.sum((1, 2)), 1) and np.isclose(J[0, 0, 0], 1 / 24) and np.isclose(J[1, 0, 0], 1 / 120)
def test_exact_variance_bernoulli(): g = np.zeros(200); g[0] = 5 / 36; w = K.fractional(.3, 200); assert np.isclose(T.var_exact(.3, g, 200), 5 / 36 * (w ** 2).sum() / w.sum() ** 2)
def test_logistic_exact_patterns():
    n = 2 * 10 ** 6; F = np.bincount(mo.encode(S.logistic_path(4., .3123, n), 3), minlength=6) / n
    y = (np.arange(4 * 10 ** 6) + .5) / (4 * 10 ** 6); f = lambda z: 4 * z * (1 - z); x = np.sin(np.pi * y / 2) ** 2; X = np.stack([x, f(x), f(f(x))], 1); r = np.argsort(np.argsort(X, 1), 1); q = np.array([(r == p).all(1).mean() for p in mo.patterns(3)])
    assert q[5] == 0 and np.abs(F - q).max() < 2e-3
def test_graph_construction_forbidden_lag_one():
    A = tr.joint(mo.encode(rng.standard_normal(5000), 3), 6, [1.], [1])[0, 0]; assert (A > 0).sum() == 18
def test_fgn_covariance():
    e = G.embed(T.fgn_cov(.8, 65)); X = G.sample(e, 64, 40000, rng); assert np.allclose((X[:, :1] * X[:, :6]).mean(0), T.fgn_cov(.8, 6), atol=.02)
def test_seed_reproducibility(): a, b = S.generate(13, 3, 1, 512)[0], S.generate(13, 3, 1, 512)[0]; assert np.array_equal(a, b); assert not np.array_equal(a, S.generate(13, 3, 2, 512)[0])
def test_iaaft_keeps_marginal(): x = rng.standard_normal(256); assert np.allclose(np.sort(su.iaaft(x, rng)[0]), np.sort(x))
def test_tensor_shape(): Q = te.tensor(rng.standard_normal(600), 3, [.5, 1.], [1, 2], [1, 2]); assert Q.shape == (2, 2, 2, 6, 6) and np.allclose(Q.sum((-1, -2)), 1)
def test_fractional_solver():
    from math import gamma
    for q in (.8, .95, 1.):
        n = 1000; h = 1e-3; X = np.empty((n + 1, 3)); S.L.sim_frac(2, np.zeros(3), q, np.ones(3), h, n, X); ml = sum((-1.) ** k / gamma(q * k + 1) for k in range(60)); assert abs(X[-1, 0] - ml) < 1e-4
def test_levelling_keeps_ties_random():
    x = np.tile([0, 1, 2, 1.], 1000) + 0.; x[-1] = 2; s = mo.encode(su.level(x, rng.random(4000)), 3); assert ir.node(np.bincount(s, minlength=6) / len(s), 3) < 5e-3
    y = np.cumsum(rng.standard_normal(100)); z = su.level(y, np.zeros(100)); assert np.isclose(z[0], z[-1])
def test_levelling_exact_sum_equals_covariance_matrix():
    """The rewritten double sum equals the direct arcsine sum of the full covariance matrix."""
    from experiments import e14_levelling_limits as e
    n, H = 200, .9; s = np.arange(n); r = e.cov(s[:, None] - s, H); P = np.eye(n) - 1 / n; Z = P @ r @ P; q = Z / np.sqrt(np.outer(np.diag(Z), np.diag(Z))); assert abs(2 / np.pi * np.arcsin(np.clip(q, -1, 1)).mean() / e.variance(n, H, 1) - 1) < 1e-9
def test_levelling_quadrature_matches_direct_sum():
    from experiments import e14_levelling_limits as e
    n, H = 6000, .9; t = np.arange(n, dtype=float); d = 2 / np.pi / n ** 2 * sum(e.pair(np.full(n, s), t, n, H, 1).sum() for s in t); assert abs(e.variance(n, H, 1) / d - 1) < 2e-3
def test_divergence_bound_by_squared_contrast():
    g = np.random.default_rng(5)
    for _ in range(200): A = g.random((6, 6)) ** 4; A /= A.sum(); r = mo.reversal(3); B = A[np.ix_(r, r)].T; assert ir.transition(A, 3) <= .5 * ((A - B) ** 2 / (A + B)).sum() + 1e-12
# --- null families, exact motif covariances, floor, adaptivity
from fracmotif import nulls as NU, gauss as GA
def test_fast_irreversibility_matches_library():
    x = np.cumsum(rng.standard_normal(700)); s = mo.encode(x, 3); assert np.isclose(NU.irreversibility(x)[0], ir.transition(tr.joint(s, 6, [1.], [1])[0, 0], 3)); y = mo.encode(mo.coarse_grain(x, 4), 3); assert np.isclose(NU.irreversibility(x, scale=4)[0], ir.transition(tr.joint(y, 6, [1.], [1])[0, 0], 3))
    z = mo.encode(x, 3, delay=5); assert np.isclose(NU.irreversibility(x, delay=5, lag=5)[0], ir.transition(tr.joint(z, 6, [1.], [5])[0, 0], 3)); assert np.isclose(NU.irreversibility(x)[0], NU.irreversibility(x[::-1])[0])
def test_fast_iaaft():
    x = np.cumsum(rng.standard_normal(1024)); Q = NU.iaaft(x, 4, rng); assert np.allclose(np.sort(Q, 1), np.sort(x)); a = np.abs(np.fft.rfft(x))[1:100]; assert (np.abs(np.abs(np.fft.rfft(Q, axis=1))[:, 1:100] - a).sum(1) / a.sum() < .15).all()
def test_end_matching():
    x = np.cumsum(rng.standard_normal(1024)); a, b = NU.match_ends(x); assert b - a >= 512 and abs(x[a] - x[b - 1]) <= abs(x[0] - x[-1]) + 1e-12
def test_combined_test_is_exact_under_exchangeability():
    p = np.array([NU.combined(rng.standard_normal((40, 3)) ** 2) for _ in range(4000)]); assert abs((p <= .05).mean() - .05) < .015
def test_gaussian_covariance_of_independent_samples():
    g = GA.autocovariances(GA.table_corr(np.r_[1., np.zeros(20)]), 6); S_ = g[:, 0] + 2 * g[:, 1:].sum(1); assert np.allclose(S_ / g[:, 0], [.92, .56, .56, .56, .56, .92]) and np.allclose(g[:, 3:], 0)
def test_gaussian_covariance_tail_and_quadrature():
    H = .85; r = GA.fgn_corr(H); c = GA.covariance(r, np.array([1e6]), 0)[0]; D1 = T.drift_d3(H)[0]; assert np.isclose(c, D1 ** 2 * H * (2 * H - 1) * 1e6 ** (2 * H - 2), rtol=.02); g = GA.autocovariances(r, 6000).sum(0); h = np.arange(6000); assert np.isclose(GA.variance_uniform(r, [6000])[0], (g[0] + 2 * ((1 - h[1:] / 6000) * g[1:]).sum()) / 6000, rtol=1e-6)
def test_asep_stream_is_the_published_one():
    X = NU.asep(.7, 300, 99); o = np.empty(300); S.L.sim_asep(128, 64, .7, 2000, 300, 99, o); assert np.array_equal(X[0], o); assert np.allclose(np.diff(X[0]), np.diff(X[1]) - X[2][1:])
def test_fractional_solver_weights():
    a, b = [NU.fractional_lorenz(.97, [1.2, 1.3, 58.4], .0025, 400, e) for e in (True, False)]; o = np.empty((401, 3)); S.L.sim_frac(0, np.array([10., 60., 8 / 3]), .97, np.array([1.2, 1.3, 58.4]), .0025, 400, o); assert np.allclose(b, o, atol=1e-6) and np.allclose(a, b, atol=1e-4)
def test_worked_example():
    s = mo.encode(np.array([3, 5, 4, 7, 8, 9, 6, 2.]), 3); F = me.endpoint(s, 6, [.5, 1.]); assert np.allclose(F[1] * 6, [2, 1, 1, 1, 0, 1]) and np.isclose(F[0, 5], 1 / 2.70703125)
def test_adaptivity_risk_formula():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments")); import e19_adaptivity as ad
    n = 256; w = K.exponential(1 / 16, n); w /= w.sum(); c = ad.survival("rate", 32., n); C_ = c[np.abs(np.subtract.outer(np.arange(n), np.arange(n)))]; assert np.isclose(ad.risks([w], c, .3)[0], (w ** 2).sum() + .3 * (1 + w @ C_ @ w - 2 * w @ c)); u = ad.wiener(c, .3); assert np.isclose(u.sum(), 1) and ad.risks([u], c, .3)[0] <= ad.risks([w], c, .3)[0]
def test_mirror_image_of_increments():
    """On increments, reversal reads backwards with changed sign: the value is unchanged under y -> -y reversed, and a skewed reversible signal shows no arrow."""
    from fracmotif import nulls as NU
    y = rng.exponential(1., 3000) - 1; assert np.isclose(NU.irreversibility(y, increments=True)[0], NU.irreversibility(-y[::-1], increments=True)[0])
    z = np.zeros(200000); e = rng.standard_normal(200000)
    for i in range(1, len(z)): z[i] = .8 * z[i - 1] + .6 * e[i]
    d = np.diff(np.exp(z / 2)); assert NU.irreversibility(d, increments=True)[0] < 3e-4 and NU.irreversibility(d)[0] > 1e-3
def test_random_sign_copies_keep_the_step_sizes():
    from experiments.e29_nongaussian_reversible import sign_surrogates
    x = np.cumsum(rng.standard_normal(200)); Q = sign_surrogates(x, 50, np.random.default_rng(3)); assert np.allclose(Q[:, 0], Q[:, -1])
    y = np.diff(Q, axis=1); q = y - y[:, :1]; r = np.abs(np.diff(x)); s = np.random.default_rng(3).choice([-1., 1.], (50, 199)) * r; assert np.allclose(q, s - s[:, :1])
def test_contrast_variance_under_stochastic_volatility():
    """n Var of the mean sign of centred steps exp(s h) e: 1 - (4/pi) exp(s^2) + (2/pi) exp(3 s^2)."""
    g = np.random.default_rng(5); s = .4; n = 1000; Y = np.exp(s * g.standard_normal((6000, n))) * g.standard_normal((6000, n)); v = n * np.sign(Y - Y.mean(1, keepdims=True)).mean(1).var(); assert abs(v / (1 - 4 / np.pi * np.exp(s * s) + 2 / np.pi * np.exp(3 * s * s)) - 1) < .08
def test_growth_of_a_perturbation():
    """The reference path equals the solver output, and at order one the separation equals that of two separate runs."""
    from fracmotif import nulls as NU
    x0 = [1.2, 1.3, 58.4]; X, D = NU.fractional_lorenz_growth(1., x0, .0025, 600, [0], 400, 1e-4); a = NU.fractional_lorenz(1., x0, .0025, 600); b = NU.fractional_lorenz(1., [1.2 + 1e-4, 1.3, 58.4], .0025, 600)
    assert np.allclose(X, a, atol=1e-8) and np.allclose(D[0], np.linalg.norm(b - a, axis=1)[:401], rtol=.05)
def test_zero_one_statistic():
    from experiments.e31_fractional_regimes import zero_one
    r = [4., 3.55]; k = []
    for v in r:
        x = np.empty(3000); x[0] = .3
        for i in range(1, 3000): x[i] = v * x[i - 1] * (1 - x[i - 1])
        k.append(zero_one(x[1000:], np.random.default_rng(1)))
    assert k[0] > .9 and abs(k[1]) < .2
def test_increments_are_taken_before_block_averaging():
    """The increment branch at scale s reads the path at every s-th sample; the differences of block averages are another series."""
    from fracmotif import nulls as NU
    x = np.cumsum(rng.standard_normal(4097)); y = np.diff(x); s = 4; a = NU.irreversibility(y, scale=s, increments=True)[0]
    assert np.isclose(a, NU.irreversibility(np.diff(x[::s]), increments=True)[0]) and not np.isclose(a, NU.irreversibility(np.diff(x[:4096].reshape(-1, s).mean(1)), increments=True)[0])
