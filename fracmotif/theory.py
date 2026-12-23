"""Closed forms and exact finite-n variances."""
import numpy as np
from math import gamma, pi, sqrt, asin, log
from scipy.special import beta as Beta, gammaln
from .kernels import fractional, mass

def autocorr(w):
    """r_n(h) = sum_i w(i) w(i+h)."""
    n = len(w); m = 1 << int(np.ceil(np.log2(2 * n))); W = np.fft.rfft(w, m)
    return np.fft.irfft(np.abs(W) ** 2, m)[:n]

def var_exact(alpha, gam, n):
    """Exact Var F^(alpha)(n) for autocovariances gam[0..n-1]."""
    r = autocorr(fractional(alpha, n)); return (gam[0] * r[0] + 2 * np.dot(gam[1:n], r[1:n])) / mass(alpha, n) ** 2

def exponent(alpha, theta): return min(2 * alpha, 1 - theta)
def theta_from_beta(beta): return max(0.0, 1 - beta)

def r_inf(alpha, h):
    """Limit of r_n(h), alpha < 1/2."""
    h = np.asarray(h, float)
    return np.exp(gammaln(1 - 2 * alpha) + gammaln(h + alpha) - gammaln(alpha) - gammaln(1 - alpha) - gammaln(h + 1 - alpha))

def asymptotic(alpha, beta, C, gam, n):
    """Leading term of the variance for gam(h) ~ C h^-beta; gam is needed for the subcritical branch and for the long-run variance."""
    n = float(n); ac = min(beta, 1) / 2; g1 = gamma(alpha + 1) ** 2
    if alpha < ac - 1e-12:
        h = np.arange(len(gam)); r = r_inf(alpha, h); K = gam[0] * r[0] + 2 * np.dot(gam[1:], r[1:])
        if beta < np.inf:  # tail of the convergent series
            H = len(gam) - 0.5; ca = gamma(1 - 2 * alpha) / (gamma(alpha) * gamma(1 - alpha)); K += 2 * C * ca * H ** (2 * alpha - beta) / (beta - 2 * alpha)
        return K * g1 * n ** (-2 * alpha)
    crit = abs(alpha - ac) <= 1e-12
    if beta < 1:
        if crit: return 2 * C * gamma(1 - 2 * alpha) / (gamma(alpha) * gamma(1 - alpha)) * g1 * log(n) * n ** (-beta)
        return 2 * C * alpha ** 2 * Beta(alpha, 1 - beta) / (2 * alpha - beta) * n ** (-beta)
    if beta == 1: return C / 4 * log(n) ** 2 / n if crit else 2 * C * alpha ** 2 / (2 * alpha - 1) * log(n) / n
    S = gam[0] + 2 * gam[1:].sum() + (2 * C * (len(gam) - 0.5) ** (1 - beta) / (beta - 1) if beta < np.inf else 0)
    return S / 4 * log(n) / n if crit else S * alpha ** 2 / (2 * alpha - 1) / n

def fgn_cov(H, n):
    k = np.arange(n, dtype=float); return 0.5 * (np.abs(k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H))

def arfima_cov(d, n):
    h = np.arange(n, dtype=float); g = np.empty(n); g[0] = gamma(1 - 2 * d) / gamma(1 - d) ** 2
    r = np.ones(n); r[1:] = np.cumprod((h[1:] - 1 + d) / (h[1:] - d)); return g[0] * r

def drift_d3(H):
    """Drift derivatives D1 of the d = 3 pattern probabilities of fBm, code order 012,021,102,120,201,210."""
    c = 1 / sqrt(2 * pi); a = c * (2.0 ** (-H) - 0.5); return np.array([c, a, a, -a, -a, -c])

def turning_probability(H):
    """P(peak or valley) of three successive fBm samples."""
    return 0.5 - asin(2 ** (2 * H - 1) - 1) / pi

def turning_D2(H):
    """Second drift derivative of the peak probability of fBm."""
    r = 2 ** (2 * H - 1) - 1; return -sqrt((1 - r) / (1 + r)) / pi

def hurst_from_turning(c):
    """Plug-in inversion of turning_probability."""
    c = np.clip(np.asarray(c, float), 1e-6, 2 / 3 - 1e-6); return 0.5 * (1 + np.log2(1 + np.cos(pi * c)))

def iid_joint(d, delay=1):
    """Exact pattern probabilities at lags delay..(d-1)delay for an i.i.d. continuous source.
    Returns J[j-1] = P(M_t = a, M_{t+j delay} = b), by enumeration of (d+j)! orders."""
    import itertools, math
    M = math.factorial(d); idx = {p: i for i, p in enumerate(itertools.permutations(range(d)))}; out = []
    def code(v):
        o = sorted(v); return idx[tuple(o.index(z) for z in v)]
    for j in range(1, d):
        J = np.zeros((M, M)); q = 0
        for p in itertools.permutations(range(d + j)): J[code(p[:d]), code(p[j:])] += 1; q += 1
        out.append(J / q)
    return np.array(out)
