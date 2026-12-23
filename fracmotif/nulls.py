"""Null families for the irreversibility test, end-point matching, a combined multi-scale test and the operational floor."""
import ctypes as C, pathlib, subprocess
import numpy as np, scipy.fft as sf
from . import theory as T, surrogates as su
_H = pathlib.Path(__file__).resolve().parent; _so = _H / "libnulls.so"
if not _so.exists(): subprocess.check_call(["gcc", "-O3", "-march=native", "-fno-math-errno", "-fopenmp-simd", "-shared", "-fPIC", "-o", str(_so), str(_H.parent / "csrc" / "nulls.c"), "-lm"])
_L = C.CDLL(str(_so)); _D = np.ctypeslib.ndpointer(np.float64, flags="C")
_L.nl_irrev.argtypes = [_D, C.c_long, C.c_long, C.c_int, C.c_int, C.c_int, C.c_int, C.c_uint64, _D, C.c_void_p]; _L.nl_asep.argtypes = [C.c_int, C.c_int, C.c_double, C.c_long, C.c_long, C.c_uint64, _D]

def irreversibility(X, scale=1, delay=1, lag=1, seed=0, freq=False, increments=False):
    """Lag irreversibility at alpha = 1 of every row, d = 3, in nats; optionally the motif frequencies. If the rows hold the increments of a path,
    time reversal reads them backwards and changes their sign, and the mirror image of a motif follows this rule."""
    X = np.ascontiguousarray(np.atleast_2d(X), np.float64); o = np.empty(len(X)); F = np.empty((len(X), 6))
    _L.nl_irrev(X, X.shape[0], X.shape[1], scale, delay, lag, int(increments), int(seed) & (2 ** 63 - 1), o, F.ctypes.data if freq else None); return (o, F) if freq else o

def asep(p, N, seed, L=128, K=64, burn=2000):
    o = np.empty((N, 6)); _L.nl_asep(L, K, p, burn, N, seed, o); return o.T

_F32 = np.ctypeslib.ndpointer(np.float32, flags="C"); _L.nl_remap.argtypes = [_F32, C.c_long, C.c_long, _F32]; _L.nl_modulus.argtypes = [C.c_void_p, C.c_long, C.c_long, _F32]

def iaaft(x, ns, rng, iters=20):
    """ns amplitude-adjusted surrogates of one record: exact marginal, spectrum matched iteratively (single precision; inner orderings use 20-bit keys, the last ordering is exact)."""
    x = np.asarray(x, float); n = len(x); S = np.sort(x); z = ((x - x.mean()) / (x.std() or 1)).astype(np.float32); Z = np.sort(z); amp = np.abs(sf.rfft(z)).astype(np.float32); Y = rng.permuted(np.repeat(z[None], ns, 0), axis=1)
    for i in range(iters):
        q = np.ascontiguousarray(sf.rfft(Y, axis=1, overwrite_x=True)); _L.nl_modulus(q.ctypes.data, ns, q.shape[1], amp); Y = np.ascontiguousarray(sf.irfft(q, n, axis=1, overwrite_x=True))
        if i < iters - 1: _L.nl_remap(Y, ns, n, Z)
    ix = (np.argsort(Y, 1) + (np.arange(ns) * n)[:, None]).ravel(); O = np.empty(ns * n); O[ix] = np.tile(S, ns); return O.reshape(ns, n)

_FAST = np.array([m for m in (2 ** i * 3 ** j * 5 ** k for i in range(18) for j in range(11) for k in range(8)) if m <= 2 ** 17])
_OK = np.zeros(2 ** 17 + 2, bool); _OK[_FAST] = True

def match_ends(x, frac=.25):
    """Sub-record a..b with the smallest sum of the end-point jump and the slope mismatch of Schreiber and Schmitz; at most frac of the record is dropped at each side."""
    x = np.asarray(x, float); n = len(x); L = int(n * frac); a = np.arange(L); b = np.arange(n - L, n)
    J = (x[a][:, None] - x[b][None]) ** 2 + ((x[a + 1] - x[a])[:, None] - (x[b] - x[b - 1])[None]) ** 2
    ln = b[None] - a[:, None] + 1; J = np.where(_OK[ln], J, np.inf)            # lengths with prime factors up to 5 only
    # among equal values (ties of discrete signals, periodic orbits) the longest sub-record is taken
    i, j = np.nonzero(J <= J.min()); k = np.argmax(b[j] - a[i]); return int(a[i[k]]), int(b[j[k]]) + 1

def break_ties(x, u):
    """Dither of one quantum for discrete signals: strict orders are kept, and a line that is subtracted later cannot sort equal values."""
    q = np.unique(x); return x + np.diff(q).min() * (np.asarray(u) - .5) if 1 < len(q) < len(x) else x

def detrend(x, deg=1, u=None):
    x = np.asarray(x, float) if u is None else break_ties(np.asarray(x, float), u); t = np.linspace(-1, 1, len(x)); return x - np.polynomial.polynomial.polyval(t, np.polynomial.polynomial.polyfit(t, x, deg))

def turning_rate(x, seed=0): F = irreversibility(x, seed=seed, freq=True)[1]; return F[:, 1:5].sum(1)
def hurst(x, seed=0, lo=.01, hi=.99): return np.clip(T.hurst_from_turning(turning_rate(x, seed)), lo, hi)

def fgn(H, n, reps, rng):
    from data_generation import gaussian as G
    return G.sample(G.embed(T.fgn_cov(H, n + 1)), n, reps, rng)
def fbm(H, n, reps, rng): return np.cumsum(fgn(H, n, reps, rng), 1)

def fgn_turning(H):
    """P(peak or valley) of three successive samples of fractional Gaussian noise."""
    c = T.fgn_cov(H, 3); r = (2 * c[1] - c[2] - 1) / (2 - 2 * c[1]); return .5 - np.arcsin(r) / np.pi

def first_zero(x, cap=32):
    """First zero of the autocorrelation, at most cap; the cap is returned when no zero is met before."""
    z = x - x.mean(); n = len(z); a = sf.irfft(np.abs(sf.rfft(z, 2 * n)) ** 2)[:cap + 1]; k = np.nonzero(a <= 0)[0]; return int(k[0]) if len(k) else cap

def pvalue(v): return (1 + (v[1:] >= v[0]).sum(0)) / len(v)
def combined(V):
    """V: (1 + surrogates) x scales, record in row 0. Rank of the maximum of the studentised statistics; mean and standard deviation are taken over all rows, record included, so that the rows stay exchangeable."""
    s = V.std(0); Z = (V - V.mean(0)) / np.where(s > 0, s, 1); return pvalue(Z.max(1))

_L.nl_path.argtypes = [C.c_int, _D, _D, C.c_double, C.c_long, _D]
def parameter_path(kind, par, rng):
    """Series driven by a parameter that changes in time: 'logistic' or 'ar1'."""
    par = np.ascontiguousarray(par, float); o = np.empty(len(par)); _L.nl_path(dict(logistic=0, ar1=1)[kind], par, rng.standard_normal(len(par)), rng.uniform(.1, .9), len(par), o); return o

_L.nl_frac.argtypes = [_D, C.c_double, _D, C.c_double, C.c_long, C.c_int, _D]
def fractional_lorenz(q, x0, h, n, exact=True, p=(10., 60., 8 / 3)):
    X = np.empty((n + 1, 3)); _L.nl_frac(np.array(p, float), q, np.array(x0, float), h, n, int(exact), X); return X

_I64 = np.ctypeslib.ndpointer(np.int64, flags="C"); _L.nl_frac_growth.argtypes = [_D, C.c_double, _D, C.c_double, C.c_long, _I64, C.c_long, C.c_long, C.c_double, _D, _D]
def fractional_lorenz_growth(q, x0, h, n, start, K, delta=1e-7, p=(10., 60., 8 / 3)):
    """Trajectory and distance to a copy that is displaced by delta in x at each step of `start`, followed for K steps with the full memory."""
    s = np.ascontiguousarray(start, np.int64); assert s.max() + K <= n; X = np.empty((n + 1, 3)); D = np.empty((len(s), K + 1)); _L.nl_frac_growth(np.array(p, float), q, np.array(x0, float), h, n, s, len(s), K, delta, X, D); return X, D
