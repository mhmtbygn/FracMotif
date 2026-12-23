"""Established statistics computed on the same realisations."""
import ctypes as C, pathlib, subprocess, math
import numpy as np
from fracmotif import motifs, entropy as en
H_ = pathlib.Path(__file__).resolve().parent; so = H_ / "libbase.so"
if not so.exists(): subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(so), str(H_.parent / "csrc/base.c"), "-lm"])
L = C.CDLL(str(so)); D = np.ctypeslib.ndpointer(np.float64, flags="C"); I = np.ctypeslib.ndpointer(np.int32, flags="C")
L.bl_sampen.argtypes = [D, C.c_long, C.c_int, C.c_double]; L.bl_sampen.restype = C.c_double
L.bl_rqa.argtypes = [D, C.c_long, C.c_int, C.c_double, D]; L.bl_vis.argtypes = [D, C.c_long, I, I, I, I]

def sample_entropy(x, m=2, r=.2): return L.bl_sampen(np.ascontiguousarray(x), len(x), m, r * x.std())
def multiscale_entropy(x, scales=(2, 4, 8, 16)):
    s = x.std(); return [L.bl_sampen(np.ascontiguousarray(motifs.coarse_grain(x, k)), len(x) // k, 2, .2 * s) for k in scales]
def weighted_pe(x, d=5):
    s = motifs.encode(x, d); v = np.lib.stride_tricks.sliding_window_view(x, d).var(1); p = np.bincount(s, v, math.factorial(d)); return en.normalized(p / p.sum())
def permutation_entropy(x, d=5):
    p = np.bincount(motifs.encode(x, d), minlength=math.factorial(d)); return en.normalized(p / p.sum())
def higuchi(x, kmax=16):
    N = len(x); ks = np.unique(np.round(2 ** np.arange(0, math.log2(kmax) + .01, .5)).astype(int)); Lk = []
    for k in ks:
        q = [np.abs(np.diff(x[m::k])).sum() * (N - 1) / (((N - m - 1) // k) * k) / k for m in range(k)]; Lk.append(np.mean(q))
    return -np.polyfit(np.log(ks), np.log(np.maximum(Lk, 1e-300)), 1)[0]
def katz(x):
    l = np.abs(np.diff(x)); n = len(l); d = np.abs(x - x[0]).max(); return math.log(n) / (math.log(n) + math.log(d / l.sum())) if d > 0 else 1.
def rescaled_range(x):
    ns = 2 ** np.arange(4, 11); o = []
    for n in ns:
        y = x[:len(x) // n * n].reshape(-1, n); z = np.cumsum(y - y.mean(1, keepdims=True), 1); s = y.std(1); k = s > 0; o.append(np.mean((np.ptp(z, axis=1)[k] / s[k])) if k.any() else 1)
    return np.polyfit(np.log(ns), np.log(o), 1)[0]
_det = {}
def _fluct(x, scales):
    z = np.cumsum(x - x.mean()); out = []
    for n in scales:
        if n not in _det:
            t = np.arange(n) - (n - 1) / 2; _det[n] = np.stack([np.ones(n) / math.sqrt(n), t / math.sqrt((t * t).sum())])
        B = _det[n]; y = z[:len(z) // n * n].reshape(-1, n); r = y - (y @ B.T) @ B; out.append((r * r).mean(1))
    return out
SC = np.unique(np.round(2 ** np.arange(4, 10.01, .5)).astype(int))
def dfa(x):
    f = [max(v.mean(), 1e-300) for v in _fluct(x, SC)]; return np.polyfit(np.log(SC), np.log(f), 1)[0] / 2
def mfdfa_width(x, qs=(-4, -2, 2, 4)):
    f = _fluct(x, SC); h = [np.polyfit(np.log(SC), [np.log(np.mean(np.maximum(v, 1e-300) ** (q / 2))) / q for v in f], 1)[0] for q in qs]; return max(h) - min(h)
def rqa(x, delay=1):
    o = np.empty(4); L.bl_rqa(np.ascontiguousarray(x), len(x), delay, .2 * x.std(), o); return o.tolist()
def visibility(x):
    n = len(x); a = [np.empty(n, np.int32) for _ in range(4)]; L.bl_vis(np.ascontiguousarray(x), n, *a)
    f = lambda k: (lambda p: en.shannon(p / p.sum()))(np.bincount(k)); K = max(a[2].max(), a[3].max()) + 1
    pi, po = np.bincount(a[2], minlength=K) / n, np.bincount(a[3], minlength=K) / n; m = (pi + po) / 2
    return a[0].mean(), f(a[0]), a[1].mean(), f(a[1]), float(en.shannon(m) - (en.shannon(pi) + en.shannon(po)) / 2)
def spectrum(x):
    P = np.abs(np.fft.rfft(x - x.mean())) ** 2; P = P[1:]; f = np.arange(1, len(P) + 1) / len(x); p = P / P.sum(); m = int(len(x) ** .65); lf = np.log(f[:m]); lp = np.log(np.maximum(P[:m], 1e-300))
    q = P[:m]; g = np.linspace(-.99, 1.99, 299); lam = np.log(f[:m]); R = [math.log(max(np.mean(q * np.exp(2 * d * lam)), 1e-300)) - 2 * d * lam.mean() for d in g]
    k = np.arange(1, m + 1); gph = np.polyfit(-2 * np.log(2 * np.sin(np.pi * f[:m])), lp, 1)[0]
    return en.normalized(p), -np.polyfit(lf, lp, 1)[0], gph, g[int(np.argmin(R))]
def acf_decay(x):
    z = x - x.mean(); n = len(z); f = np.fft.rfft(z, 2 * n); a = np.fft.irfft(np.abs(f) ** 2)[:n]; a = a / a[0]; k = np.nonzero(a < 1 / math.e)[0]; return math.log(k[0] if len(k) else n)
NAMES = ["classical motif: monotone share", "classical motif: turning share", "ordinal transition entropy", "permutation entropy", "weighted permutation entropy", "sample entropy", "multiscale entropy s2", "multiscale entropy s4", "multiscale entropy s8", "multiscale entropy s16",
         "Higuchi dimension", "Katz dimension", "R/S Hurst exponent", "DFA exponent", "MF-DFA width", "RQA recurrence rate", "RQA determinism", "RQA mean diagonal", "RQA diagonal entropy", "visibility mean degree", "visibility degree entropy",
         "horizontal visibility mean degree", "horizontal visibility degree entropy", "horizontal visibility irreversibility", "spectral entropy", "spectral slope", "GPH d", "local Whittle d", "autocorrelation decay"]
def all_baselines(x):
    from fracmotif import transitions as tr
    s = motifs.encode(x, 3); p = np.bincount(s, minlength=6) / len(s); A = tr.joint(s, 6, [1.0], [1])[0, 0]
    return np.array([p[0] + p[5], 1 - p[0] - p[5], en.transition_entropy(A), permutation_entropy(x), weighted_pe(x), sample_entropy(x), *multiscale_entropy(x), higuchi(x), katz(x), rescaled_range(x), dfa(x), mfdfa_width(x), *rqa(x), *visibility(x), *spectrum(x), acf_decay(x)])
