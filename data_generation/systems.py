"""FracMotif-15K: 15 systems x 10 configurations x 20 realisations x 5 noise conditions."""
import ctypes as C, pathlib, subprocess, math
import numpy as np
from . import gaussian as G
H_ = pathlib.Path(__file__).resolve().parent; so = H_ / "libsim.so"
if not so.exists(): subprocess.check_call(["gcc", "-O3", "-march=native", "-ffast-math", "-fno-finite-math-only", "-shared", "-fPIC", "-o", str(so), str(H_.parent / "csrc/sim.c"), "-lm"])
L = C.CDLL(str(so)); D = np.ctypeslib.ndpointer(np.float64, flags="C"); d, l, i, u = C.c_double, C.c_long, C.c_int, C.c_uint64
for f, a in dict(sim_logistic=[d, d, l, l, D], sim_tent=[d, d, l, l, D], sim_henon=[d, d, d, d, l, l, D], sim_flow=[i, D, D, d, l, l, l, D], sim_mg=[d, d, d, d, i, l, l, l, u, D]).items():
    getattr(L, f).argtypes = a; getattr(L, f).restype = d
L.sim_frac.argtypes = [i, D, d, D, d, l, D]; L.sim_ising.argtypes = [i, d, l, l, u, D]; L.sim_asep.argtypes = [i, i, d, l, l, u, D]
N0 = 4096; SEED = 2026; SNR = [None, 30.0, 20.0, 10.0, 0.0]; NOISE = ["noise-free", "low", "moderate", "high", "severe"]

def logistic_path(r, x0, n, burn=1000):
    o = np.empty(n); L.sim_logistic(r, x0, burn, n, o); return o

SYSTEMS = [
 ("S01", "White Gaussian noise", "sigma", [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]),
 ("S02", "Power-law (pink) noise", "b", [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]),
 ("S03", "Fractional Gaussian noise", "H", [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]),
 ("S04", "Fractional Brownian motion", "H", [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]),
 ("S05", "ARFIMA(0,d,0)", "d", [-0.45, -0.35, -0.25, -0.15, -0.05, 0.05, 0.15, 0.25, 0.35, 0.45]),
 ("S06", "Logistic map", "r", [3.5, 3.55, 3.5699456718709449, 3.6, 3.7, 3.8, 3.83, 3.9, 3.95, 4.0]),
 ("S07", "Henon map", "a", [1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.38, 1.4]),
 ("S08", "Tent map", "mu", [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 1.9999]),
 ("S09", "Lorenz system", "rho", [28.0, 35.0, 45.0, 60.0, 90.0, 100.5, 126.0, 150.0, 180.0, 220.0]),
 ("S10", "Rossler system", "c", [2.5, 3.5, 4.0, 4.5, 5.0, 5.7, 7.0, 9.0, 13.0, 18.0]),
 ("S11", "Mackey-Glass system", "tau_d", [8.0, 11.0, 14.0, 17.0, 20.0, 23.0, 30.0, 40.0, 60.0, 100.0]),
 ("S12", "Fractional Lorenz system", "q", [0.955, 0.96, 0.965, 0.97, 0.975, 0.98, 0.985, 0.99, 0.995, 1.0]),
 ("S13", "Ornstein-Uhlenbeck process", "theta", [0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 2.0, 4.0]),
 ("S14", "Kinetic Ising model", "T", [2.0, 2.1, 2.2, 2.269, 2.35, 2.5, 2.75, 3.0, 3.5, 4.5]),
 ("S15", "ASEP on a ring", "p", [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0])]
CONST = dict(S07="b=0.3", S09="sigma=10, beta=8/3", S10="a=b=0.2", S11="beta=0.2, gamma=0.1, n=10", S12="sigma=10, rho=60, beta=8/3", S14="32x32 lattice, Glauber", S15="128 sites, 64 particles, observable sum(i n_i)/128")
META = dict(S06=(0, 1, 100000), S07=(0, 1, 10000), S08=(0, 1, 10000), S09=(0.0025, 0.05, 2000), S10=(0.01, 0.2, 2000), S11=(None, 1.0, 5000), S12=(0.0025, 0.025, 1000), S14=(0, 1, 5000), S15=(0, 1, 2000))
_emb = {}

def _gauss(key, cov, n, rng):
    if key not in _emb: _emb[key] = G.embed(cov())
    return G.sample(_emb[key], n, 1, rng)[0]

def rng_of(s, c, r): return np.random.default_rng(np.random.SeedSequence([SEED, s, c, r]))

def generate(s, c, r, N=N0):
    """Noise-free parent series s (0..14), configuration c, realisation r. Returns series, metadata."""
    from fracmotif import theory as T
    sid, name, pn, vals = SYSTEMS[s]; v = vals[c]; g = rng_of(s, c, r); lyap = np.nan; x0 = ""
    if s == 0: x = v * g.standard_normal(N)
    elif s == 1:
        M = 8 * N; f = np.fft.rfftfreq(M); A = np.zeros(len(f)); A[1:] = f[1:] ** (-v / 2)
        x = np.fft.irfft(A * (g.standard_normal(len(f)) + 1j * g.standard_normal(len(f))), M)[:N]; x = x / np.sqrt((A ** 2).sum()) * M / 2
    elif s == 2: x = _gauss((s, c, N), lambda: T.fgn_cov(v, N + 1), N, g)
    elif s == 3: x = np.cumsum(_gauss((s, c, N), lambda: T.fgn_cov(v, N + 1), N, g))
    elif s == 4: x = _gauss((s, c, N), lambda: T.arfima_cov(v, 4 * N + 1), N, g)
    else:
        x = np.empty(N); sd = int(g.integers(1, 2 ** 62)); U = g.random(3)
        if s == 5: x0 = [.05 + .9 * U[0]]; lyap = L.sim_logistic(v, x0[0], 100000, N, x)
        elif s == 6:
            for q in range(1000):
                x0 = [.2 * U[0] - .1, .2 * U[1] - .1]; lyap = L.sim_henon(v, .3, x0[0], x0[1], 10000, N, x)
                if np.isfinite(lyap): break
                U = g.random(3)
        elif s == 7: x0 = [.05 + .9 * U[0]]; lyap = L.sim_tent(v, x0[0], 10000, N, x)
        elif s == 8: x0 = [1 + U[0], 1 + U[1], v - 1 + U[2]]; lyap = L.sim_flow(0, np.array([10, v, 8 / 3]), np.array(x0), .0025, 20, 2000, N, x)
        elif s == 9: x0 = [1 + U[0], 1 + U[1], U[2]]; lyap = L.sim_flow(1, np.array([.2, .2, v]), np.array(x0), .01, 20, 2000, N, x)
        elif s == 10: m = int(20 * v); lyap = L.sim_mg(.2, .1, 10., v, m, 20, 5000, N, sd, x); x0 = "random history"
        elif s == 11:
            B = 1000; n = (B + N) * 10; X = np.empty((n + 1, 3)); x0 = [1 + U[0], 1 + U[1], 58 + U[2]]
            L.sim_frac(0, np.array([10., 60., 8 / 3]), v, np.array(x0), .0025, n, X); x = X[B * 10:n:10, 0].copy()
        elif s == 12:
            ph = math.exp(-v); from scipy.signal import lfilter
            e = g.standard_normal(N) * math.sqrt(1 - ph * ph); e[0] = g.standard_normal(); x = lfilter([1.], [1., -ph], e)
        elif s == 13: L.sim_ising(32, v, 5000, N, sd, x)
        elif s == 14: L.sim_asep(128, 64, v, 2000, N, sd, x)
    dt, samp, burn = META.get(sid, ("", 1, 0)); dt = v / int(20 * v) if s == 10 else dt
    m = dict(system_id=sid, system=name, parameter=pn, value=v, constants=CONST.get(sid, ""), config_id=c, realization_id=r, parent_realization_id=f"{sid}-C{c:02d}-R{r:02d}",
             seed_entropy=f"{SEED}-{s}-{c}-{r}", initial_condition=str(np.round(x0, 12).tolist()) if isinstance(x0, list) else x0 or "stationary draw", integration_step=dt, sampling_interval=samp, burn_in=burn, length=N,
             hurst=v if s in (2, 3) else np.nan, arfima_d=v if s == 4 else np.nan, fractional_order=v if s == 11 else np.nan, lyapunov=lyap)
    return x, m

def add_noise(x, snr, s, c, r, k):
    """Additive white Gaussian noise at a power SNR in dB; level index k = 1..4."""
    if snr is None: return x
    g = np.random.default_rng(np.random.SeedSequence([SEED, s, c, r, 1000 + k])); return x + g.standard_normal(len(x)) * x.std() * 10 ** (-snr / 20)
