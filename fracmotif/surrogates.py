"""Surrogate controls."""
import numpy as np

def shuffle(x, rng): return rng.permutation(x)

def phase_randomized(x, rng):
    X = np.fft.rfft(x); ph = rng.uniform(0, 2 * np.pi, len(X)); ph[0] = 0
    if len(x) % 2 == 0: ph[-1] = 0
    return np.fft.irfft(np.abs(X) * np.exp(1j * ph), len(x))

def iaaft(X, rng, iters=20):
    """Iterative amplitude-adjusted surrogates of the rows of X; keeps the marginal exactly, the spectrum closely."""
    X = np.atleast_2d(X); S = np.sort(X, 1); amp = np.abs(np.fft.rfft(X, axis=1)); Y = rng.permuted(X, axis=1)
    for _ in range(iters):
        Z = np.fft.rfft(Y, axis=1); a = np.abs(Z); a[a == 0] = 1; Y = np.fft.irfft(amp * Z / a, X.shape[1], axis=1)
        np.put_along_axis(Y, np.argsort(Y, 1), S, 1)
    return Y

def level(x, u):
    """Subtract the end-to-end line. Tied samples first receive a dither of one quantum, which keeps every
    strict order, so that the line cannot sort equal amplitudes."""
    x = np.asarray(x, float); q = np.unique(x)
    if len(q) < len(x) and len(q) > 1: x = x + np.diff(q).min() * (np.asarray(u) - .5)
    return x - np.linspace(0, 1, len(x)) * (x[-1] - x[0])
