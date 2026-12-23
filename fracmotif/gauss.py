"""Exact covariance of the d = 3 motif indicators of a Gaussian signal.

Every motif of length three is the positive quadrant of two linear forms of two successive increments. The probability that motif a occurs at t and
motif b at t + h is therefore an orthant probability of four Gaussian variables. Its excess over p_a p_b is the integral, over a common factor t of
the cross correlations, of the derivative formula of Plackett, in which only orthants of two variables remain; these are arcsines."""
import numpy as np
FORMS = np.array([[[1, 0], [0, 1]], [[0, -1], [1, 1]], [[-1, 0], [1, 1]], [[1, 0], [-1, -1]], [[0, 1], [-1, -1]], [[-1, 0], [0, -1]]], float)   # 012,021,102,120,201,210

def excess(u, v, C, q=24):
    """P(all four > 0) - P(a, b > 0) P(c, d > 0) for corr(a,b) = u, corr(c,d) = v and cross correlations C[..., 2, 2]."""
    x, w = np.polynomial.legendre.leggauss(q); th = (x + 1) * np.pi / 4; w = w * np.pi / 4; out = 0.
    C = np.asarray(C, float)
    for a, b in zip(th, w):
        t = np.sin(a); R = C * t; tot = 0.
        for i in (0, 1):
            for j in (0, 1):
                s = R[..., i, j]; e = np.maximum(1 - s * s, 1e-300); bi, dj = 1 - i, 1 - j                      # condition on form i of a and form j of b
                rba, rbc, rda, rdc = u, R[..., bi, j], R[..., i, dj], v; rbd = R[..., bi, dj]
                num = rbd - (rba * rda - s * (rba * rdc + rbc * rda) + rbc * rdc) / e
                vb = 1 - (rba * rba - 2 * s * rba * rbc + rbc * rbc) / e; vd = 1 - (rda * rda - 2 * s * rda * rdc + rdc * rdc) / e
                k = np.clip(num / np.sqrt(np.maximum(vb * vd, 1e-300)), -1, 1); tot = tot + C[..., i, j] / np.sqrt(e) * (.25 + np.arcsin(k) / (2 * np.pi))
        out = out + b * np.cos(a) * tot
    return out / (2 * np.pi)

def probabilities(rho1):
    """Motif probabilities for increments with lag-one correlation rho1."""
    S = np.array([[1, rho1], [rho1, 1]]); G = np.einsum("mia,ab,mjb->mij", FORMS, S, FORMS); return .25 + np.arcsin(G[:, 0, 1] / np.sqrt(G[:, 0, 0] * G[:, 1, 1])) / (2 * np.pi)

def covariance(r, h, a, b=None, q=24):
    """Covariance of I_a(t) and I_b(t + h), h >= 1, for increments with correlation function r (a callable of real lags)."""
    b = a if b is None else b; h = np.asarray(h, float); S = np.array([[1, r(np.array(1.))], [r(np.array(1.)), 1]], float); A, B = FORMS[a], FORMS[b]
    X = np.stack([np.stack([r(h), r(h + 1)], -1), np.stack([r(np.abs(h - 1)), r(h)], -1)], -2)
    GA, GB = A @ S @ A.T, B @ S @ B.T; C = np.einsum("ia,...ab,jb->...ij", A, X, B) / np.sqrt(np.diag(GA))[:, None] / np.sqrt(np.diag(GB))[None]
    return excess(GA[0, 1] / np.sqrt(GA[0, 0] * GA[1, 1]), GB[0, 1] / np.sqrt(GB[0, 0] * GB[1, 1]), np.clip(C, -1, 1), q)

def autocovariances(r, n):
    """gam[m, h] for the six motifs and h = 0..n-1; the first lags, where windows overlap, take more nodes."""
    p = probabilities(float(r(np.array(1.)))); g = np.empty((6, n)); g[:, 0] = p * (1 - p); k = min(n - 1, 3); far = np.arange(k + 1, n)
    for m in range(3):
        g[m, 1:k + 1] = covariance(r, np.arange(1, k + 1), m, q=200)
        for z in np.array_split(far, max(1, len(far) // 65536)): 
            if len(z): g[m, z] = covariance(r, z, m, q=16)
    g[[5, 4, 3], 1:] = g[[0, 1, 2], 1:]; return g                                      # sign symmetry of a centred Gaussian law: 012-210, 021-201, 102-120

def fgn_corr(H):
    def r(h):
        h = np.abs(np.asarray(h, float)); x = np.maximum(h, 1)
        return np.where(h > 3e4, H * (2 * H - 1) * x ** (2 * H - 2), .5 * ((h + 1) ** (2 * H) - 2 * h ** (2 * H) + np.abs(h - 1) ** (2 * H)))
    return r
def table_corr(c):
    """Correlation function of the increments of a stationary signal with covariance table c."""
    v = 2 * (c[0] - c[1])
    def r(h): h = np.abs(np.rint(h)).astype(int); return (2 * c[h] - c[h + 1] - c[np.abs(h - 1)]) / v
    return r

def variance_uniform(r, ns, K=4096):
    """Exact variance of the plain frequency (alpha = 1), summed over the six motifs, for record lengths far beyond simulation. Lags up to K are summed; longer ones are integrated on geometric panels."""
    g = autocovariances(r, K).sum(0); h = np.arange(K); out = []
    for n in ns:
        if n <= K: out.append((g[0] + 2 * ((1 - h[1:n] / n) * g[1:n]).sum()) / n); continue
        e = np.geomspace(K - .5, n - .5, max(8, int(6 * np.log2(n / K)) + 2)); x, w = np.polynomial.legendre.leggauss(8); lo, hi = e[:-1, None], e[1:, None]; X = ((lo + hi) / 2 + (hi - lo) / 2 * x).ravel(); W = ((hi - lo) / 2 * w).ravel()
        c = 2 * sum(covariance(r, X, m, q=16) for m in range(3)); out.append((g[0] + 2 * ((1 - h[1:] / n) * g[1:]).sum() + 2 * (W * (1 - X / n) * c).sum()) / n)
    return np.array(out)
