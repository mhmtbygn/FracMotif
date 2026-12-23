"""Multiplicity correction and realisation-wise error summaries."""
import numpy as np
from scipy import stats

def holm(p):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float); o = np.argsort(p); q = np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))); r = np.empty(len(p)); r[o] = np.minimum(q, 1); return r

def score(p, y):
    """Errors of 10 configurations x 20 realisations; the interval resamples realisations."""
    e = p - y; r = np.random.default_rng(0); real = np.tile(np.arange(20), 10)
    per = np.array([(e[real == j] ** 2).mean() for j in range(20)]); b = np.sqrt(per[r.integers(0, 20, (2000, 20))].mean(1))
    return dict(bias=e.mean(), sd=e.std(ddof=1), mae=np.abs(e).mean(), rmse=np.sqrt((e ** 2).mean()), rmse_lo=np.quantile(b, .025), rmse_hi=np.quantile(b, .975), r2=1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(), pearson=stats.pearsonr(p, y)[0], spearman=stats.spearmanr(p, y)[0])

def wilson(k, n, z=1.959963984540054):
    """Wilson interval of a proportion."""
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z / (1 + z * z / n) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return max(c - h, 0.), min(c + h, 1.)
