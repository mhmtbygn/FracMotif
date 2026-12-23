"""FracMotif: fractional-order symbolic motif dynamics."""
from . import kernels, motifs, memory, transitions, returns, entropy, irreversibility, graphs, tensor, surrogates, complexity, theory
ALPHAS = [round(0.05 * i, 2) for i in range(1, 21)]
LAGS = [1, 2, 4, 8, 16, 32, 64, 128]
SCALES = [1, 2, 4, 8, 16]
