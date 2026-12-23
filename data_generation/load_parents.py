"""Convert the parent series of the dataset archive (parents/S01.mat ... S15.mat) to results/parents.npy.

python data_generation/load_parents.py path/to/FracMotif_15K/parents
"""
import sys, pathlib; import numpy as np; from scipy.io import loadmat
if __name__ == "__main__":
    d = pathlib.Path(sys.argv[1]); o = pathlib.Path(__file__).resolve().parents[1] / "results"; o.mkdir(exist_ok=True)
    X = np.stack([loadmat(d / f"S{s:02d}.mat")["X"] for s in range(1, 16)]).astype(np.float32); np.save(o / "parents.npy", X); print(X.shape)
