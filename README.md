# FracMotif

Ordinal motifs counted with a fractional memory: memory transfer, entropy, irreversibility and levelling, with the FracMotif-15K synthetic benchmark.

Repository: https://github.com/mhmtbygn/FracMotif

## Install
```
pip install -r requirements.txt      # a C compiler (gcc) is needed; the libraries are built on first import
python -m pytest -q tests
```

## Use
```python
import numpy as np, fracmotif as fm
from fracmotif import motifs, memory, transitions, entropy, irreversibility
x = np.cumsum(np.random.default_rng(0).standard_normal(4096))
s = motifs.encode(x, d=3, seed=0)
F = memory.endpoint(s, 6, [0.6, 1.0])              # motif memory at the last sample
A = transitions.joint(s, 6, [0.6, 1.0], [1, 4])    # orders x lags x 6 x 6
print(entropy.shannon(F), irreversibility.transition(A, 3))
```

## Reproduce the study
Run from the repository root, in this order. Every script writes CSV files to `results/`; figures and tables are read from them.
```
python experiments/e01_theory.py            # kernel accuracy, (alpha, beta) law
python experiments/e02_motif_memory.py      # overlap, memory transfer, bias and floor, stability
python experiments/e03_benchmark.py         # FracMotif-15K and all statistics
python experiments/e04_exponents.py         # variance exponents on the benchmark
python experiments/e05_surrogates.py        # irreversibility and its controls
python experiments/e06_logistic.py          # logistic-map atlas
python experiments/e07_kernels_tracking.py  # control kernels
python experiments/e08_scaling.py           # length, ties, solver, runtime
python experiments/e09_identification.py    # parameter identification, ablation, associations
python experiments/e11_drift_scale.py       # surrogate tests across scales and after levelling
python experiments/e12_hurst.py             # training-free Hurst estimation
python experiments/e13_duplicates.py          # identical noise-free orbits and their effect
python experiments/e14_levelling_limits.py     # exact variance after levelling, limit laws
python experiments/e15_contrasts.py            # levelling for every pair of mirror motifs
python experiments/e16_noise_types.py          # coloured and impulsive noise, increasing maps
python experiments/e17_null_families.py run     # nine treatments before the irreversibility test (repeat until 'complete'), then: table, check
python experiments/e18_exponents_by_class.py benchmark ; python experiments/e18_exponents_by_class.py long
python experiments/e19_adaptivity.py exact      # fixed kernels under changing laws, then: sim 0, sim 1, sim 2, table
python experiments/e20_asep_seam.py             # observables of the exclusion process
python experiments/e21_levelling_robustness.py trend 0   # noise and trends, then: trend 1, alpha, table, joint 0, joint 1, jointtable
python experiments/e22_operational_floor.py table        # test without surrogates, then: evaluate
python experiments/e23_heldout_values.py 0      # unseen parameter values, then: 2, table
python experiments/e24_fractional_lorenz.py solver 0     # step halving (0, 2, 4, 6, 8), then: foci 0, foci 1, foci 2, table
python experiments/e27_persistent_arrow.py skewed && python experiments/e27_persistent_arrow.py power 0 && python experiments/e27_persistent_arrow.py power 1 && python experiments/e27_persistent_arrow.py table   # skewed reversible signals; power on persistent irreversible records
python experiments/e28_rank_of_1032.py          # drift derivative of the motif 1032 after averaging
python experiments/e25_worked_example.py        # eight-value example and one path before and after levelling
python figures/fig_adaptive.py
python experiments/e29_nongaussian_reversible.py run 0 1        # fourteen reversible models outside the Gaussian class (K M: part K of M), then: length 0 1, signs, law, table
python experiments/e30_surrogate_settings.py count 0 1           # 39, 99, 199 and 999 surrogates, then: settings, table
python experiments/e31_fractional_regimes.py growth 0 1          # dynamical regime of the fractional Lorenz system, then: long 0 1, table
python experiments/e32_identification_units.py extended          # intervals over distinct orbits and over parameter values, then: run 0 ... run 8, features, table
python experiments/e33_market_index.py                           # daily index records (needs the package arch)
python figures/fig_theory.py && python figures/fig_results.py && python figures/fig_explain.py && python figures/fig_violin.py && python figures/fig_nulls.py nulls power && python figures/fig_calibration.py
```

## Layout
`fracmotif/` operators and closed forms; `data_generation/` the 15 systems; `baselines/` established statistics; `experiments/`, `statistics_tools/`, `figures/`; `matlab/` main operators; `csrc/` C sources; `configs/benchmark.json` the parameter grid; `tests/` unit tests.

The dataset archive holds the 3,000 noise-free parent series as `parents.npy` (float32, 15 systems x 10 parameter values x 20 realizations x 4,096 samples). Copy the file to `results/parents.npy`, which the later experiments read. A copy in MATLAB format can be converted with `python data_generation/load_parents.py path/to/parents`. Regenerated chaotic trajectories can differ in single samples between processors, because the C code is compiled with fast floating-point options; the stored parents are the reference.

Check of the stored parents: the metadata file holds a SHA-256 checksum for each series.
```python
import numpy as np, pandas as pd, hashlib
X = np.load("results/parents.npy").reshape(-1, 4096); m = pd.read_csv("results/FracMotif15K_metadata.csv", low_memory=False)
m = m[m.noise_level == "noise-free"].reset_index(drop=True)
print(all(hashlib.sha256(x.tobytes()).hexdigest() == h for x, h in zip(X, m.sha256_float32)))
```

## Joint test: order of operations
The levelled record and its surrogates are read in two branches, as paths and as first differences. Block averaging over 1, 4 and 16 samples is applied to each branch separately, so the differences are taken before the averaging. The two operations do not commute, and a unit test fixes this order.

## Scope of the surrogate test
The null hypothesis of the amplitude-adjusted surrogates is a stationary linear Gaussian process seen through a monotonic function. It is narrower than time reversibility. Reversible records with strongly changing volatility are rejected more often than the nominal level (`e29`). For such records use the test on increments and the random-sign copies `sign_surrogates` as well.

## Features of the regressor
`e23` and `e32` use 193 values per series: motif probabilities, motif entropies, transition entropies, traces, irreversibilities and return weights at the orders 0.25, 0.5, 0.75 and 1, and nine graph statistics at order one and lag one. The array `gap` holds the spectral gap at all orders; it is stored and is not used by the regressor.

## Licence
MIT, see `LICENSE`.
