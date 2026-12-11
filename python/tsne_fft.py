"""FFT-accelerated t-SNE (FIt-SNE algorithm, Linderman et al. 2019, Nat Methods 16:243) through openTSNE.

tsne.v8.py (scanpy) and tsne.v8.R (Seurat) use it from TSNE_FFT_MIN_CELLS cells on, where their Barnes-Hut t-SNE
(sklearn, Rtsne) takes too long. Below that, they run unchanged. tsne.v8.py imports fft_tsne(); tsne.v8.R runs this file
as a script on a float64 matrix file (column-major, as R writes it) and reads the embedding back the same way.

Parameters follow the two Barnes-Hut methods: perplexity, 250 early-exaggeration iterations at exaggeration 12 then 750
more (1,000 in all), momentum 0.5 then 0.8, PCA initialisation scaled to sd 1e-4 (sklearn's default; FIt-SNE's default
when Seurat runs it). Learning rate "auto" = max(n / 12, 200) in both phases (Belkina et al. 2019, Kobak & Berens 2019;
sklearn's "auto" is the same value in its 4x larger units). FFT interpolation exists for 1 or 2 dimensions only.
"""
from __future__ import annotations
# OpenBLAS in the numpy/scipy wheels supports at most 64 threads. On nodes with more cores, OpenMP code that calls BLAS from
# every thread (e.g. scikit-learn neighbour search in t-SNE) overflows that limit and segfaults ("OpenBLAS warning:
# precompiled NUM_THREADS exceeded ... Segmentation fault"). Cap both pools before numpy/scipy/sklearn are loaded.
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    _n = _os.environ.get(_v, "").strip()
    _os.environ[_v] = str(max(1, min(int(_n) if _n.isdigit() else (_os.cpu_count() or 1), 64)))
import argparse
import sys

import numpy as np

TSNE_FFT_MIN_CELLS = 100_000   # from this many cells on, t-SNE runs FFT-accelerated (openTSNE)
TSNE_FFT_MAX_COMPONENTS = 2    # openTSNE's FFT gradient supports 1 or 2 output dimensions
EARLY_EXAGGERATION = 12        # Rtsne exaggeration_factor, sklearn early_exaggeration
EARLY_EXAGGERATION_ITER = 250  # Rtsne stop_lying_iter, sklearn exploration iterations
N_ITER_TOTAL = 1000            # Rtsne max_iter, sklearn max_iter
INITIAL_MOMENTUM = 0.5         # Rtsne / sklearn momentum during early exaggeration
FINAL_MOMENTUM = 0.8


def auto_learning_rate(n_cells: int) -> float:
    """n / early exaggeration, at least 200 (FIt-SNE "auto"; openTSNE's own "auto" uses n in the second phase)."""
    return max(n_cells / EARLY_EXAGGERATION, 200.0)


def implementation() -> str:
    from importlib.metadata import version
    return f"openTSNE {version('openTSNE')}, FFT-accelerated t-SNE (FIt-SNE)"


def fft_tsne(x: np.ndarray, n_components: int, perplexity: float, learning_rate: float | str,
             random_state: int, initialization: str = "pca", n_jobs: int | None = None) -> np.ndarray:
    """t-SNE of x (cells x dims) with openTSNE's FFT gradient. learning_rate in openTSNE units, or "auto"."""
    if n_components > TSNE_FFT_MAX_COMPONENTS:
        raise ValueError(f"FFT-accelerated t-SNE computes at most {TSNE_FFT_MAX_COMPONENTS} dimensions, "
                         f"{n_components} were asked.")
    from openTSNE import TSNE
    lr = auto_learning_rate(x.shape[0]) if learning_rate == "auto" else float(learning_rate)
    tsne = TSNE(
        n_components             = n_components,
        perplexity               = perplexity,
        learning_rate            = lr,
        early_exaggeration       = EARLY_EXAGGERATION,
        early_exaggeration_iter  = EARLY_EXAGGERATION_ITER,
        n_iter                   = N_ITER_TOTAL - EARLY_EXAGGERATION_ITER,
        initial_momentum         = INITIAL_MOMENTUM,
        final_momentum           = FINAL_MOMENTUM,
        initialization           = initialization,
        negative_gradient_method = "fft",
        n_jobs                   = n_jobs or int(_os.environ["OMP_NUM_THREADS"]),
        random_state             = random_state,
        verbose                  = False,
    )
    return np.asarray(tsne.fit(np.ascontiguousarray(x, dtype=np.float64)), dtype=np.float64)


def main() -> None:
    p = argparse.ArgumentParser(description="FFT-accelerated t-SNE on a float64 matrix file (used by tsne.v8.R)")
    p.add_argument("--input",          required=True, help="n_cells x n_dims float64, column-major (R writeBin)")
    p.add_argument("--n_cells",        required=True, type=int)
    p.add_argument("--n_dims",         required=True, type=int)
    p.add_argument("--output",         required=True, help="n_cells x n_components float64, column-major")
    p.add_argument("--n_components",   type=int,   default=2)
    p.add_argument("--perplexity",     type=float, default=30.0)
    p.add_argument("--random_state",   type=int,   default=42)
    p.add_argument("--learning_rate",  type=str,   default="auto", help="'auto' or a float (openTSNE units)")
    p.add_argument("--initialization", type=str,   default="pca", choices=["pca", "random"])
    a = p.parse_args()
    try:
        x = np.fromfile(a.input, dtype="<f8", count=a.n_cells * a.n_dims)
        if x.size != a.n_cells * a.n_dims:
            raise ValueError(f"{a.input} holds {x.size} values, expected {a.n_cells} x {a.n_dims}.")
        lr = a.learning_rate if a.learning_rate == "auto" else float(a.learning_rate)
        y = fft_tsne(x.reshape((a.n_dims, a.n_cells)).T, a.n_components, a.perplexity, lr, a.random_state,
                     a.initialization)
        y.T.astype("<f8").tofile(a.output)   # y.T in C order = y in column-major order
        print(implementation())              # last stdout line: read by tsne.v8.R for output.json
    except Exception as e:  # one line on stderr for the caller's displayed_error
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
