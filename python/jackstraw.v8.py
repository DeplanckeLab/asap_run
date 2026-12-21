from __future__ import annotations
# JackStraw (Chung & Storey 2015, as Seurat's JackStraw + ScoreJackStraw): which principal components carry signal.
#
# Seurat's procedure, for num_replicate replicates: draw prop_freq of the PCA features (at least 3), permute each
# drawn feature over the cells on its own, rerun the PCA on the modified scaled matrix, keep the loadings of the drawn
# features ("fake" loadings). Then, per PC: empirical p-value of each feature = fraction of the fake |loadings| above
# its own |loading|; PC score = prop.test of the number of features with p <= score_thresh against the number
# expected under a uniform distribution.
#
# Same procedure here, without rerunning the PCA over the cells. With X the cells x features scaled matrix (not
# re-centered, as RunPCA), the loadings are the top eigenvectors of A = X'X (features x features). Replacing the
# columns S of X by permuted columns P changes A only in its rows and columns S:
#     A~[i, j] = A[i, j]       (i, j not in S)
#     A~[:, S] = X~' P         (X~ = X with the columns S replaced by P; so A~[S, S] = P'P)
# an exact update of rank <= 2|S|, whatever X (no centring is assumed). Each replicate therefore costs one product
# X'P (cells x features x |S|) and one features x features symmetric eigenproblem, instead of a PCA over the cells:
# the result is the one of a full PCA of the shuffled matrix, to rounding (python/tests/test_jackstraw_exact.py).
# The eigenproblem itself is solved in the eigenbasis of A (A = Q L Q', computed once), where A~ is the diagonal L
# plus a matrix of rank 2|S|: ARPACK then needs products of cost features x 2|S| only (see _eig_task).
# X'X and X'P are accumulated in double precision. Per batch of replicates, the permutations are drawn in threads,
# X'P is one multi-threaded BLAS product and the eigenproblems run in parallel processes. The matrix of the selected
# features is held in memory (read once, in blocks of cells, by parallel processes), in double precision up to
# MATRIX_RAM_BYTES (BLAS then reads it in place), in single precision above (products by blocks of cells).
#
# OpenBLAS in the numpy/scipy wheels supports at most 64 threads. On nodes with more cores, OpenMP code that calls BLAS
# from every thread overflows that limit and segfaults. Cap both pools before numpy/scipy are loaded.
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    _n = _os.environ.get(_v, "").strip()
    _os.environ[_v] = str(max(1, min(int(_n) if _n.isdigit() else (_os.cpu_count() or 1), 64)))
import argparse
import json
import math
import mmap
import multiprocessing
import sys
import time
import warnings as _warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any, Optional

import h5py
import numpy as np

try:   # BLAS threads: all of them for the big products, one per replicate thread for the eigenproblems
    from threadpoolctl import threadpool_limits as _blas_threads
except ImportError:   # pragma: no cover - threadpoolctl comes with scikit-learn; without it the BLAS pool is left as set
    class _blas_threads:
        def __init__(self, limits=None, user_api=None): pass
        def __enter__(self): return self
        def __exit__(self, *exc): return False

## Constants
LOOM_CHUNK_GENES       = 64
LOOM_CHUNK_COLS        = 64
LOOM_COMPRESSION       = "gzip"
LOOM_COMPRESSION_LEVEL = 2
LOOM_DTYPE             = "float64"
OUTPUT_JSON_NAME       = "output.json"
READ_BLOCK_CELLS       = 1024            # cells per block read (whole chunks along the cell axis)
READ_TASK_BLOCKS       = 8               # blocks per reader task at most
MAX_WORKERS            = 64
MATRIX_RAM_BYTES       = 48 * 1024**3    # features x cells held in memory: float64 up to this size, else float32
SHUFFLE_RAM_BYTES      = 4 * 1024**3     # permuted rows of one batch of replicates (float64)
PRODUCT_BLOCK_BYTES    = 256 * 1024**2   # features x cells block of one BLAS product (float64 copy of a float32 matrix)
COPY_ROWS              = 32              # rows of such a block copied by one thread
DENSE_MAX_FEATURES     = 256             # a replicate's eigenproblem: dense LAPACK up to this many features, ARPACK above
ARPACK_MAXITER         = 5000            # restarts allowed before the dense solver takes over
QQ_MAX_POINTS          = 2000            # points per PC of the QQ table (all features up to this many)
PC_PVALUE_THRESHOLD    = 0.05            # default of --pc_thresh

_CELL_ID_PATH = "/col_attrs/CellID"
_GENE_ID_PATH = "/row_attrs/_StableID"
_OUTPUT_DIR: Optional[str] = None

## Error handling
class ErrorJSON(Exception):
    def __init__(self, message: str, output_dir: str = None):
        super().__init__(message)
        payload = json.dumps({"displayed_error": message}, ensure_ascii=False, separators=(",", ":"))
        out_dir = output_dir or _OUTPUT_DIR
        if out_dir:
            with open(_os.path.join(out_dir, OUTPUT_JSON_NAME), "w", encoding="utf-8") as f:
                f.write(payload)
        else:
            print(payload, file=sys.stdout)
        sys.exit(1)

## JSON serializer
def _json_default(obj: Any):
    if isinstance(obj, np.bool_):    return bool(obj)
    if isinstance(obj, np.integer):  return int(obj)
    if isinstance(obj, np.floating): return float(obj)
    if isinstance(obj, np.ndarray):  return obj.tolist()
    return str(obj)

def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)

## ── JackStraw on a features x cells matrix ────────────────────────────────────────────────────────────────────────

def n_shuffled_features(n_features: int, prop_freq: float) -> int:
    """Features drawn per replicate. JackRandom: sample(size = nrow * prop.use), R truncating the size, at least 3."""
    return max(3, int(n_features * prop_freq))

def replicate_rng(seed: int, r: int) -> np.random.Generator:
    """Generator of replicate r: child r of SeedSequence(seed), so a replicate does not depend on the others, on the
    number of workers or on the batches."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(r,))))

def draw_shuffle(x: np.ndarray, seed: int, r: int, s: int, out: Optional[np.ndarray] = None, shuffles=None):
    """Replicate r: the s features drawn without replacement and their rows of x (features x cells), each permuted
    over the cells on its own (Seurat's MatrixRowShuffle), as float64 (s x cells). shuffles[r] = (features, permutations)
    replays given draws instead (row j = x[features[j], permutations[j]])."""
    p = out if out is not None else np.empty((s, x.shape[1]), dtype=np.float64)
    if shuffles is not None:
        genes, perms = shuffles[r]
        genes = np.asarray(genes, dtype=np.int64)
        for j, g in enumerate(genes):
            p[j] = x[g][np.asarray(perms[j], dtype=np.int64)]
        return genes, p
    rng = replicate_rng(seed, r)
    genes = rng.choice(x.shape[0], size=s, replace=False)
    for j, g in enumerate(genes):
        row = p[j]
        row[:] = x[g]
        rng.shuffle(row)   # in place; releases the GIL
    return genes, p

def _product_step(n_rows: int, n_cells: int) -> int:
    return int(max(1, min(n_cells, PRODUCT_BLOCK_BYTES // (8 * max(1, n_rows)))))

def _one_blas_call(*arrays: np.ndarray) -> bool:
    """Double precision, rows contiguous: BLAS reads the arrays in place, whatever the number of cells."""
    return all(a.dtype == np.float64 and a.flags.c_contiguous for a in arrays)

def _block(buf: np.ndarray, src: np.ndarray, c0: int, c1: int, threads=None) -> np.ndarray:
    """Cells c0:c1 of src (rows x cells) as a contiguous float64 block, written into buf. The rows are shared between
    the threads (numpy copies and converts without the GIL; one thread would take longer than the product itself)."""
    w = c1 - c0
    out = buf[:, :w] if w == buf.shape[1] else np.empty((src.shape[0], w), dtype=np.float64)
    def part(r0: int) -> None:
        out[r0:r0 + COPY_ROWS] = src[r0:r0 + COPY_ROWS, c0:c1]
    starts = range(0, src.shape[0], COPY_ROWS)
    if threads is None or len(starts) < 2:
        for r0 in starts:
            part(r0)
    else:
        list(threads.map(part, starts))
    return out

def gram(x: np.ndarray, threads=None) -> np.ndarray:
    """x x' (features x features, float64). In double precision: one BLAS call (syrk reads x in place). Otherwise
    (single precision, or rows not contiguous): summed over blocks of cells copied to double precision."""
    g, n = x.shape
    if _one_blas_call(x):
        return x @ x.T
    a = np.zeros((g, g), dtype=np.float64)
    step = _product_step(g, n)
    buf = np.empty((g, step), dtype=np.float64)
    for c0 in range(0, n, step):
        blk = _block(buf, x, c0, min(n, c0 + step), threads)
        a += blk @ blk.T   # numpy calls syrk for a @ a.T
    return a

def cross(x: np.ndarray, p: np.ndarray, threads=None) -> np.ndarray:
    """x p' (features x rows of p, float64): one BLAS call in double precision, else summed over blocks of cells."""
    g, n = x.shape
    if _one_blas_call(x, p):
        return x @ p.T
    c = np.zeros((g, p.shape[0]), dtype=np.float64)
    step = _product_step(g + p.shape[0], n)
    buf_x, buf_p = np.empty((g, step), dtype=np.float64), np.empty((p.shape[0], step), dtype=np.float64)
    for c0 in range(0, n, step):
        c1 = min(n, c0 + step)
        c += _block(buf_x, x, c0, c1, threads) @ _block(buf_p, p, c0, c1, threads).T
    return c

def _top_eigh(a_f: np.ndarray, k: int):
    """Top k eigenpairs (decreasing) of the symmetric matrix a_f (Fortran order, lower triangle read, destroyed)."""
    from scipy.linalg import eigh
    g = a_f.shape[0]
    w, v = eigh(a_f, lower=True, subset_by_index=[g - k, g - 1], driver="evr", overwrite_a=True, check_finite=False)
    return w[::-1], v[:, ::-1]

def eigenbasis(a: np.ndarray):
    """Every eigenpair of the symmetric matrix a, eigenvalues decreasing: (lam, q) with a = q diag(lam) q'."""
    from scipy.linalg import eigh
    w, q = eigh(np.array(a, order="F"), lower=True, driver="evd", overwrite_a=True, check_finite=False)
    return w[::-1].copy(), np.ascontiguousarray(q[:, ::-1])

_EIG: dict = {}   # what the eigensolver processes need, set before they are forked

def _eig_init() -> None:
    _EIG["blas"] = _blas_threads(limits=1, user_api="blas")   # one BLAS thread per process, for its lifetime

def _eig_task(job: tuple) -> tuple:
    """Replicate r: loadings of its shuffled features `sel` in the PCA of the shuffled matrix, i.e. rows `sel` of the
    top k eigenvectors of A~ = A with its rows and columns `sel` replaced (c_r = X' P, features x s; d = P'P, s x s).
    In the eigenbasis of A = Q L Q', A~ is diagonal plus a matrix of rank 2s:
        Q' A~ Q = L + U1 U2' + U2 U1' - U2 Dss U2',   U2 = Q[sel, :]',  U1 = Q'(A~[:, sel] - A[:, sel]),
        Dss = A~[sel, sel] - A[sel, sel]
    so a product with it costs features x 2s instead of features^2: its top eigenvectors Y come from ARPACK (Lanczos,
    to machine precision), or from LAPACK on the dense matrix when it is small. The loadings wanted are U2' Y."""
    r, sel, c_r, d = job
    q, lam, k = _EIG["q"], _EIG["lam"], _EIG["k"]
    g = q.shape[0]
    u2 = q[sel, :].T
    lam_u2 = lam[:, None] * u2
    ct = np.array(c_r)
    ct[sel, :] = d                               # A~[:, sel]
    u1 = q.T @ ct - lam_u2                       # Q'A = L Q', so Q'A[:, sel] = L U2
    dss = d - u2.T @ lam_u2
    left = np.hstack([u1, u2])
    right = np.hstack([u2, u1 - u2 @ dss])       # Q' A~ Q = diag(lam) + left right'
    y = None
    if not _EIG["dense"]:
        from scipy.sparse.linalg import ArpackError, LinearOperator, eigsh
        right_t = np.ascontiguousarray(right.T)
        op = LinearOperator((g, g), matvec=lambda z: lam * np.ravel(z) + left @ (right_t @ np.ravel(z)), dtype=np.float64)
        try:
            w, y = eigsh(op, k=k, which="LA", tol=0, v0=_EIG["v0"], ncv=min(g, max(2 * k + 1, 20)), maxiter=ARPACK_MAXITER)
            y = y[:, np.argsort(w)[::-1]]
        except ArpackError:   # not converged: the dense matrix below
            y = None
    if y is None:
        m = np.asfortranarray(left @ right.T)
        m[np.diag_indices(g)] += lam
        _, y = _top_eigh(m, k)
    return r, u2.T @ y

def jackstraw_core(x: np.ndarray, n_pcs: int, num_replicate: int = 100, prop_freq: float = 0.01, seed: int = 42,
                   workers: int = 1, shuffles=None, dense_max: Optional[int] = None, timings: Optional[dict] = None) -> dict:
    """JackStraw replicates on x (features x cells, float32 or float64; every feature must vary).
    Returns loadings (features x n_pcs), eigenvalues of x x' (n_pcs), features (replicates x s: the features drawn),
    fake (replicates x s x n_pcs: their loadings in the PCA of the shuffled matrix).
    Per batch of replicates: the permuted rows are drawn in threads (numpy releases the GIL), X'P is one
    multi-threaded BLAS product, and the eigenproblems run in forked processes (scipy's LAPACK and ARPACK calls hold
    the GIL, so threads would run them one at a time)."""
    g, n = x.shape
    k = int(n_pcs)
    s = n_shuffled_features(g, prop_freq) if shuffles is None else len(shuffles[0][0])
    if not 1 <= k <= g or s > g:
        raise ValueError(f"n_pcs = {k} and {s} shuffled features need at least that many features (found {g})")
    # ARPACK needs k < g - 1; small problems are solved densely
    dense = g <= (DENSE_MAX_FEATURES if dense_max is None else dense_max) or k >= g - 1
    workers = max(1, int(workers))
    tm = timings if timings is not None else {}
    for key in ("gram_s", "pca_s", "shuffle_s", "product_s", "eigen_s"):
        tm.setdefault(key, 0.0)

    t0 = time.time()
    with _blas_threads(limits=workers, user_api="blas"):
        if _one_blas_call(x) or workers == 1:
            a = gram(x)
        else:   # threads for the copies; gone before the eigensolver processes are forked
            with ThreadPoolExecutor(workers) as copiers:
                a = gram(x, copiers)
        tm["gram_s"] += time.time() - t0
        t0 = time.time()
        lam, q = eigenbasis(a)
    del a
    tm["pca_s"] += time.time() - t0

    genes_all = np.empty((num_replicate, s), dtype=np.int64)
    fake = np.empty((num_replicate, s, k), dtype=np.float64)
    batch = int(max(1, min(num_replicate, SHUFFLE_RAM_BYTES // (8 * s * n))))
    n_proc = min(workers, num_replicate)
    v0 = 0.01 * np.random.RandomState(0).uniform(-1, 1, g)   # ARPACK start vector: mostly in the leading eigenvectors of A
    v0[:k] = 1.0
    _EIG.update(q=q, lam=lam, k=k, dense=dense, v0=v0)
    procs = None
    try:
        if n_proc > 1:
            procs = ProcessPoolExecutor(n_proc, mp_context=multiprocessing.get_context("fork"), initializer=_eig_init)
            with _warnings.catch_warnings():   # Python 3.12 warns that the process has threads (BLAS pool, idle here)
                _warnings.simplefilter("ignore", DeprecationWarning)
                procs.submit(int, 0).result()   # the workers are forked now, before the shuffling threads exist
        with ThreadPoolExecutor(workers) as threads:
            for b0 in range(0, num_replicate, batch):
                reps = list(range(b0, min(b0 + batch, num_replicate)))
                t0 = time.time()
                p = np.empty((len(reps) * s, n), dtype=np.float64)
                d = np.empty((len(reps), s, s), dtype=np.float64)
                def fill(i: int) -> None:
                    rows = p[i * s:(i + 1) * s]
                    genes_all[reps[i]], _ = draw_shuffle(x, seed, reps[i], s, out=rows, shuffles=shuffles)
                    d[i] = rows @ rows.T   # P'P of the replicate
                with _blas_threads(limits=1, user_api="blas"):   # one replicate per thread
                    list(threads.map(fill, range(len(reps))))
                tm["shuffle_s"] += time.time() - t0
                t0 = time.time()
                with _blas_threads(limits=workers, user_api="blas"):
                    c = cross(x, p, threads)
                jobs = [(r, genes_all[r], c[:, i * s:(i + 1) * s], d[i]) for i, r in enumerate(reps)]
                del p
                tm["product_s"] += time.time() - t0
                t0 = time.time()
                if procs is not None:
                    results = procs.map(_eig_task, jobs)
                else:
                    with _blas_threads(limits=1, user_api="blas"):
                        results = [_eig_task(job) for job in jobs]
                for r, f in results:
                    fake[r] = f
                tm["eigen_s"] += time.time() - t0
                del c, jobs
    finally:
        if procs is not None:
            procs.shutdown(wait=True, cancel_futures=True)
        _EIG.clear()
    return {"loadings": q[:, :k].copy(), "eigenvalues": lam[:k].copy(), "features": genes_all, "fake": fake}

def empirical_pvalues(loadings: np.ndarray, fake: np.ndarray) -> np.ndarray:
    """Seurat's EmpiricalP per feature and PC: fraction of the null |loadings| of the PC strictly above |loading|.
    loadings: features x n_pcs; fake: n_null x n_pcs."""
    null = np.sort(np.abs(fake), axis=0)
    n_null = null.shape[0]
    p = np.empty(loadings.shape, dtype=np.float64)
    for j in range(loadings.shape[1]):
        p[:, j] = (n_null - np.searchsorted(null[:, j], np.abs(loadings[:, j]), side="right")) / n_null
    return p

def prop_test_pvalue(x1: int, x2: int, n: int) -> float:
    """R's prop.test(x = c(x1, x2), n = c(n, n))$p.value: two-sample test of equal proportions, chi-squared with
    Yates' continuity correction, two-sided."""
    yates = min(0.5, abs(x1 / n - x2 / n) / (2.0 / n))
    p = (x1 + x2) / (2.0 * n)
    stat = 0.0
    for obs in (x1, x2):
        for o, e in ((obs, n * p), (n - obs, n * (1.0 - p))):
            if e == 0.0:
                return float("nan")   # 0 / 0 in R
            stat += (abs(o - e) - yates) ** 2 / e
    return math.erfc(math.sqrt(stat / 2.0))   # pchisq(stat, df = 1, lower.tail = FALSE)

def score_pcs(emp_p: np.ndarray, score_thresh: float):
    """ScoreJackStraw: per PC, the number of features with empirical p <= score_thresh and the prop.test p-value of
    that number against floor(n_features * score_thresh), the number expected from uniform p-values (1 when no
    feature passes)."""
    g = emp_p.shape[0]
    expected = int(math.floor(g * score_thresh))
    n_sig = (emp_p <= score_thresh).sum(axis=0).astype(np.int64)
    scores = np.array([1.0 if c == 0 else prop_test_pvalue(int(c), expected, g) for c in n_sig], dtype=np.float64)
    return scores, n_sig

def qq_table(emp_p: np.ndarray, max_points: int = QQ_MAX_POINTS) -> np.ndarray:
    """What JackStrawPlot draws (stat_qq(distribution = qunif) per PC): column 0 = uniform quantiles ppoints(n),
    column j = the sorted empirical p-values of PC j. Above max_points features, max_points evenly spaced ranks."""
    g = emp_p.shape[0]
    a = 3.0 / 8.0 if g <= 10 else 0.5
    theo = (np.arange(1, g + 1) - a) / (g + 1 - 2 * a)
    idx = np.arange(g) if g <= max_points else np.unique(np.round(np.linspace(0, g - 1, max_points)).astype(np.int64))
    return np.column_stack([theo[idx], np.sort(emp_p, axis=0)[idx]])

def jackstraw_matrix(x: np.ndarray, n_pcs: int, num_replicate: int = 100, prop_freq: float = 0.01,
                     score_thresh: float = 1e-5, seed: int = 42, workers: int = 1, shuffles=None,
                     dense_max: Optional[int] = None, timings: Optional[dict] = None) -> dict:
    """JackStraw + ScoreJackStraw on x (features x cells). Adds to jackstraw_core's result: empirical_p (features x
    n_pcs), pc_pvalues and n_significant_features (n_pcs)."""
    res = jackstraw_core(x, n_pcs, num_replicate, prop_freq, seed, workers, shuffles, dense_max, timings)
    res["empirical_p"] = empirical_pvalues(res["loadings"], res["fake"].reshape(-1, res["fake"].shape[2]))
    res["pc_pvalues"], res["n_significant_features"] = score_pcs(res["empirical_p"], score_thresh)
    return res

## ── Loom reading ──────────────────────────────────────────────────────────────────────────────────────────────────

def _open_loom_with_retry(path: str, mode: str, max_wait: int = 14400) -> tuple:
    """Try to open a LOOM/HDF5 file, retrying every second if locked.
    Returns (h5py.File, wait_time_seconds)."""
    elapsed = 0
    while True:
        try:
            if mode == "r":  # once no job writes, read without holding the lock: a long read must not block writers
                h5py.File(path, "r").close()
                return h5py.File(path, "r", locking=False), elapsed
            return h5py.File(path, mode), elapsed
        except OSError as e:
            text = str(e).lower()
            if not ("errno = 11" in text or "temporarily unavailable" in text):  # not a lock: the file cannot be read
                ErrorJSON(f"Could not open {path!r} in mode {mode!r}: {e}")
            if elapsed >= max_wait:
                ErrorJSON(f"Could not open {path!r} in mode {mode!r} after {max_wait}s (locked by another job): {e}")
            time.sleep(1)
            elapsed += 1

def _read_cells(ds: h5py.Dataset, decode, cells_first: bool, c0: int, c1: int, rows: np.ndarray) -> np.ndarray:
    """Genes `rows` (sorted indices) of cells c0:c1 (c0 on a chunk boundary) as a genes x cells array (pca.v8.py's
    reader). Chunks holding none of the genes are not read."""
    if decode is None:
        blk = ds[c0:c1, :].T if cells_first else ds[:, c0:c1]
        return blk[rows]
    n_genes = decode.ds_shape[1] if cells_first else decode.ds_shape[0]
    cg, cc = (decode.chunks[1], decode.chunks[0]) if cells_first else decode.chunks
    bounds = np.searchsorted(rows, np.arange(0, n_genes + cg, cg))   # rows[bounds[i]:bounds[i + 1]] in chunk row i
    out = np.empty((len(rows), c1 - c0), dtype=decode.dtype)
    for i, g0 in enumerate(range(0, n_genes, cg)):
        j0, j1 = bounds[i], bounds[i + 1]
        if j0 == j1:
            continue
        local = rows[j0:j1] - g0
        if j1 - j0 == local[-1] - local[0] + 1:
            local = slice(local[0], local[-1] + 1)
        for k0 in range(c0, c1, cc):
            k1 = min(k0 + cc, c1)
            if cells_first:
                out[j0:j1, k0 - c0:k1 - c0] = decode((k0, g0))[:k1 - k0, local].T
            else:
                out[j0:j1, k0 - c0:k1 - c0] = decode((g0, k0))[local, :k1 - k0]
    return out

_SHARED: dict = {}   # what the reader processes need, set before they are forked
_READER: dict = {}   # per process: the open file and dataset

def _read_task(starts: list) -> tuple:
    """Reads the cell blocks starting at `starts` into the shared matrix. Returns the per-feature min and max."""
    sh = _SHARED
    if not _READER:
        from loom_chunks import chunk_decoder
        _READER["file"] = h5py.File(sh["path"], "r", locking=False)   # the parent waited for writers before forking
        _READER["ds"] = _READER["file"][sh["src"]]
        _READER["decode"] = chunk_decoder(_READER["ds"])
    x, rows, n_cells, step = sh["x"], sh["rows"], sh["n_cells"], sh["step"]
    mn = np.full(len(rows), np.inf)
    mx = np.full(len(rows), -np.inf)
    for c0 in starts:
        c1 = min(c0 + step, n_cells)
        blk = _read_cells(_READER["ds"], _READER["decode"], sh["cells_first"], c0, c1, rows)
        x[:, c0:c1] = blk
        np.minimum(mn, blk.min(axis=1), out=mn)   # NaN propagates into both
        np.maximum(mx, blk.max(axis=1), out=mx)
    return mn, mx

def _close_reader() -> None:
    f = _READER.pop("file", None)
    _READER.clear()
    if f is not None:
        f.close()

def read_features(path: str, src: str, cells_first: bool, rows: np.ndarray, n_cells: int, dtype, workers: int):
    """The genes `rows` of the layer as a genes x cells array of `dtype`, read in blocks of cells by `workers` forked
    processes that write into shared memory (h5py decodes small chunks under the GIL: threads would not help).
    Returns (matrix, per-gene minimum, per-gene maximum)."""
    with h5py.File(path, "r", locking=False) as f:
        chunks = f[src].chunks
    cc = (chunks[0] if cells_first else chunks[1]) if chunks else READ_BLOCK_CELLS
    step = cc * max(1, READ_BLOCK_CELLS // cc)
    starts = list(range(0, n_cells, step))
    per_task = max(1, min(READ_TASK_BLOCKS, -(-len(starts) // (4 * workers))))
    tasks = [starts[i:i + per_task] for i in range(0, len(starts), per_task)]
    workers = max(1, min(workers, len(tasks)))
    n_values = len(rows) * n_cells
    if workers > 1:
        # anonymous shared mapping (not /dev/shm, small in containers): the forked readers fill it
        buf = mmap.mmap(-1, max(1, n_values * np.dtype(dtype).itemsize))
        x = np.frombuffer(buf, dtype=dtype, count=n_values).reshape(len(rows), n_cells)
    else:
        x = np.empty((len(rows), n_cells), dtype=dtype)
    _SHARED.update(path=path, src=src, cells_first=cells_first, rows=rows, n_cells=n_cells, step=step, x=x)
    mn = np.full(len(rows), np.inf)
    mx = np.full(len(rows), -np.inf)
    try:
        if workers > 1:
            try:
                with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as ex:
                    results = list(ex.map(_read_task, tasks))
            except Exception as e:   # BrokenProcessPool (a reader was killed) or a read error
                ErrorJSON(f"Reading {src} failed: {type(e).__name__}: {e}" if str(e) and "terminated abruptly" not in str(e)
                          else f"Reading {src} failed: a reader process stopped (out of memory?).")
        else:
            try:
                results = [_read_task(t) for t in tasks]
            finally:
                _close_reader()
        for a, b in results:
            np.minimum(mn, a, out=mn)
            np.maximum(mx, b, out=mx)
    finally:
        _SHARED.clear()
    return x, mn, mx

## ── Loom writing ──────────────────────────────────────────────────────────────────────────────────────────────────

def _write_dataset_2d(f_out: h5py.File, path: str, data: np.ndarray, column_names: Optional[list] = None) -> int:
    """Write a 2D float matrix. Returns its on-disk size in bytes."""
    nrows, ncols = data.shape
    if path in f_out:
        del f_out[path]
    grp = "/".join(path.split("/")[:-1])
    if grp:
        f_out.require_group(grp)
    ds = f_out.create_dataset(path, data=data.astype(LOOM_DTYPE, copy=False), shape=data.shape,
                              chunks=(max(1, min(nrows, LOOM_CHUNK_GENES)), max(1, min(ncols, LOOM_CHUNK_COLS))),
                              compression=LOOM_COMPRESSION, compression_opts=LOOM_COMPRESSION_LEVEL)
    if column_names is not None:
        ds.attrs["column_names"] = np.array(column_names, dtype=h5py.string_dtype(encoding="utf-8"))
    return int(ds.id.get_storage_size())

## ── Main ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def jackstraw(args) -> None:
    global _OUTPUT_DIR
    t_start = time.time()
    out_dir = Path(args.o).resolve() if args.o else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        _OUTPUT_DIR = str(out_dir)
    output_json_path = str(out_dir / OUTPUT_JSON_NAME) if out_dir else None

    input_path = Path(args.loom).resolve()
    if not input_path.is_file():
        ErrorJSON(f"Input LOOM file not found: {args.loom}")
    if not args.output_meta.startswith("/row_attrs/") or len(args.output_meta) <= len("/row_attrs/"):
        ErrorJSON(f"--output_meta must be under /row_attrs/ (e.g. /row_attrs/_jackstraw_1), got: {args.output_meta!r}")
    base = args.output_meta[len("/row_attrs/"):]
    pc_meta = args.output_pc_meta or f"/attrs/{base}_pc"
    qq_meta = args.output_qq_meta or f"/attrs/{base}_qq"
    for name, path in (("--output_pc_meta", pc_meta), ("--output_qq_meta", qq_meta)):
        if not path.startswith("/attrs/") or len(path) <= len("/attrs/"):
            ErrorJSON(f"{name} must be under /attrs/, got: {path!r}")
    if args.n_pcs < 1:
        ErrorJSON(f"--n_pcs must be at least 1, got {args.n_pcs}.")
    if args.num_replicate < 1:
        ErrorJSON(f"--num_replicate must be at least 1, got {args.num_replicate}.")
    if not 0.0 < args.prop_freq <= 1.0:
        ErrorJSON(f"--prop_freq must be above 0 and at most 1, got {args.prop_freq}.")
    if not 0.0 < args.score_thresh < 1.0:
        ErrorJSON(f"--score_thresh must be between 0 and 1, got {args.score_thresh}.")
    if not 0.0 < args.pc_thresh <= 1.0:
        ErrorJSON(f"--pc_thresh must be above 0 and at most 1, got {args.pc_thresh}.")
    if args.seed < 0:
        ErrorJSON(f"--seed must be a non-negative integer, got {args.seed}.")
    workers = args.workers if args.workers else min(16, int(_os.environ["OMP_NUM_THREADS"]))
    workers = max(1, min(workers, MAX_WORKERS))

    warnings: list[str] = []
    wait_time = 0
    timings: dict = {}

    f_in, wt = _open_loom_with_retry(str(input_path), "r")
    wait_time += wt
    with f_in:
        src_path = args.input_meta
        if src_path not in f_in:
            ErrorJSON(f"Source path {src_path!r} not found in LOOM file.")
        node = f_in[src_path]
        if not isinstance(node, h5py.Dataset) or len(node.shape) != 2:
            ErrorJSON(f"Expected a 2-D dataset at {src_path}, got shape {getattr(node, 'shape', '?')}")
        if node.dtype.kind not in "fiu":
            ErrorJSON(f"Expected a numeric matrix at {src_path}, got type {node.dtype}.")
        s0, s1 = int(node.shape[0]), int(node.shape[1])
        ra_len = f_in[_GENE_ID_PATH].shape[0]
        ca_len = f_in[_CELL_ID_PATH].shape[0]
        # matrix stored cells x genes (else canonical genes x cells); a square matrix is genes x cells
        cells_first = s0 == ca_len and s1 == ra_len and not (s0 == ra_len and s1 == ca_len)
        n_genes, n_cells = (s1, s0) if cells_first else (s0, s1)
        if (n_genes, n_cells) != (ra_len, ca_len):
            ErrorJSON(f"{src_path} is not a genes x cells matrix of this project ({s0} x {s1} for {ra_len} genes and {ca_len} cells).")
        disk_dtype = node.dtype

        if args.features:
            if args.features not in f_in:
                ErrorJSON(f"--features path {args.features!r} not found in LOOM file.")
            flags = f_in[args.features][()].astype(int).ravel()
            if len(flags) != n_genes:
                ErrorJSON(f"--features dataset length ({len(flags)}) does not match number of genes ({n_genes}).")
            rows = np.flatnonzero(flags == 1)
            if len(rows) == 0:
                ErrorJSON("No genes selected by --features (all flags are 0).")
        else:
            rows = np.arange(n_genes)

    if n_cells < 2:
        ErrorJSON(f"JackStraw needs at least 2 cells (found {n_cells}).")
    # The features x cells matrix is held in memory: in double precision when it fits, else in single precision
    # (values rounded to 7 digits, sums still in double precision)
    n_values = len(rows) * n_cells
    if disk_dtype == np.float32 or n_values * 8 > MATRIX_RAM_BYTES:
        mem_dtype = np.float32
        if n_values * 4 > MATRIX_RAM_BYTES:
            ErrorJSON(f"JackStraw holds the matrix of the PCA features in memory: {len(rows):,} features x {n_cells:,} cells "
                      f"need {n_values * 4 / 1024**3:.0f} GB, above the {MATRIX_RAM_BYTES / 1024**3:.0f} GB it may use. "
                      f"Run the PCA and JackStraw on fewer features (e.g. 2,000 highly variable genes).")
        if disk_dtype != np.float32:
            warnings.append(f"The matrix ({len(rows):,} features x {n_cells:,} cells) was held in single precision to fit in memory.")
    else:
        mem_dtype = np.float64

    t0 = time.time()
    x, mn, mx = read_features(str(input_path), src_path, cells_first, rows, n_cells, mem_dtype, workers)
    timings["read_s"] = time.time() - t0
    _log(f"read {len(rows)} features x {n_cells} cells as {np.dtype(mem_dtype).name} in {timings['read_s']:.1f} s ({workers} processes)")
    if not (np.isfinite(mn).all() and np.isfinite(mx).all()):
        ErrorJSON(f"{src_path} contains NaN or infinite values: JackStraw needs finite values.")

    # As the PCA: features without variance are left out
    keep = mx > mn
    n_flagged = len(rows)
    if not keep.all():
        warnings.append(f"{int((~keep).sum())} of the {n_flagged} selected features have no variance and were left out, as in the PCA.")
        j = 0
        for i in np.flatnonzero(keep):   # compacted in place: row j <- row i, j <= i
            if i != j:
                x[j] = x[i]
            j += 1
        x = x[:j]
        rows = rows[keep]
    n_features = len(rows)
    if n_features < 3:
        ErrorJSON(f"Too few features: JackStraw shuffles at least 3 features, and {n_features} of the selected features vary.")
    n_pcs = min(args.n_pcs, n_features - 1, n_cells - 1)
    if n_pcs < args.n_pcs:
        warnings.append(f"n_pcs capped from {args.n_pcs} to {n_pcs} (min(n_features, n_cells) - 1).")
    if n_features * args.prop_freq < 3:
        warnings.append(f"With {n_features} features, prop_freq = {args.prop_freq} draws fewer than 3 features: 3 features are "
                        f"shuffled in every replicate, as Seurat does. Consider more features or a larger prop_freq.")
    n_shuf = n_shuffled_features(n_features, args.prop_freq)

    try:
        res = jackstraw_matrix(x, n_pcs, args.num_replicate, args.prop_freq, args.score_thresh, args.seed, workers, timings=timings)
    except BrokenProcessPool:
        ErrorJSON("JackStraw failed: a worker process stopped (out of memory?).")
    except MemoryError:
        ErrorJSON(f"JackStraw failed: not enough memory for {n_features:,} features x {n_cells:,} cells.")
    del x
    _log("jackstraw: " + ", ".join(f"{k} {v:.1f}" for k, v in timings.items()))
    emp_p, pc_p, n_sig = res["empirical_p"], res["pc_pvalues"], res["n_significant_features"]
    significant = [int(i + 1) for i in np.flatnonzero(pc_p < args.pc_thresh)]
    n_leading = int(np.argmax(pc_p >= args.pc_thresh)) if (pc_p >= args.pc_thresh).any() else n_pcs

    gene_p = np.full((n_genes, n_pcs), np.nan, dtype=np.float64)
    gene_p[rows] = emp_p
    pc_table = np.column_stack([np.arange(1, n_pcs + 1), pc_p, n_sig]).astype(np.float64)
    pc_headers = ["pc", "p_value", "n_features_below_score_thresh"]
    qq = qq_table(emp_p)
    qq_headers = ["theoretical"] + [f"PC{i}" for i in range(1, n_pcs + 1)]

    t0 = time.time()
    f_rw, wt = _open_loom_with_retry(str(input_path), "r+")
    wait_time += wt
    with f_rw:
        for path in (args.output_meta, pc_meta, qq_meta):
            if path in f_rw:
                warnings.append(f"Path '{path}' already exists and will be overwritten.")
        size_gene = _write_dataset_2d(f_rw, args.output_meta, gene_p)
        size_pc = _write_dataset_2d(f_rw, pc_meta, pc_table, pc_headers)
        size_qq = _write_dataset_2d(f_rw, qq_meta, qq, qq_headers)
    timings["write_s"] = time.time() - t0
    timings["total_s"] = time.time() - t_start

    result = {
        "parameters": {
            "loom_path": str(input_path), "input_loom_path": args.input_meta, "features": args.features,
            "output_loom_path": args.output_meta, "output_pc_loom_path": pc_meta, "output_qq_loom_path": qq_meta,
            "n_pcs": n_pcs, "num_replicate": args.num_replicate, "prop_freq": args.prop_freq,
            "score_thresh": args.score_thresh, "pc_thresh": args.pc_thresh, "seed": args.seed, "workers": workers,
        },
        "jackstraw": {
            "tool": "ASAP", "method": "Seurat JackStraw + ScoreJackStraw, each replicate's PCA as an exact update of X'X",
            "n_pcs": n_pcs, "n_features": n_features, "n_cells": n_cells,
            "n_shuffled_features": n_shuf, "n_null_values": int(args.num_replicate * n_shuf),
            "precision": np.dtype(mem_dtype).name,
            "pc_pvalues": pc_p.tolist(),
            "n_features_below_score_thresh": n_sig.tolist(),
            "significant_pcs": significant,          # PCs with p-value < pc_thresh
            "n_leading_significant_pcs": n_leading,  # PCs before the first one with p-value >= pc_thresh
            "variance": (res["eigenvalues"] / max(1, n_cells - 1)).tolist(),
        },
        "metadata": [
            {"name": args.output_meta, "on": "GENE", "type": "NUMERIC", "nber_rows": n_genes, "nber_cols": n_pcs,
             "dataset_size": size_gene, "imported": 0},
            {"name": pc_meta, "on": "GLOBAL", "type": "NUMERIC", "nber_rows": n_pcs, "nber_cols": len(pc_headers),
             "headers": pc_headers, "dataset_size": size_pc, "imported": 0},
            {"name": qq_meta, "on": "GLOBAL", "type": "NUMERIC", "nber_rows": int(qq.shape[0]), "nber_cols": len(qq_headers),
             "headers": qq_headers, "dataset_size": size_qq, "imported": 0},
        ],
        "timings": {k: round(float(v), 2) for k, v in timings.items()},
        "wait_time": wait_time,
    }
    if warnings:
        result["warnings"] = warnings

    json_str = json.dumps(result, default=_json_default, ensure_ascii=False, separators=(",", ":"))
    if output_json_path:
        with open(output_json_path, "w", encoding="utf-8") as fj:
            fj.write(json_str)
    else:
        print(json_str)

## CLI
HELP_TEXT = """
JackStraw Script — significance of principal components (Seurat's JackStraw + ScoreJackStraw)

Reads the scaled layer the PCA was run on, computes the JackStraw p-values and appends them to the LOOM file.
Same procedure and outputs as Seurat (Chung & Storey 2015): every replicate permutes prop_freq of the features over
the cells and takes their loadings in the PCA of the modified matrix; here that PCA is computed exactly from an
update of the features x features matrix X'X instead of over the cells. The permutations are drawn with numpy, so
the values agree with Seurat's statistically, not draw for draw. Not meant for SCTransform residuals (as Seurat).

Options:
  -loom / -f       Input LOOM file.                                              [required]
  --input_meta     Path of the scaled layer the PCA was run on.                  [required]
                     Example: /layers/_scale_1_seurat
  --output_meta    /row_attrs/ path for the empirical p-values per gene and PC   [required]
                     (genes x n_pcs; NaN for the genes that are not PCA features).
  --features       /row_attrs/ dataset with 0/1 flags: the genes used by the PCA (e.g. the HVG flags).
                     NULL = all genes.                                           [default: NULL]
  -o / --output_dir  Output folder for output.json.                  [optional, default: stdout]

  --n_pcs / --dims   Number of principal components to test.                     [default: 20]
  --num_replicate    Number of replicates.                                       [default: 100]
  --prop_freq        Proportion of the features shuffled per replicate (at least 3 features). [default: 0.01]
  --score_thresh     Empirical p-value under which a feature counts for a PC (ScoreJackStraw). [default: 1e-05]
  --pc_thresh        A PC is listed as significant below this JackStraw p-value. [default: 0.05]
  --seed / --seed_use  Random seed (non-negative).                               [default: 42]
  --workers          Parallel workers (reader processes, replicate threads, BLAS threads).
                                                              [default: min(16, OMP_NUM_THREADS)]
  --output_pc_meta   /attrs/ path of the per-PC table.            [default: /attrs/<output name>_pc]
  --output_qq_meta   /attrs/ path of the QQ table.                [default: /attrs/<output name>_qq]

  --help           Show this message and exit.

Outputs in the LOOM file (and their output.json metadata entries):
  --output_meta      GENE    genes x n_pcs       empirical p-value of each gene for each PC
  --output_pc_meta   GLOBAL  n_pcs x 3           pc, p_value (the ScoreJackStraw value), n_features_below_score_thresh
  --output_qq_meta   GLOBAL  points x (1+n_pcs)  JackStraw plot: uniform quantiles, then the sorted empirical p-values
                                                 of each PC (all features up to 2,000, else 2,000 evenly spaced ranks)
Output JSON jackstraw block: pc_pvalues, n_features_below_score_thresh, significant_pcs (p < pc_thresh),
  n_leading_significant_pcs, variance (per PC), n_pcs, n_features, n_cells, n_shuffled_features, n_null_values.

Mandatory parameters: -loom, --input_meta, --output_meta
"""

def main():
    if "--help" in sys.argv or "-h" in sys.argv:
        print(HELP_TEXT)
        sys.exit(0)

    parser = argparse.ArgumentParser(description="JackStraw Script", add_help=False)
    parser.add_argument("-loom", "-f", "--file", dest="loom", required=True)
    parser.add_argument("-o", "--output_dir",    dest="o", required=False, default=None)
    parser.add_argument("--input_meta",          required=True)
    parser.add_argument("--output_meta",         required=True)
    parser.add_argument("--output_pc_meta",      type=str,   default=None)
    parser.add_argument("--output_qq_meta",      type=str,   default=None)
    parser.add_argument("--features",            type=str,   default=None)
    parser.add_argument("--n_pcs", "--dims",     dest="n_pcs", type=int, default=20)
    parser.add_argument("--num_replicate",       type=int,   default=100)
    parser.add_argument("--prop_freq",           type=float, default=0.01)
    parser.add_argument("--score_thresh",        type=float, default=1e-5)
    parser.add_argument("--pc_thresh",           type=float, default=PC_PVALUE_THRESHOLD)
    parser.add_argument("--seed", "--seed_use",  dest="seed", type=int, default=42)
    parser.add_argument("--workers",             type=int,   default=0)

    args = parser.parse_args()
    if args.features in ("NULL", "null", ""):
        args.features = None
    jackstraw(args)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # uncaught library error: still report a displayed_error (ErrorJSON itself exits via SystemExit)
        import traceback
        traceback.print_exc(file=sys.stderr)
        ErrorJSON(f"Unexpected error: {type(e).__name__}: {e}")
