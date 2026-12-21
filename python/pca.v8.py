from __future__ import annotations
# OpenBLAS in the numpy/scipy wheels supports at most 64 threads. On nodes with more cores, OpenMP code that calls BLAS from
# every thread (e.g. scikit-learn neighbour search in t-SNE) overflows that limit and segfaults ("OpenBLAS warning:
# precompiled NUM_THREADS exceeded ... Segmentation fault"). Cap both pools before numpy/scipy/sklearn are loaded.
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    _n = _os.environ.get(_v, "").strip()
    _os.environ[_v] = str(max(1, min(int(_n) if _n.isdigit() else (_os.cpu_count() or 1), 64)))
import argparse
import json
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import h5py
import numpy as np
from pathlib import Path
from typing import Any, Optional

## Constants
DEFAULT_NP_DTYPE       = np.float64
LOOM_CHUNK_GENES       = 64
LOOM_CHUNK_CELLS       = 64
LOOM_COMPRESSION       = "gzip"
LOOM_COMPRESSION_LEVEL = 2
LOOM_DTYPE             = "float64"  # on-disk precision: "float32" or "float64"
OUTPUT_JSON_NAME       = "output.json"
LARGE_DATA_CELLS       = 100_000  # from this many cells, PCA without --chunked is computed from the streamed covariance
READ_BLOCK_CELLS       = 1024     # cells per streamed block (whole chunks along the cell axis)
READ_THREADS           = max(1, min(16, int(_os.environ["OMP_NUM_THREADS"])))  # blocks read and inflated in parallel
READ_QUEUE_BYTES       = 2 * 1024**3  # float64 blocks waiting in the reader queue at most
# Small chunks (scaled layers: 64 x 64 float64, ~800 bytes stored) cost more in Python and under h5py's lock than in
# zlib, so threads only contend: at 100,000 cells a 1024-cell block of 2,000 genes took 0.25 s in 1 thread, 0.17 s per
# block in 2 threads, 1.0 s in 16 (PCA at 1M cells: 43 min on 16 threads, 10 min on 2). Big chunks decompress outside
# the GIL, so they keep READ_THREADS.
SMALL_CHUNK_BYTES      = 256 * 1024
SMALL_CHUNK_THREADS    = 2
ANNDATA_CHUNK_SIZE     = 6000     # anndata's chunked_X default, used by sc.pp.pca(chunked=True, chunk_size=None)
EIGH_MAX_GENES         = 8192     # covariance eigenvectors by LAPACK up to this many genes, by ARPACK (Lanczos) above

# Whole-chunk reads and writes from worker threads, under h5py's own global lock (loom_chunks.py).
from loom_chunks import H5_LOCK as _H5_LOCK, chunk_decoder as _chunk_decoder

_CELL_ID_PATH = "/col_attrs/CellID"
_GENE_ID_PATH = "/row_attrs/_StableID"

## Error handling
class ErrorJSON(Exception):
    def __init__(self, message: str, output_path: str = None):
        super().__init__(message)
        payload = {"displayed_error": message}
        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
        else:
            print(json.dumps(payload, ensure_ascii=False), file=sys.stdout)
        sys.exit(1)

## JSON serializer
def _json_default(obj: Any):
    if isinstance(obj, np.bool_):    return bool(obj)
    if isinstance(obj, np.integer):  return int(obj)
    if isinstance(obj, np.floating): return float(obj)
    if isinstance(obj, np.ndarray):  return obj.tolist()
    return str(obj)

## LOOM helpers
def _read_string_dataset(f: h5py.File, path: str) -> list[str]:
    raw = f[path][()]
    if isinstance(raw, (bytes, np.bytes_)):
        return [raw.decode("utf-8", errors="replace")]
    return [v.decode("utf-8", errors="replace") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in raw.ravel()]

def _write_dataset_2d(f_out: h5py.File, path: str, data: np.ndarray) -> int:
    """Write a 2D matrix (rows x cols). Returns on-disk size in bytes."""
    nrows, ncols = data.shape
    chunk = (min(nrows, LOOM_CHUNK_CELLS), min(ncols, LOOM_CHUNK_GENES))
    if path in f_out:
        del f_out[path]
    grp = "/".join(path.split("/")[:-1])
    if grp:
        f_out.require_group(grp)
    ds = f_out.create_dataset(path, data=data.astype(LOOM_DTYPE, copy=False),
                               shape=data.shape, chunks=chunk,
                               compression=LOOM_COMPRESSION, compression_opts=LOOM_COMPRESSION_LEVEL)
    return int(ds.id.get_storage_size())

def _open_loom_with_retry(path: str, mode: str, max_wait: int = 14400) -> tuple:
    """Try to open a LOOM/HDF5 file, retrying every second if locked.
    Returns (h5py.File, wait_time_seconds)."""
    import time as _time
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
            _time.sleep(1)
            elapsed += 1

## Streaming over cell blocks
def _read_cells(ds: h5py.Dataset, decode, cells_first: bool, c0: int, c1: int, rows: np.ndarray) -> np.ndarray:
    """Genes `rows` (sorted indices) of cells c0:c1 (c0 on a chunk boundary) as a C-ordered genes x cells array.
    Chunks holding none of the genes are not read."""
    if decode is None:
        with _H5_LOCK:
            blk = ds[c0:c1, :].T if cells_first else ds[:, c0:c1]
        return np.ascontiguousarray(blk[rows])
    n_genes = decode.ds_shape[1] if cells_first else decode.ds_shape[0]
    cg, cc = (decode.chunks[1], decode.chunks[0]) if cells_first else decode.chunks
    dtype = decode.dtype
    bounds = np.searchsorted(rows, np.arange(0, n_genes + cg, cg))   # rows[bounds[i]:bounds[i + 1]] in chunk row i
    out = np.empty((len(rows), c1 - c0), dtype=dtype)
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

def _for_cell_blocks(ds: h5py.Dataset, cells_first: bool, n_cells: int, rows: np.ndarray, fn, combine,
                     window: int = 0) -> None:
    """fn(c0, c1, block) on consecutive cell blocks (block: genes `rows` x cells) in worker threads; combine(c0, c1,
    result) in the main thread, in block order. At most `window` blocks are pending (default 2 per thread)."""
    decode = _chunk_decoder(ds)
    cc = (ds.chunks[0] if cells_first else ds.chunks[1]) if ds.chunks else READ_BLOCK_CELLS
    step = cc * max(1, READ_BLOCK_CELLS // cc)
    threads = READ_THREADS
    if decode is not None and int(np.prod(decode.chunks)) * decode.dtype.itemsize < SMALL_CHUNK_BYTES:
        threads = min(READ_THREADS, SMALL_CHUNK_THREADS)
    def task(c0):
        c1 = min(c0 + step, n_cells)
        return c0, c1, fn(c0, c1, _read_cells(ds, decode, cells_first, c0, c1, rows))
    starts = iter(range(0, n_cells, step))
    with ThreadPoolExecutor(threads) as ex:
        pending = deque(ex.submit(task, c0) for _, c0 in zip(range(window or 2 * READ_THREADS), starts))
        while pending:
            combine(*pending.popleft().result())
            c0 = next(starts, None)
            if c0 is not None:
                pending.append(ex.submit(task, c0))

def _queue_window(n_rows: int) -> int:
    return int(max(2, min(2 * READ_THREADS, READ_QUEUE_BYTES // (8 * n_rows * READ_BLOCK_CELLS))))

def _pca_incremental(ds, cells_first: bool, n_cells: int, rows: np.ndarray, n_comps: int, chunk_size):
    """sc.pp.pca(chunked=True) read from disk: IncrementalPCA fed with the same float64 chunks of chunk_size cells
    (anndata's chunked_X), partial_fit over all chunks, then transform. Memory holds one chunk, not the matrix."""
    from sklearn.decomposition import IncrementalPCA
    chunk_size = chunk_size or ANNDATA_CHUNK_SIZE
    pca_ = IncrementalPCA(n_components=n_comps)
    x_pca = np.zeros((n_cells, n_comps), dtype=DEFAULT_NP_DTYPE)
    def one_pass(consume):
        state = {"buf": [], "n": 0, "start": 0}
        def flush(n_take):
            blk = np.concatenate(state["buf"], axis=1) if len(state["buf"]) > 1 else state["buf"][0]
            # genes x cells C order, so .T is the F-ordered cells x genes slice anndata gives (adata.X = selected.T)
            consume(state["start"], state["start"] + n_take, np.ascontiguousarray(blk[:, :n_take], dtype=DEFAULT_NP_DTYPE).T)
            state["buf"], state["n"] = ([blk[:, n_take:]] if blk.shape[1] > n_take else []), blk.shape[1] - n_take
            state["start"] += n_take
        def combine(c0, c1, blk):
            state["buf"].append(blk)
            state["n"] += blk.shape[1]
            while state["n"] >= chunk_size:
                flush(chunk_size)
        _for_cell_blocks(ds, cells_first, n_cells, rows, lambda c0, c1, b: b, combine, _queue_window(len(rows)))
        if state["n"] > 0:
            flush(state["n"])
    one_pass(lambda a, b, x: pca_.partial_fit(x))
    def put(a, b, x):
        x_pca[a:b] = pca_.transform(x)
    one_pass(put)
    return x_pca, pca_.explained_variance_, pca_.explained_variance_ratio_

def _pca_covariance(ds, cells_first: bool, n_cells: int, rows: np.ndarray, n_comps: int, zero_center: bool):
    """PCA of a large matrix from its genes x genes cross-product, summed over cell blocks (scikit-learn's
    svd_solver="covariance_eigh", which scanpy uses for out-of-core dask arrays). Two passes over the matrix, memory
    genes^2 + cells x n_comps. zero_center=False gives TruncatedSVD (uncentered) components and variances."""
    from scipy.linalg import blas, eigh
    from sklearn.utils.extmath import svd_flip
    g, n = len(rows), n_cells
    window = _queue_window(g)
    gram = np.zeros((g, g), order="F")   # upper triangle of X^T X
    colsum = np.zeros(g)
    def combine1(c0, c1, x):
        nonlocal gram
        gram = blas.dsyrk(1.0, x.T, beta=1.0, c=gram, trans=1, lower=0, overwrite_c=1)
        colsum[:] += x.sum(axis=1)
    _for_cell_blocks(ds, cells_first, n, rows, lambda c0, c1, b: b.astype(np.float64), combine1, window)
    if not np.isfinite(colsum).all():
        ErrorJSON("The input matrix contains NaN or infinite values: PCA needs finite values.")
    mean = colsum / n
    sq = gram.diagonal().copy()
    if zero_center:   # covariance: (X^T X - n mean mean^T) / (n - 1)
        gram = blas.dsyr(-float(n), mean, lower=0, a=gram, overwrite_a=1)
        gram /= n - 1
        total_var = float(np.trace(gram))
    else:             # TruncatedSVD: ratio over the summed (biased) variances of the genes
        total_var = float(np.sum(sq / n - mean * mean))
    if g <= EIGH_MAX_GENES:
        evals, evecs = eigh(gram, lower=False, subset_by_index=[g - n_comps, g - 1], driver="evr",
                            overwrite_a=True, check_finite=False)
    else:   # LAPACK reduces the whole matrix (O(genes^3)); ARPACK needs only products with its upper triangle
        from scipy.sparse.linalg import LinearOperator, eigsh
        op = LinearOperator((g, g), matvec=lambda v: blas.dsymv(1.0, gram, np.ravel(v), lower=0), dtype=np.float64)
        evals, evecs = eigsh(op, k=n_comps, which="LA", tol=0, v0=np.random.RandomState(0).uniform(-1, 1, g))
        order = np.argsort(evals)
        evals, evecs = evals[order], evecs[:, order]
    del gram
    evals, evecs = evals[::-1].copy(), evecs[:, ::-1]
    evals[evals < 0.0] = 0.0
    _, comps = svd_flip(None, np.ascontiguousarray(evecs.T), u_based_decision=False)
    shift = mean @ comps.T if zero_center else None
    x_pca = np.empty((n, n_comps), dtype=DEFAULT_NP_DTYPE)
    def combine2(c0, c1, x):
        y = x.T @ comps.T
        if shift is not None:
            y -= shift
        x_pca[c0:c1] = y
    _for_cell_blocks(ds, cells_first, n, rows, lambda c0, c1, b: b.astype(np.float64), combine2, window)
    variance = evals if zero_center else np.var(x_pca, axis=0)
    return x_pca, variance, variance / total_var

## Main PCA function
def pca(args):
    input_path = Path(args.f).resolve()
    if not input_path.is_file():
        ErrorJSON(f"Input LOOM file not found: {args.f}")

    out_dir = Path(args.o).resolve() if args.o else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    output_json_path = str(out_dir / OUTPUT_JSON_NAME) if out_dir else None

    if not args.output_meta.startswith("/"):
        ErrorJSON(f"--output_meta must start with / (e.g. /col_attrs/pca), got: {args.output_meta!r}")

    try:
        from importlib.metadata import version as _pkg_version
        tool_version = _pkg_version("scanpy")
    except ImportError:
        ErrorJSON("scanpy is not installed. Install it with: pip install scanpy")

    warnings: list[str] = []

    result: dict = {
        "parameters": {},
        "pca_sc":     {"tool": "scanpy", "tool_version": tool_version,
                       "n_pcs": args.n_pcs, "n_features": -1,
                       "variance": None, "variance_ratio": None},
        "metadata":   [],
        "wait_time":  0,
    }

    f_in, wt = _open_loom_with_retry(str(input_path), "r")
    result["wait_time"] += wt
    with f_in:
        src_path = args.input_meta
        if src_path not in f_in:
            ErrorJSON(f"Source path {src_path!r} not found in LOOM file.")
        node = f_in[src_path]
        if not isinstance(node, h5py.Dataset) or len(node.shape) != 2:
            ErrorJSON(f"Expected a 2-D dataset at {src_path}, got shape {getattr(node, 'shape', '?')}")

        s0, s1 = int(node.shape[0]), int(node.shape[1])
        ra_len = f_in[_GENE_ID_PATH].shape[0]
        ca_len = f_in[_CELL_ID_PATH].shape[0]
        # matrix stored cells x genes (else canonical genes x cells); a square matrix is genes x cells
        cells_first = s0 == ca_len and s1 == ra_len and not (s0 == ra_len and s1 == ca_len)
        n_genes, n_cells = (s1, s0) if cells_first else (s0, s1)

        # Read HVG flags if --features is provided
        if args.features:
            if args.features not in f_in:
                ErrorJSON(f"--features path {args.features!r} not found in LOOM file.")
            hvg_flags = f_in[args.features][()].astype(int).ravel()
            if len(hvg_flags) != n_genes:
                ErrorJSON(f"--features dataset length ({len(hvg_flags)}) does not match number of genes ({n_genes}).")
            feature_mask = hvg_flags == 1
            if not feature_mask.any():
                ErrorJSON("No genes selected by --features (all flags are 0).")
        else:
            feature_mask = np.ones(n_genes, dtype=bool)

        n_features   = int(feature_mask.sum())
        n_pcs_actual = min(args.n_pcs, n_features - 1, n_cells - 1)
        if n_pcs_actual < args.n_pcs:
            warnings.append(f"n_pcs capped from {args.n_pcs} to {n_pcs_actual} (min(n_features, n_cells) - 1).")

        streamed = args.chunked or n_cells >= LARGE_DATA_CELLS
        if streamed:
            # Read from disk in cell blocks: memory does not hold the matrix
            rows = np.flatnonzero(feature_mask)
            if args.chunked:
                x_pca, variance, variance_ratio = _pca_incremental(node, cells_first, n_cells, rows, n_pcs_actual,
                                                                   args.chunk_size)
            else:
                if args.svd_solver != "arpack":
                    warnings.append(f"With {n_cells:,} cells the PCA is computed exactly from the gene covariance "
                                    f"matrix: --svd_solver {args.svd_solver} and --random_state are not used.")
                x_pca, variance, variance_ratio = _pca_covariance(node, cells_first, n_cells, rows, n_pcs_actual,
                                                                  args.zero_center)
            # sc.pp.pca returns float32 coordinates (dtype="float32")
            cell_embeddings = x_pca.astype(np.float32).astype(DEFAULT_NP_DTYPE)
            del x_pca
        else:
            # Load only the selected genes, block by block, into a single float64 buffer
            # (cells x features when stored cells-first, else features x cells; same memory layout as a full read)
            selected = np.empty((n_cells, n_features) if cells_first else (n_features, n_cells), dtype=DEFAULT_NP_DTYPE)
            step = max(LOOM_CHUNK_GENES, (64 * 1024**2 // (8 * max(1, n_cells))) // LOOM_CHUNK_GENES * LOOM_CHUNK_GENES)
            j = 0
            for g0 in range(0, n_genes, step):
                g1   = min(g0 + step, n_genes)
                keep = feature_mask[g0:g1]
                k    = int(keep.sum())
                if k == 0:
                    continue
                if cells_first:
                    selected[:, j:j + k] = node[:, g0:g1][:, keep]
                else:
                    selected[j:j + k] = node[g0:g1, :][keep]
                j += k
            mat_cx = selected if cells_first else selected.T   # cells x selected genes (no copy)
            del selected

    result["parameters"] = {
        "loom_path":        str(input_path),
        "input_loom_path":  args.input_meta,
        "output_loom_path": args.output_meta,
        "method":           args.method,
        "n_pcs":            n_pcs_actual,
        "features":         args.features,
        "zero_center":      args.zero_center,
        "svd_solver":       args.svd_solver,
        "random_state":     args.random_state,
        "chunked":          args.chunked,
        "chunk_size":       args.chunk_size,
    }
    result["pca_sc"]["n_pcs"]      = n_pcs_actual
    result["pca_sc"]["n_features"] = n_features

    if not streamed:
        # Build AnnData (cells x genes), subsetting to selected features
        import anndata
        import scanpy as sc
        adata = anndata.AnnData(X=mat_cx)
        del mat_cx   # adata.X is now the only reference to the matrix

        sc.pp.pca(
            adata,
            n_comps      = n_pcs_actual,
            zero_center  = args.zero_center,
            svd_solver   = args.svd_solver,
            random_state = args.random_state,
            chunked      = False,
        )

        cell_embeddings = adata.obsm["X_pca"].astype(DEFAULT_NP_DTYPE)   # (n_cells x n_pcs)
        variance        = adata.uns["pca"]["variance"]
        variance_ratio  = adata.uns["pca"]["variance_ratio"]
        del adata

    variance       = np.asarray(variance).astype(DEFAULT_NP_DTYPE)
    variance_ratio = np.asarray(variance_ratio).astype(DEFAULT_NP_DTYPE)
    result["pca_sc"]["variance"]       = variance.tolist()
    result["pca_sc"]["variance_ratio"] = variance_ratio.tolist()

    # Append cell embeddings into the LOOM
    f_rw, wt = _open_loom_with_retry(str(input_path), "r+")
    result["wait_time"] += wt
    with f_rw:
        out_path = args.output_meta
        if out_path in f_rw or out_path.lstrip("/") in f_rw:
            warnings.append(f"Path '{out_path}' already exists and will be overwritten.")
        size_ce = _write_dataset_2d(f_rw, out_path, cell_embeddings)

    result["metadata"] = [{"name": args.output_meta, "on": "CELL", "type": "NUMERIC",
                            "nber_rows": n_pcs_actual, "nber_cols": n_cells,
                            "dataset_size": size_ce, "imported": 0}]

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
PCA Script — scanpy backend

Options:
  -f             Input LOOM file.                                            [required]
  --input_meta   Path to the scaled/normalized matrix inside the LOOM.      [required]
  --output_meta  Path where cell embeddings (cells x n_pcs) are stored.     [required]
                   Examples: /col_attrs/pca   /col_attrs/pca_1_scaled_ln
  --method       PCA method: pca                                             [required]
  -o             Output folder for output.json. [optional, default: stdout]

  -- sc.pp.pca parameters (defaults match scanpy) ---------------------------------
  --n_pcs           Number of principal components.          [default: 50]
  --features        Path to a LOOM /row_attrs/ dataset with 0/1 HVG flags
                      (e.g. /row_attrs/highly_variable). NULL = all genes.
                                                             [default: NULL]
  --no_zero_center  Disable zero-centering.                  [default: zero_center=True]
  --svd_solver      SVD solver: arpack | randomized | auto.  [default: arpack]
  --random_state    Random seed.                              [default: 0]
  --chunked         Process in chunks (memory efficient).     [default: False]
  --chunk_size      Chunk size (only used with --chunked).    [default: None]

  The matrix is read from disk in blocks of cells with --chunked (IncrementalPCA) and, from 100,000 cells, without
  it: the PCA is then computed exactly from the gene covariance matrix (scikit-learn's covariance_eigh solver), so
  --svd_solver and --random_state are not used.

  --help         Show this message and exit.
"""

def main():
    if "--help" in sys.argv:
        print(HELP_TEXT)
        sys.exit(0)

    parser = argparse.ArgumentParser(description="PCA Script (scanpy)", add_help=False)
    parser.add_argument("-f",            required=True)
    parser.add_argument("-o",            required=False, default=None)
    parser.add_argument("--input_meta",  required=True)
    parser.add_argument("--output_meta", required=True)
    parser.add_argument("--method",      required=True, choices=["pca"])
    parser.add_argument("--n_pcs",          type=int,   default=50)
    parser.add_argument("--features",       type=str,   default=None)
    parser.add_argument("--zero_center",    dest="zero_center", action="store_true",  default=True)
    parser.add_argument("--no_zero_center", dest="zero_center", action="store_false")
    parser.add_argument("--svd_solver",     type=str,   default="arpack")
    parser.add_argument("--random_state",   type=int,   default=0)
    parser.add_argument("--chunked",        action="store_true", default=False)
    parser.add_argument("--chunk_size",     type=int,   default=None)

    args = parser.parse_args()
    pca(args)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # uncaught library error: still report a displayed_error (ErrorJSON itself exits via SystemExit)
        import traceback
        traceback.print_exc(file=sys.stderr)
        ErrorJSON(f"Unexpected error: {type(e).__name__}: {e}")
