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
import h5py
import numpy as np
from pathlib import Path
from typing import Any, Optional

DEFAULT_NP_DTYPE       = np.float64
LOOM_COMPRESSION       = "gzip"
LOOM_COMPRESSION_LEVEL = 2
LOOM_DTYPE             = "float64"
OUTPUT_JSON_NAME       = "output.json"
_CELL_ID_PATH = "/col_attrs/CellID"
_GENE_ID_PATH = "/row_attrs/_StableID"
# asap_web's large-dataset gate (Basic.large_dataset?): from this many cells, --sample_meta is required.
LARGE_DATASET_MIN_CELLS = 100_000
READ_BLOCK_BYTES        = 64 * 1024**2  # dense size of one block of cells read from the Loom
MAX_SAMPLE_WORKERS      = 4             # samples scored at once (peak RAM ~ workers x the largest sample)
SCRATCH_FLUSH_NNZ       = 32 * 1024**2  # non-zeros buffered in RAM before they are appended to the per-sample scratch
SCRATCH_CHUNK           = 1024**2       # chunk length of the scratch datasets

class ScoreError(Exception):
    """A failure scoring one matrix; reported with ErrorJSON by the caller (never raised out of a pool worker as exit)."""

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

def _json_default(obj: Any):
    if isinstance(obj, np.bool_):    return bool(obj)
    if isinstance(obj, np.integer):  return int(obj)
    if isinstance(obj, np.floating): return float(obj)
    if isinstance(obj, np.ndarray):  return obj.tolist()
    return str(obj)

def _write_1d_float(f_out: h5py.File, path: str, data: np.ndarray) -> int:
    n = len(data)
    if path in f_out: del f_out[path]
    grp = "/".join(path.split("/")[:-1])
    if grp: f_out.require_group(grp)
    ds = f_out.create_dataset(path, data=data.astype(LOOM_DTYPE, copy=False), shape=(n,),
                               chunks=(min(n, 1024),), compression=LOOM_COMPRESSION, compression_opts=LOOM_COMPRESSION_LEVEL)
    return int(ds.id.get_storage_size())

def _write_1d_int(f_out: h5py.File, path: str, data: np.ndarray) -> int:
    n = len(data)
    if path in f_out: del f_out[path]
    grp = "/".join(path.split("/")[:-1])
    if grp: f_out.require_group(grp)
    ds = f_out.create_dataset(path, data=data.astype(np.int32, copy=False), shape=(n,),
                               chunks=(min(n, 1024),), compression=LOOM_COMPRESSION, compression_opts=LOOM_COMPRESSION_LEVEL)
    return int(ds.id.get_storage_size())

def _open_loom_with_retry(path: str, mode: str, max_wait: int = 14400) -> tuple:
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
            _time.sleep(1); elapsed += 1

def _cells_per_block(node: h5py.Dataset, cells_first: bool, n_genes: int) -> int:
    """Cells read per block: about READ_BLOCK_BYTES dense, a multiple of the chunk length along the cell axis (a chunk is
    then decompressed once)."""
    chunk = int(node.chunks[0 if cells_first else 1]) if node.chunks else 64
    return max(chunk, READ_BLOCK_BYTES // (max(1, n_genes) * node.dtype.itemsize) // chunk * chunk)

def _read_block(node: h5py.Dataset, cells_first: bool, c0: int, c1: int):
    """Cells c0:c1 as a cells x genes CSR matrix."""
    from scipy import sparse
    if cells_first:
        return sparse.csr_matrix(node[c0:c1, :])
    # Same arrays as csr_matrix(block.T), which reads the block column-wise: 2-4x slower, worst for 1024 or 2048 cells.
    return sparse.csc_matrix(node[:, c0:c1]).T

def _check_counts(first_cells, n_genes: int) -> None:
    """Scrublet needs raw counts: checked on the first 100 cells (non-negative, not all tiny floats)."""
    sample = first_cells[:100, :].toarray() if hasattr(first_cells, 'toarray') else first_cells[:100, :]
    if sample.min() < 0:
        ErrorJSON(f"--input_meta appears to contain negative values (min={sample.min():.3f}). "
                  f"Scrublet requires raw integer counts, not normalized or scaled data. "
                  f"Use the raw count matrix (e.g. /matrix).")
    if sample.max() < 1 and n_genes > 100:
        ErrorJSON(f"--input_meta values are all < 1 (max={sample.max():.4f}). "
                  f"Scrublet requires raw integer counts, not normalized data. "
                  f"Use the raw count matrix (e.g. /matrix).")

def _score_matrix(scr, counts_matrix, args, no_threshold_ok: bool = False) -> dict:
    """Scrublet on one cells x genes matrix (all the cells, or one sample): scores, calls and their statistics.
    Raises ScoreError for the failures the user can fix. no_threshold_ok (one sample of --sample_meta): without an
    automatic threshold and --doublet_rate, the cells keep their scores and none is called (no_threshold: True)."""
    n_cells, n_genes = (int(x) for x in counts_matrix.shape)
    warnings: list[str] = []
    # Expected doublet rate
    if args.doublet_rate is not None:
        expected_dr, doublet_rate_auto = args.doublet_rate, False
    else:
        expected_dr, doublet_rate_auto = min((0.8 * n_cells) / 100000, 0.10), True
    nExp = round(expected_dr * n_cells)

    # Run Scrublet. Its PCA (arpack) needs n_pcs < min(n_cells, n_genes kept by its variability filter).
    n_pcs = args.n_pcs
    if n_pcs >= min(n_cells, n_genes):
        n_pcs = min(n_cells, n_genes) - 1
        warnings.append(f"--n_pcs ({args.n_pcs}) capped to {n_pcs} (must be < min(n_cells, n_genes)).")
    if n_pcs < 1:
        raise ScoreError(f"Too few cells or genes for Scrublet ({n_cells} cells x {n_genes} genes).")
    scrub = scr.Scrublet(counts_matrix, expected_doublet_rate=expected_dr, random_state=args.random_state)
    try:
        doublet_scores, predicted_doublets_auto = scrub.scrub_doublets(n_prin_comps=n_pcs, verbose=False)
    except ValueError as e:
        # The gene filter left too few genes for n_pcs: retry once on a fresh object with the largest valid n_pcs
        n_kept = len(getattr(scrub, "_gene_filter", []))
        max_pcs = min(n_cells, n_kept) - 1
        if "n_components" not in str(e) or max_pcs < 1 or max_pcs >= n_pcs:
            raise
        warnings.append(f"--n_pcs ({n_pcs}) capped to {max_pcs}: Scrublet kept only {n_kept} variable genes.")
        n_pcs = max_pcs
        scrub = scr.Scrublet(counts_matrix, expected_doublet_rate=expected_dr, random_state=args.random_state)
        doublet_scores, predicted_doublets_auto = scrub.scrub_doublets(n_prin_comps=n_pcs, verbose=False)
    doublet_scores = np.array(doublet_scores, dtype=DEFAULT_NP_DTYPE)

    # Scrublet returns None (and never sets threshold_) when it cannot find an automatic threshold
    # (e.g. unimodal simulated-score histogram, common for small or homogeneous samples)
    no_threshold = False
    if predicted_doublets_auto is None or not hasattr(scrub, "threshold_"):
        if args.doublet_rate is None:
            if not no_threshold_ok:
                raise ScoreError("Scrublet could not determine an automatic doublet-score threshold for this dataset "
                                 "(the simulated doublet scores are not bimodal). Please set --doublet_rate to call the top-scoring cells instead.")
            no_threshold = True   # as scrublet's call_doublets: scores kept, no cell called
        else:
            warnings.append("Scrublet could not determine an automatic threshold; doublets were called from --doublet_rate only.")
        threshold_auto, auto_n_doublets = None, None
    else:
        threshold_auto  = float(scrub.threshold_)
        auto_n_doublets = int(np.sum(predicted_doublets_auto))

    # Calling strategy: auto-threshold by default; --doublet_rate overrides with top-N
    if args.doublet_rate is not None:
        # Override: call exactly nExp top-scoring cells as doublets
        calls = np.zeros(n_cells, dtype=np.int32)
        top_idx = np.argsort(doublet_scores)[::-1][:nExp]
        calls[top_idx] = 1
        threshold_used = float(doublet_scores[top_idx[-1]]) if nExp > 0 else None   # lowest score among the called cells
    elif no_threshold:
        calls = np.zeros(n_cells, dtype=np.int32)
        threshold_used = None
    else:
        # Default: use scrublet's auto-threshold
        calls = predicted_doublets_auto.astype(np.int32)
        threshold_used = threshold_auto
    return {"n_cells": n_cells, "expected_dr": expected_dr, "doublet_rate_auto": doublet_rate_auto, "nExp": nExp,
            "n_pcs": n_pcs, "scores": doublet_scores, "calls": calls, "threshold_auto": threshold_auto,
            "auto_n_doublets": auto_n_doublets, "threshold_used": threshold_used, "no_threshold": no_threshold,
            "warnings": warnings}

## Per-sample scoring (--sample_meta)

def _read_sample_codes(f_in: h5py.File, path: str, n_cells: int) -> tuple[list[str], np.ndarray]:
    """Sample names (sorted) and each cell's sample index, from a /col_attrs/ dataset with one value per cell."""
    if path not in f_in:
        ErrorJSON(f"Sample path {path!r} not found in LOOM file.")
    node = f_in[path]
    if not isinstance(node, h5py.Dataset) or node.ndim != 1 or node.shape[0] != n_cells:
        ErrorJSON(f"--sample_meta {path} must hold one value per cell ({n_cells}); found shape {getattr(node, 'shape', None)}.")
    raw = node[()]
    labels = np.array([v.decode("utf-8", errors="replace") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in raw], dtype=object)
    names, codes = np.unique(labels, return_inverse=True)
    return [str(x) for x in names], codes.astype(np.int64)

def _write_sample_scratch(node: h5py.Dataset, cells_first: bool, n_cells: int, n_genes: int, codes: np.ndarray,
                          n_samples: int, scratch_path: str, n_genes_check: int) -> None:
    """One pass over the Loom: each block of cells is split by sample and appended to that sample's CSR rows in an HDF5
    scratch file (s<k>/data, indices, indptr), so that each sample can then be read on its own, whatever the cell order."""
    step = _cells_per_block(node, cells_first, n_genes)
    row_nnz: list[list[np.ndarray]] = [[] for _ in range(n_samples)]
    buf_data: list[list[np.ndarray]] = [[] for _ in range(n_samples)]
    buf_ind: list[list[np.ndarray]] = [[] for _ in range(n_samples)]
    with h5py.File(scratch_path, "w") as sf:
        dsets = []
        for k in range(n_samples):
            g = sf.create_group(f"s{k}")
            dsets.append((g.create_dataset("data", shape=(0,), maxshape=(None,), dtype=node.dtype, chunks=(SCRATCH_CHUNK,)),
                          g.create_dataset("indices", shape=(0,), maxshape=(None,), dtype=np.int32, chunks=(SCRATCH_CHUNK,))))

        def flush() -> None:
            for k in range(n_samples):
                if not buf_data[k]:
                    continue
                d, i = np.concatenate(buf_data[k]), np.concatenate(buf_ind[k])
                ds_d, ds_i = dsets[k]
                n0 = ds_d.shape[0]
                ds_d.resize((n0 + d.size,)); ds_i.resize((n0 + d.size,))
                ds_d[n0:] = d; ds_i[n0:] = i
                buf_data[k].clear(); buf_ind[k].clear()

        buffered = 0
        for c0 in range(0, n_cells, step):
            c1 = min(c0 + step, n_cells)
            block = _read_block(node, cells_first, c0, c1)
            if c0 == 0:
                _check_counts(block, n_genes_check)
            bc = codes[c0:c1]
            order = np.argsort(bc, kind="stable")    # rows grouped by sample, file order kept within a sample
            block = block[order]
            bounds = np.searchsorted(bc[order], np.arange(n_samples + 1))
            indptr = block.indptr
            for k in np.flatnonzero(np.diff(bounds)):
                a, b = bounds[k], bounds[k + 1]
                p0, p1 = indptr[a], indptr[b]
                buf_data[k].append(block.data[p0:p1])
                buf_ind[k].append(block.indices[p0:p1].astype(np.int32, copy=False))
                row_nnz[k].append(np.diff(indptr[a:b + 1]))
                buffered += int(p1 - p0)
            if buffered >= SCRATCH_FLUSH_NNZ:
                flush(); buffered = 0
        flush()
        for k in range(n_samples):
            nnz = np.concatenate(row_nnz[k]) if row_nnz[k] else np.zeros(0, dtype=np.int64)
            sf[f"s{k}"].create_dataset("indptr", data=np.concatenate(([0], np.cumsum(nnz, dtype=np.int64))))

def _load_sample(scratch_path: str, k: int, n_genes: int):
    """Sample k as a cells x genes CSC matrix (what the whole-dataset path builds from its subset)."""
    from scipy import sparse
    with h5py.File(scratch_path, "r") as sf:
        g = sf[f"s{k}"]
        indptr, data, indices = g["indptr"][()], g["data"][()], g["indices"][()]
    return sparse.csr_matrix((data, indices, indptr), shape=(indptr.size - 1, n_genes)).tocsc()

_WORKER: dict = {}

def _worker_init(scratch_path: str, n_genes: int, args, threads: int) -> None:
    from threadpoolctl import threadpool_limits
    import scrublet as scr
    _WORKER.update(scratch_path=scratch_path, n_genes=n_genes, args=args, scr=scr,
                   limits=threadpool_limits(limits=threads))

def _worker_score(k: int) -> tuple:
    """Score sample k in a pool worker: (k, result, None) or (k, None, error message); never exits the worker."""
    try:
        m = _load_sample(_WORKER["scratch_path"], k, _WORKER["n_genes"])
        return k, _score_matrix(_WORKER["scr"], m, _WORKER["args"], no_threshold_ok=True), None
    except ScoreError as e:
        return k, None, str(e)
    except Exception as e:
        import traceback
        traceback.print_exc(file=sys.stderr)
        return k, None, f"{type(e).__name__}: {e}"

def _score_samples(scr, scratch_path: str, n_genes: int, sizes: np.ndarray, args) -> list:
    """Score every sample, the largest first, in at most MAX_SAMPLE_WORKERS processes (one fresh process per sample, so
    peak RAM follows the largest samples, not the dataset). Returns one result (or error message) per sample."""
    n_samples = len(sizes)
    n_threads = int(_os.environ.get("OMP_NUM_THREADS", "1"))
    n_workers = max(1, min(MAX_SAMPLE_WORKERS, n_samples, n_threads))
    order = [int(k) for k in np.argsort(-sizes, kind="stable")]
    out: list = [None] * n_samples
    if n_workers == 1:
        _worker_init(scratch_path, n_genes, args, n_threads)
        for k in order:
            out[k] = _worker_score(k)
        return out
    from multiprocessing import get_context
    with get_context("fork").Pool(n_workers, initializer=_worker_init, maxtasksperchild=1,
                                  initargs=(scratch_path, n_genes, args, max(1, n_threads // n_workers))) as pool:
        for res in pool.imap_unordered(_worker_score, order):
            out[res[0]] = res
    return out

def doublet_score(args):
    input_path = Path(args.f).resolve()
    if not input_path.is_file():
        ErrorJSON(f"Input LOOM file not found: {args.f}")

    out_dir = Path(args.o).resolve() if args.o else None
    if out_dir: out_dir.mkdir(parents=True, exist_ok=True)
    output_json_path = str(out_dir / OUTPUT_JSON_NAME) if out_dir else None
    try:
        import os as _os
        _os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        _os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
        import scrublet as scr
        from importlib.metadata import version as _pkg_version
        tool_version = _pkg_version("scrublet")
    except ImportError:
        ErrorJSON("scrublet is not installed. Install it with: pip install scrublet")

    warnings: list[str] = []

    result: dict = {
        "parameters":    {},
        "doublet_score": {"tool": "scrublet", "tool_version": tool_version,
                          "doublet_rate_auto": False,
                          "threshold_auto": None, "threshold_auto_n_doublets": -1,
                          "threshold_used": None, "nExp": -1,
                          "n_doublets_called": -1, "n_singlets_called": -1},
        "metadata":      [],
        "wait_time":     0,
    }

    # Read count matrix
    sample_names, codes, scratch_path = None, None, None
    f_in, wt = _open_loom_with_retry(str(input_path), "r")
    result["wait_time"] += wt
    try:
        with f_in:
            src_path = args.input_meta
            if src_path not in f_in:
                ErrorJSON(f"Source path {src_path!r} not found in LOOM file.")
            node = f_in[src_path]
            if not isinstance(node, h5py.Dataset) or len(node.shape) != 2:
                ErrorJSON(f"Expected a 2-D dataset at {src_path}.")

            ca_len = f_in[_CELL_ID_PATH].shape[0]
            s0, s1 = int(node.shape[0]), int(node.shape[1])

            # Scrublet needs cells × genes (dense or sparse). Build the sparse matrix one block of cells at a time
            # so the dense matrix is never held in memory. Orientation detection: compare s0/s1 against n_cells
            from scipy import sparse
            cells_first = s0 == ca_len   # Python-written: on-disk (n_cells, n_genes); R-written: (n_genes, n_cells) due to hdf5r transpose
            n_cells, n_genes = (s0, s1) if cells_first else (s1, s0)
            if args.sample_meta:
                sample_names, codes = _read_sample_codes(f_in, args.sample_meta, n_cells)
            elif n_cells >= LARGE_DATASET_MIN_CELLS:
                ErrorJSON(f"This dataset has {n_cells:,} cells. From {LARGE_DATASET_MIN_CELLS:,} cells, doublets are detected "
                          f"in each capture separately (doublets only form between cells captured together): in the "
                          f"\"Sample (capture)\" field, choose the cell metadata naming the 10x channel of each cell (often "
                          f"the sample or batch column) and run again.")
            if sample_names is None:
                step = _cells_per_block(node, cells_first, n_genes)
                parts = [_read_block(node, cells_first, c0, min(c0 + step, n_cells)) for c0 in range(0, n_cells, step)]
                counts_matrix = sparse.vstack(parts, format="csc") if parts else sparse.csc_matrix((n_cells, n_genes), dtype=node.dtype)
                del parts
            else:
                scratch_dir = out_dir if out_dir else input_path.parent
                scratch_path = str(scratch_dir / f".doublet_scoring_samples.{_os.getpid()}.h5")
                _write_sample_scratch(node, cells_first, n_cells, n_genes, codes, len(sample_names), scratch_path, n_genes)

        result["parameters"] = {
            "loom_path":               str(input_path),
            "input_loom_path":         args.input_meta,
            "output_score_loom_path":  args.output_score_meta,
            "output_call_loom_path":   args.output_call_meta,
            "method":                  args.method,
            "n_pcs":                   args.n_pcs,
            "expected_doublet_rate":   args.doublet_rate,
            "random_state":            args.random_state,
        }

        if sample_names is None:
            # Validate input looks like raw counts (non-negative, not all tiny floats)
            _check_counts(counts_matrix, n_genes)
            try:
                res = _score_matrix(scr, counts_matrix, args)
            except ScoreError as e:
                ErrorJSON(str(e))
            del counts_matrix
            warnings.extend(res["warnings"])
            doublet_scores, calls = res["scores"], res["calls"]
            result["parameters"]["expected_doublet_rate"] = res["expected_dr"]
            result["parameters"]["n_pcs"]                 = res["n_pcs"]
            result["doublet_score"]["doublet_rate_auto"]  = res["doublet_rate_auto"]
            result["doublet_score"]["nExp"]               = res["nExp"]
            result["doublet_score"]["threshold_auto"]            = res["threshold_auto"]
            result["doublet_score"]["threshold_auto_n_doublets"] = res["auto_n_doublets"]
            result["doublet_score"]["threshold_used"]            = res["threshold_used"]
        else:
            # Doublets form within one capture (10x channel): each sample is scored on its own (own expected rate, PCA, kNN and
            # threshold), then scores and calls are put back in cell order.
            sizes = np.bincount(codes, minlength=len(sample_names))
            per_sample = _score_samples(scr, scratch_path, n_genes, sizes, args)
            errors = [f"sample {sample_names[k]!r} ({int(sizes[k]):,} cells): {msg}" for k, _r, msg in per_sample if msg]
            if errors:
                ErrorJSON(f"Scrublet failed on {len(errors)} of {len(sample_names)} samples of {args.sample_meta}: "
                          + "; ".join(errors[:5]) + ("; ..." if len(errors) > 5 else ""))
            doublet_scores = np.empty(n_cells, dtype=DEFAULT_NP_DTYPE)
            calls = np.zeros(n_cells, dtype=np.int32)
            samples_out = []
            for k, name in enumerate(sample_names):
                r = per_sample[k][1]
                idx = np.flatnonzero(codes == k)
                doublet_scores[idx] = r["scores"]
                calls[idx] = r["calls"]
                warnings.extend(f"Sample {name!r}: {w}" for w in r["warnings"])
                n_d = int(r["calls"].sum())
                samples_out.append({"sample": name, "n_cells": r["n_cells"], "expected_doublet_rate": r["expected_dr"],
                                    "nExp": r["nExp"], "n_pcs": r["n_pcs"], "threshold_auto": r["threshold_auto"],
                                    "threshold_auto_n_doublets": r["auto_n_doublets"],
                                    "threshold_used": r["threshold_used"], "n_doublets_called": n_d,
                                    "doublet_rate": round(n_d / r["n_cells"], 6)})
            no_thr = [k for k in range(len(sample_names)) if per_sample[k][1]["no_threshold"]]
            if no_thr:
                names = ", ".join(repr(sample_names[k]) for k in no_thr[:10]) + (", ..." if len(no_thr) > 10 else "")
                rates = sorted({per_sample[k][1]["expected_dr"] for k in no_thr})
                rate_txt = f"{rates[0]:.1%}" if len(rates) == 1 else f"{rates[0]:.1%} to {rates[-1]:.1%}"
                warnings.append(f"Scrublet could not determine an automatic doublet-score threshold in {len(no_thr)} of "
                                f"{len(sample_names)} samples ({names}): their cells were scored but none was called a "
                                f"doublet. To call the top-scoring cells of every sample, set the expected doublet rate "
                                f"(--doublet_rate; the 10x estimate for these samples is {rate_txt}).")
            auto_counts = [s["threshold_auto_n_doublets"] for s in samples_out]
            result["parameters"]["sample_loom_path"] = args.sample_meta
            result["parameters"]["n_samples"]        = len(sample_names)
            result["doublet_score"]["doublet_rate_auto"] = args.doublet_rate is None
            result["doublet_score"]["nExp"]              = int(sum(s["nExp"] for s in samples_out))
            result["doublet_score"]["threshold_auto_n_doublets"] = None if None in auto_counts else int(sum(auto_counts))
            result["doublet_score"]["samples"]           = samples_out
    finally:
        if scratch_path and _os.path.exists(scratch_path):
            _os.remove(scratch_path)

    n_doublets_called = int(calls.sum())
    result["doublet_score"]["doublet_rate"]      = round(n_doublets_called / n_cells, 6)
    result["doublet_score"]["n_doublets_called"] = n_doublets_called
    result["doublet_score"]["n_singlets_called"] = int(n_cells - n_doublets_called)

    # Write to LOOM
    f_rw, wt = _open_loom_with_retry(str(input_path), "r+")
    result["wait_time"] += wt
    with f_rw:
        for p in [args.output_score_meta, args.output_call_meta]:
            if p in f_rw or p.lstrip("/") in f_rw:
                warnings.append(f"Path '{p}' already exists and will be overwritten.")
        size_score = _write_1d_float(f_rw, args.output_score_meta, doublet_scores)
        size_call  = _write_1d_int(f_rw,   args.output_call_meta,  calls)

    # ASAP CELL vectors are 1 x n_cells (cells are columns).
    result["metadata"] = [
        {"name": args.output_score_meta, "on": "CELL", "type": "NUMERIC",  "nber_rows": 1, "nber_cols": n_cells, "dataset_size": size_score, "imported": 0},
        {"name": args.output_call_meta,  "on": "CELL", "type": "INTEGER",  "nber_rows": 1, "nber_cols": n_cells, "dataset_size": size_call,  "imported": 0},
    ]

    if warnings: result["warnings"] = warnings

    json_str = json.dumps(result, default=_json_default, ensure_ascii=False, separators=(",", ":"))
    if output_json_path:
        with open(output_json_path, "w", encoding="utf-8") as fj: fj.write(json_str)
    else:
        print(json_str)

HELP_TEXT = """
Doublet Score Script — scrublet backend

Reads a raw count matrix, runs scrublet, writes score + binary call into LOOM.

Default calling uses scrublet's auto-threshold. Use --doublet_rate to override
with top-N calling (more robust when auto-threshold is unreliable).

Options:
  -f                     Input LOOM file.                                   [required]
  --input_meta           Path to the raw count matrix.                      [required]
  --output_score_meta    Path for doublet score in /col_attrs/.             [required]
  --output_call_meta     Path for binary call (0/1) in /col_attrs/.         [required]
  --method               scrublet                                            [required]
  -o                     Output folder for output.json and plots. [optional]

  --n_pcs                PCs for scrublet.                    [default: 30]
  --doublet_rate         Override auto-threshold: call top X fraction
                           of cells as doublets.              [default: None → auto]
  --random_state         Random seed.                         [default: 42]
  --sample_meta          Path in /col_attrs/ naming the capture (10x channel) of each cell
                           of each cell. Each sample is scored on its own
                           (own expected rate, PCA, neighbours, threshold) and
                           the results are put back in cell order. A sample
                           without an automatic threshold keeps its scores and
                           gets no doublet call (a warning names it). Required
                           from 100,000 cells.                [default: None → all cells together]

  --help                 Show this message and exit.
"""

def main():
    if "--help" in sys.argv:
        print(HELP_TEXT); sys.exit(0)

    parser = argparse.ArgumentParser(description="Doublet Score Script (scrublet)", add_help=False)
    parser.add_argument("-f",                     required=True)
    parser.add_argument("-o",                     required=False, default=None)
    parser.add_argument("--input_meta",           required=True)
    parser.add_argument("--output_score_meta",    required=True)
    parser.add_argument("--output_call_meta",     required=True)
    parser.add_argument("--method",               required=True, choices=["scrublet"])
    parser.add_argument("--n_pcs",                type=int,   default=30)
    parser.add_argument("--doublet_rate",         type=float, default=None)
    parser.add_argument("--random_state",         type=int,   default=42)
    parser.add_argument("--sample_meta",          default=None)

    args = parser.parse_args()
    doublet_score(args)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # uncaught library error: still report a displayed_error (ErrorJSON itself exits via SystemExit)
        import traceback
        traceback.print_exc(file=sys.stderr)
        ErrorJSON(f"Unexpected error: {type(e).__name__}: {e}")
