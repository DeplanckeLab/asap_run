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

## Constants
LOOM_COMPRESSION       = "gzip"
LOOM_COMPRESSION_LEVEL = 2
OUTPUT_JSON_NAME       = "output.json"

_CELL_ID_PATH = "/col_attrs/CellID"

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
def _write_dataset_1d_int(f_out: h5py.File, path: str, data: np.ndarray) -> int:
    n = len(data)
    if path in f_out:
        del f_out[path]
    grp = "/".join(path.split("/")[:-1])
    if grp:
        f_out.require_group(grp)
    ds = f_out.create_dataset(path, data=data.astype(np.int32, copy=False),
                               shape=(n,), chunks=(min(n, 1024),),
                               compression=LOOM_COMPRESSION, compression_opts=LOOM_COMPRESSION_LEVEL)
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
            _time.sleep(1)
            elapsed += 1

## Calling on one group of scored cells
PER_SAMPLE_METHODS = ("top_pct", "valley", "auto")  # threshold and top_n stay global with --sample_meta

def _call_group(valid_scores: np.ndarray, args, warnings: list) -> tuple[np.ndarray, Optional[float]]:
    """Doublet calls (boolean, aligned with valid_scores: the finite scores of the group) and the threshold used."""
    called = np.zeros(valid_scores.size, dtype=bool)
    if args.method == "threshold":
        called = valid_scores >= args.threshold
        threshold_used = float(args.threshold)
    elif args.method in ("top_n", "top_pct"):
        n_scored = int(valid_scores.size)
        if args.method == "top_n":
            n_d = min(args.n_doublets, n_scored)
        else:
            n_d = min(round(args.doublet_rate * n_scored), n_scored)
        top = np.argsort(valid_scores)[::-1][:n_d]
        called[top] = True
        # threshold_used = minimum score among called doublets
        threshold_used = float(valid_scores[top[-1]]) if n_d > 0 else None
    elif args.method == "valley":  # histogram valley detection on the observed score distribution
        from scipy.signal import find_peaks
        hist_counts, bin_edges = np.histogram(valid_scores, bins=100)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        valleys, _ = find_peaks(-hist_counts.astype(float))
        if len(valleys) > 0:
            mid = (valid_scores.max() + valid_scores.min()) / 2
            best_valley = valleys[np.argmin(np.abs(bin_centers[valleys] - mid))]
            threshold_used = float(bin_centers[best_valley])
        else:
            threshold_used = float(np.mean(valid_scores) + np.std(valid_scores))
            warnings.append("No valley found in score distribution; using mean+std fallback.")
        called = valid_scores >= threshold_used
    else:  # auto — skimage.filters.threshold_minimum, the function scrublet uses, but applied to the observed
           # scores: scrublet applies it to its simulated-doublet scores, so the cutoff can differ from scrublet's own.
        try:
            from skimage.filters import threshold_minimum
            threshold_used = float(threshold_minimum(valid_scores))
        except Exception as e_thresh:
            threshold_used = float(np.mean(valid_scores) + np.std(valid_scores))
            warnings.append(f"skimage threshold_minimum failed ({e_thresh}); using mean+std fallback.")
        called = valid_scores >= threshold_used
    return called, threshold_used

def _read_sample_codes(path: str, sample_meta: str, n_cells: int) -> tuple[list[str], np.ndarray]:
    """Sample names (sorted, as doublet.scoring.v8.py) and each cell's sample index."""
    f, _ = _open_loom_with_retry(path, "r")
    with f:
        if sample_meta not in f:
            ErrorJSON(f"Sample path {sample_meta!r} not found in LOOM file.")
        node = f[sample_meta]
        if not isinstance(node, h5py.Dataset) or node.ndim != 1 or node.shape[0] != n_cells:
            ErrorJSON(f"--sample_meta {sample_meta} must hold one value per cell ({n_cells}); found shape {getattr(node, 'shape', None)}.")
        raw = node[()]
    labels = np.array([v.decode("utf-8", errors="replace") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in raw], dtype=object)
    names, codes = np.unique(labels, return_inverse=True)
    return [str(x) for x in names], codes.astype(np.int64)

## Main calling function
def doublet_call(args):
    input_path = Path(args.f).resolve()
    if not input_path.is_file():
        ErrorJSON(f"Input LOOM file not found: {args.f}")

    out_dir = Path(args.o).resolve() if args.o else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    output_json_path = str(out_dir / OUTPUT_JSON_NAME) if out_dir else None

    warnings: list[str] = []

    result: dict = {
        "parameters":   {},
        "doublet_call": {"method": args.method, "threshold_used": None,
                         "n_doublets_called": -1, "n_singlets_called": -1,
                         "doublet_rate": None},
        "metadata":     [],
        "wait_time":    0,
    }

    # Read score from LOOM
    f_in, wt = _open_loom_with_retry(str(input_path), "r")
    result["wait_time"] += wt
    with f_in:
        score_path = args.input_score_meta
        if score_path not in f_in:
            ErrorJSON(f"Score path {score_path!r} not found in LOOM file.")
        scores  = f_in[score_path][()].astype(np.float64).ravel()
        ca_len  = f_in[_CELL_ID_PATH].shape[0]

    n_cells = len(scores)
    if n_cells != ca_len:
        ErrorJSON(f"Score length ({n_cells}) does not match cell count ({ca_len}).")

    # Cells without a score (NaN/inf, e.g. an imported score with missing cells) are never called doublets
    # and are left out of the threshold detection.
    scored     = np.isfinite(scores)
    scored_idx = np.flatnonzero(scored)
    n_scored   = int(scored_idx.size)
    if n_scored == 0:
        ErrorJSON(f"Score path {args.input_score_meta!r} has no finite values; cannot call doublets.")
    if n_scored < n_cells:
        warnings.append(f"{n_cells - n_scored} cells have no score (NaN) and were called singlets.")
    valid_scores = scores[scored_idx]

    # Apply threshold strategy
    calls = np.zeros(n_cells, dtype=np.int32)
    samples_out = None
    if args.sample_meta and args.method in PER_SAMPLE_METHODS:
        # Scores computed per sample (doublet.scoring --sample_meta) are called per sample too: each sample gets its own
        # threshold (valley, auto) or its own top fraction (top_pct).
        names, codes = _read_sample_codes(str(input_path), args.sample_meta, n_cells)
        samples_out = []
        for k, name in enumerate(names):
            idx = scored_idx[codes[scored_idx] == k]
            n_k = int(np.sum(codes == k))
            if idx.size == 0:
                warnings.append(f"Sample {name!r}: no cell has a score; none was called a doublet.")
                thr_k = None
            else:
                sample_warnings: list[str] = []
                called, thr_k = _call_group(scores[idx], args, sample_warnings)
                calls[idx[called]] = 1
                warnings.extend(f"Sample {name!r}: {w}" for w in sample_warnings)
            if thr_k is not None and not np.isfinite(thr_k):
                thr_k = None
            n_d = int(calls[codes == k].sum())
            samples_out.append({"sample": name, "n_cells": n_k, "n_scored": int(idx.size), "threshold_used": thr_k,
                                "n_doublets_called": n_d, "doublet_rate": round(n_d / n_k, 6) if n_k else None})
        threshold_used = None   # one threshold per sample (in "samples")
    else:
        called, threshold_used = _call_group(valid_scores, args, warnings)
        calls[scored_idx[called]] = 1

    if threshold_used is not None and not np.isfinite(threshold_used):
        threshold_used = None  # keep output.json valid JSON (no bare NaN)

    n_doublets = int(calls.sum())
    n_singlets = n_cells - n_doublets
    doublet_rate_actual = round(n_doublets / n_cells, 6)

    result["parameters"] = {
        "loom_path":              str(input_path),
        "input_score_loom_path":  args.input_score_meta,
        "output_call_loom_path":  args.output_call_meta,
        "method":                 args.method,
        "threshold":              args.threshold,
        "n_doublets":             args.n_doublets,
        "doublet_rate":           args.doublet_rate,   # null unless user explicitly passed --doublet_rate
    }
    if args.sample_meta:
        result["parameters"]["sample_loom_path"] = args.sample_meta
    result["doublet_call"]["threshold_used"]    = threshold_used
    result["doublet_call"]["n_doublets_called"] = n_doublets
    result["doublet_call"]["n_singlets_called"] = n_singlets
    result["doublet_call"]["doublet_rate"]      = doublet_rate_actual
    if samples_out is not None:
        result["doublet_call"]["samples"]       = samples_out

    # Write binary call to LOOM
    f_rw, wt = _open_loom_with_retry(str(input_path), "r+")
    result["wait_time"] += wt
    with f_rw:
        out_path = args.output_call_meta
        if out_path in f_rw or out_path.lstrip("/") in f_rw:
            warnings.append(f"Path '{out_path}' already exists and will be overwritten.")
        size_call = _write_dataset_1d_int(f_rw, out_path, calls)

    # ASAP CELL vectors are 1 x n_cells (cells are columns).
    result["metadata"] = [{"name": args.output_call_meta, "on": "CELL", "type": "INTEGER",
                            "nber_rows": 1, "nber_cols": n_cells,
                            "dataset_size": size_call, "imported": 0}]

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
Doublet Call Script (Python)

Re-calls doublets from a pre-computed doublet score saved in a LOOM file.
Tool-agnostic: works with scores from DoubletFinder, scrublet, or any other tool.

Five strategies (--method):
  threshold   Score >= --threshold → Doublet.   Requires --threshold.
  top_n       Top --n_doublets cells → Doublet. Requires --n_doublets.
  top_pct     Top --doublet_rate fraction.      Requires --doublet_rate.
  valley      Threshold at the histogram valley closest to the middle of
              the observed score range.
  auto        Threshold from skimage threshold_minimum on the observed
              scores. Scrublet uses the same function but on its simulated
              doublet scores, so the cutoff can differ from scrublet's.

Cells with a missing (NaN) score are never called doublets.

With --sample_meta (the sample column the scores were computed with,
doublet.scoring --sample_meta), top_pct, valley and auto are applied to each
sample on its own (one threshold per sample, listed in doublet_call.samples);
threshold and top_n stay global.

Options:
  -f                     Input LOOM file.                                   [required]
  --input_score_meta     Path to the doublet score in /col_attrs/.          [required]
                           Example: /col_attrs/doublet_score_scr
  --output_call_meta     Path in /col_attrs/ for the new binary call.       [required]
                           Example: /col_attrs/doublet_call_scr_t02
  --method               threshold | top_n | top_pct | valley | auto        [required]
  -o                     Output folder for output.json. [optional: stdout]

  -- Parameters (method-specific) ─────────────────────────────────────────────
  --threshold            Fixed threshold (method=threshold).
  --n_doublets           Number of doublets to call (method=top_n).
  --doublet_rate         Fraction of scored cells to call as doublets (method=top_pct).
  --sample_meta          Path in /col_attrs/ naming the sample of each cell.  [optional]

  --help                 Show this message and exit.

Output JSON doublet_call block:
  threshold_used   float  — actual score cutoff applied
                             threshold: the value passed
                             top_n / top_pct: min score among called doublets
                             valley / auto: detected cutoff (null if none)
  doublet_rate     float  — actual fraction of cells called as doublets
"""

def main():
    if "--help" in sys.argv:
        print(HELP_TEXT)
        sys.exit(0)

    parser = argparse.ArgumentParser(description="Doublet Call Script", add_help=False)
    parser.add_argument("-f",                  required=True)
    parser.add_argument("-o",                  required=False, default=None)
    parser.add_argument("--input_score_meta",  required=True)
    parser.add_argument("--output_call_meta",  required=True)
    parser.add_argument("--method",            required=True, choices=["threshold", "top_n", "top_pct", "valley", "auto"])
    parser.add_argument("--threshold",         type=float, default=None)
    parser.add_argument("--n_doublets",        type=int,   default=None)
    parser.add_argument("--doublet_rate",      type=float, default=None)
    parser.add_argument("--sample_meta",       default=None)

    args = parser.parse_args()

    if args.method == "threshold" and args.threshold is None:
        ErrorJSON("--threshold is required when --method=threshold.")
    if args.method == "top_n" and args.n_doublets is None:
        ErrorJSON("--n_doublets is required when --method=top_n.")
    if args.method == "top_pct" and args.doublet_rate is None:
        ErrorJSON("--doublet_rate is required when --method=top_pct.")

    doublet_call(args)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # uncaught library error: still report a displayed_error (ErrorJSON itself exits via SystemExit)
        import traceback
        traceback.print_exc(file=sys.stderr)
        ErrorJSON(f"Unexpected error: {type(e).__name__}: {e}")
