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
import math
import sys
from concurrent.futures import ThreadPoolExecutor
import h5py
import numpy as np
from pathlib import Path
from typing import Any, Optional

## Constants (matching parse_v8 / normalize conventions)
DEFAULT_NP_DTYPE       = np.float64  # in-memory computation precision (always float64)
LOOM_CHUNK_GENES       = 64
LOOM_CHUNK_CELLS       = 64
LOOM_COMPRESSION       = "gzip"
LOOM_COMPRESSION_LEVEL = 2
LOOM_DTYPE             = "float64"  # on-disk precision: "float32" or "float64"
OUTPUT_JSON_NAME       = "output.json"

_CELL_ID_PATH = "/col_attrs/CellID"
_GENE_ID_PATH = "/row_attrs/_StableID"

## Error handling (same pattern as parse_v8.py)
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

## JSON serializer (handles numpy scalars, same as parse_v8.py)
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

## Block helpers (bounded RAM: the matrix is never held in memory as a whole)
BLOCK_BYTES = 64 * 1024**2  # target size of one float64 block

def _block_len(other_dim: int, chunk: int) -> int:
    """Block length so that one float64 (block x other_dim) slab stays near BLOCK_BYTES; a multiple of the loom chunk."""
    n = BLOCK_BYTES // (8 * max(1, other_dim))
    return max(chunk, n // chunk * chunk)

# Genes are read in bands of whole input chunks along the gene axis (each stored chunk is inflated once), decoded in
# READ_THREADS threads. sc.pp.scale runs per gene, so each band is cut into blocks of genes scaled in parallel threads
# (numpy releases the GIL); output chunks are deflated in the same threads and stored with write_direct_chunk (same
# values and filter as h5py's gzip filter, which runs single-threaded inside HDF5).
READ_BAND_GENES = 1024   # genes per band (whole chunks along the gene axis)
READ_THREADS    = max(1, min(16, int(_os.environ["OMP_NUM_THREADS"])))  # chunks decoded / blocks scaled in parallel
SCALE_MEM_BYTES = 16 * 1024**3   # RAM for the float64 blocks being scaled at once (about 2 copies per block)

# Whole-chunk reads and writes from worker threads, under h5py's own global lock (loom_chunks.py).
from loom_chunks import H5_LOCK as _H5_LOCK, chunk_decoder as _chunk_decoder, deflate_chunks as _deflate_chunks, write_chunks as _write_chunks

def _read_gene_band(ds: h5py.Dataset, decode, cells_first: bool, g0: int, g1: int, pool) -> np.ndarray:
    """Genes g0:g1 (g0 on a chunk boundary), every cell, in the stored orientation: (genes, cells) or (cells, genes).
    Chunk columns are decoded in parallel by pool."""
    if decode is None:
        with _H5_LOCK:
            return ds[:, g0:g1] if cells_first else ds[g0:g1, :]
    n_cells = decode.ds_shape[0] if cells_first else decode.ds_shape[1]
    cc = decode.chunks[0] if cells_first else decode.chunks[1]
    cg = decode.chunks[1] if cells_first else decode.chunks[0]
    out = np.empty((n_cells, g1 - g0) if cells_first else (g1 - g0, n_cells), dtype=decode.dtype)
    def task(k0):
        k1 = min(k0 + cc, n_cells)
        for r0 in range(g0, g1, cg):
            r1 = min(r0 + cg, g1)
            if cells_first:
                out[k0:k1, r0 - g0:r1 - g0] = decode((k0, r0))[:k1 - k0, :r1 - r0]
            else:
                out[r0 - g0:r1 - g0, k0:k1] = decode((r0, k0))[:r1 - r0, :k1 - k0]
    for _ in pool.map(task, range(0, n_cells, cc)):
        pass
    return out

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


## Main scaling function
def scale(args):
    input_path = Path(args.f).resolve()
    if not input_path.is_file():
        ErrorJSON(f"Input LOOM file not found: {args.f}")

    out_dir = Path(args.o).resolve() if args.o else input_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    output_json_path = str(out_dir / OUTPUT_JSON_NAME)

    if not args.output_meta.startswith("/layers/"):
        ErrorJSON(f"--output_meta must be a path under /layers/ (e.g. /layers/scaled_1_toto), got: {args.output_meta!r}")

    try:
        import scanpy as sc
        from importlib.metadata import version as _pkg_version
        tool_version = _pkg_version("scanpy")
    except ImportError:
        ErrorJSON("scanpy is not installed. Install it with: pip install scanpy")

    warnings: list[str] = []

    result: dict = {
        "parameters": {},
        "scaling":    {
            "tool":         "scanpy",
            "tool_version": tool_version,
            "zero_center":  args.zero_center,
            "max_value":    args.max_value,
        },
        "metadata":   [],
        "wait_time":  0,
        "warnings":   [],
    }

    result["parameters"] = {
        "loom_path":        str(input_path),
        "input_loom_path":  args.input_meta,
        "output_loom_path": args.output_meta,
        "method":           args.method,
        "zero_center":      args.zero_center,
        "max_value":        args.max_value,
        "features":         args.features,
    }

    # Scaling is per gene, so run sc.pp.scale on one block of genes (all cells) at a time. The scaled layer is
    # built in a scratch HDF5 file, then copied into the LOOM: RAM stays near one block, and a failure never
    # leaves a half-written layer in the LOOM.
    import os, tempfile, anndata
    tmp_fd, tmp_path = tempfile.mkstemp(prefix=".scaling_", suffix=".h5", dir=str(out_dir))
    os.close(tmp_fd)
    try:
        f_in, wt = _open_loom_with_retry(str(input_path), "r")
        result["wait_time"] += wt
        with f_in, h5py.File(tmp_path, "w") as f_tmp:
            src_path = args.input_meta
            if src_path not in f_in:
                ErrorJSON(f"Source path {src_path!r} not found in LOOM file.")
            node = f_in[src_path]
            if not isinstance(node, h5py.Dataset) or len(node.shape) != 2:
                ErrorJSON(f"Expected a 2-D dataset at {src_path}, got shape {getattr(node, 'shape', '?')}")

            s0, s1 = int(node.shape[0]), int(node.shape[1])
            ra_len = f_in[_GENE_ID_PATH].shape[0]
            ca_len = f_in[_CELL_ID_PATH].shape[0]
            cells_first = s0 == ca_len and s1 == ra_len   # matrix stored cells×genes (else canonical genes×cells)
            n_genes, n_cells = (s1, s0) if cells_first else (s0, s1)
            # --features: 0/1 gene flags (an HVG output). Only those genes are scaled, as Seurat's ScaleData does with
            # its variable features; the others are never written and read as 0, the layer's fill value.
            feat = None
            if args.features:
                if args.features not in f_in:
                    ErrorJSON(f"--features path {args.features!r} not found in LOOM file.", output_json_path)
                flags = np.asarray(f_in[args.features][()]).ravel()
                if flags.shape[0] != n_genes:
                    ErrorJSON(f"--features dataset length ({flags.shape[0]}) does not match number of genes ({n_genes}).", output_json_path)
                feat = flags == 1
                if not feat.any():
                    ErrorJSON("No genes selected by --features (all flags are 0).", output_json_path)
            step = _block_len(n_cells, LOOM_CHUNK_GENES)   # genes per sc.pp.scale call

            out = f_tmp.create_dataset("layer", shape=(n_genes, n_cells), dtype=LOOM_DTYPE,
                                       chunks=(min(n_genes, LOOM_CHUNK_GENES), min(n_cells, LOOM_CHUNK_CELLS)),
                                       compression=LOOM_COMPRESSION, compression_opts=LOOM_COMPRESSION_LEVEL)
            out_chunks, out_dtype = out.chunks, out.dtype

            # Bands: whole input chunks along genes and whole output chunks (multiples of both)
            decode = _chunk_decoder(node)
            cg = node.chunks[1 if cells_first else 0] if node.chunks else READ_BAND_GENES
            cg = cg * out_chunks[0] // math.gcd(cg, out_chunks[0])
            if cg > 4 * READ_BAND_GENES:
                decode, cg = None, out_chunks[0]
            band = cg * max(1, READ_BAND_GENES // cg)
            n_par = max(1, min(READ_THREADS, SCALE_MEM_BYTES // (2 * 8 * n_cells * step)))

            def scale_block(arr, g0, g1):
                # Same array as a whole read of genes g0:g1 gives (cells x genes float64, same memory layout)
                try:
                    import numba
                    numba.set_num_threads(1)   # thread-local: no nested numba thread pools inside the worker threads
                except Exception:
                    pass
                x = arr.astype(DEFAULT_NP_DTYPE, copy=False) if cells_first else arr.astype(DEFAULT_NP_DTYPE, copy=False).T
                sel = None if feat is None or feat[g0:g1].all() else feat[g0:g1]
                adata = anndata.AnnData(X=x if sel is None else x[:, sel])   # cells x genes block
                sc.pp.scale(adata, zero_center=args.zero_center, max_value=args.max_value)
                scaled_gxc = adata.X.T   # back to genes x cells
                if sel is not None:
                    full = np.zeros((g1 - g0, scaled_gxc.shape[1]), dtype=DEFAULT_NP_DTYPE)
                    full[sel] = scaled_gxc
                    scaled_gxc = full
                whole = int(np.all(scaled_gxc == np.floor(scaled_gxc)))
                chunks = _deflate_chunks(scaled_gxc, g0, 0, out_chunks, out_dtype, LOOM_COMPRESSION_LEVEL)
                if sel is not None:   # chunk rows without a scaled gene stay unwritten (fill value 0)
                    cr = out_chunks[0]
                    chunks = [c for c in chunks if sel[c[0][0] - g0:c[0][0] - g0 + cr].any()]
                return whole, chunks

            is_count_scaled = 1
            with ThreadPoolExecutor(READ_THREADS) as read_pool, ThreadPoolExecutor(n_par) as scale_pool:
                for b0 in range(0, n_genes, band):
                    b1 = min(b0 + band, n_genes)
                    if feat is not None and not feat[b0:b1].any():
                        continue
                    arr = _read_gene_band(node, decode, cells_first, b0, b1, read_pool)
                    blocks = [(g0, min(g0 + step, b1)) for g0 in range(b0, b1, step)
                              if feat is None or feat[g0:min(g0 + step, b1)].any()]
                    jobs = [scale_pool.submit(scale_block, arr[:, g0 - b0:g1 - b0] if cells_first else arr[g0 - b0:g1 - b0, :], g0, g1)
                            for g0, g1 in blocks]
                    for job in jobs:
                        whole, chunks = job.result()
                        is_count_scaled &= whole
                        _write_chunks(out, chunks)
                    del arr, jobs

        if feat is not None and not feat.all():
            n_scaled = int(feat.sum())
            warnings.append(f"Scaled values are written for the {n_scaled:,} genes of {args.features}, as Seurat does; the other "
                            f"{n_genes - n_scaled:,} genes are 0 in this layer. Use it for PCA; for gene plots, heatmaps or module "
                            f"scores, use a log-normalized matrix.")
            result["scaling"]["n_features"] = n_scaled
        # Append scaled layer into the input LOOM
        f_rw, wt = _open_loom_with_retry(str(input_path), "r+")
        result["wait_time"] += wt
        with f_rw, h5py.File(tmp_path, "r") as f_tmp:
            if args.output_meta in f_rw:
                warnings.append(f"Path '{args.output_meta}' already exists in the LOOM file and will be overwritten.")
                del f_rw[args.output_meta]
            f_rw.require_group("/layers")
            f_rw.copy(f_tmp["layer"], args.output_meta)
            scaled_size = int(f_rw[args.output_meta].id.get_storage_size())
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    # Metadata entry — mirrors the Metadata dataclass from parse_v8.py
    result["metadata"].append({
        "name":            args.output_meta,
        "on":              "EXPRESSION_MATRIX",
        "type":            "NUMERIC",
        "nber_cols":       n_cells,
        "nber_rows":       n_genes,
        "dataset_size":    scaled_size,
        "is_count_table":  is_count_scaled,
        "imported":        0,
    })

    if warnings:
        result["warnings"] = warnings
    else:
        del result["warnings"]

    json_str = json.dumps(result, default=_json_default, ensure_ascii=False, separators=(",", ":"))
    if args.o:
        with open(output_json_path, "w", encoding="utf-8") as fj:
            fj.write(json_str)
    else:
        print(json_str)  # stdout only when -o is not set

## CLI
HELP_TEXT = """
Scaling Script — scanpy backend

Reads a LOOM file, scales the selected layer (per-gene mean centering and/or
std normalization), appends the scaled layer directly into the input LOOM file,
and writes output.json.

Options:
  -f             Input LOOM file.                                            [required]
  --input_meta   Path to the matrix to scale inside the LOOM file.          [required]
                   Examples: /layers/normalized   /layers/normalized_ln
  --output_meta  Path where the scaled matrix is stored in the LOOM file.   [required]
                 Must be under /layers/.
                   Examples: /layers/scaled   /layers/scaled_1_toto
  --method       Scaling method: scale                                       [required]
  -o             Output folder.                       [optional, default: input dir]

  ── scale parameters (defaults match sc.pp.scale) ────────────────────────────────
  --zero_center  Center each gene to mean zero.            [default: True]
  --no_zero_center  Disable centering (sets zero_center=False).
  --max_value    Clip values to this threshold after scaling.
                   [default: None → no clipping]
  --features     LOOM /row_attrs/ dataset of 0/1 gene flags (e.g. an HVG output):
                 only these genes are scaled, the others are 0 in the layer.
                   [default: every gene]

  --help         Show this message and exit.

Output JSON scaling block:
  tool          str  — always 'scanpy'
  tool_version  str  — installed scanpy version
  zero_center   bool — whether mean-centering was applied
  max_value     num  — clip threshold (null if not set)
  n_features    int  — genes scaled (only with --features selecting a subset)

Output JSON metadata entry (mirrors parse_v8.py Metadata dataclass):
  name            str  — LOOM-internal path of the scaled layer (= --output_meta)
  on              str  — always 'EXPRESSION_MATRIX'
  type            str  — always 'NUMERIC'
  nber_cols       int  — number of cells
  nber_rows       int  — number of genes
  dataset_size    int  — on-disk compressed size in bytes
  is_count_table  int  — 1 if all values are integers, 0 otherwise
  imported        int  — always 0 (generated, not imported from source)

Mandatory parameters: -f, --input_meta, --output_meta, --method
"""

def main():
    if "--help" in sys.argv:
        print(HELP_TEXT)
        sys.exit(0)

    parser = argparse.ArgumentParser(description="Scaling Script (scanpy)", add_help=False)

    # Core I/O — all mandatory except -o
    parser.add_argument("-f",            required=True,  metavar="Input LOOM file")
    parser.add_argument("-o",            required=False, metavar="Output folder", default=None)
    parser.add_argument("--input_meta",  required=True,  metavar="LOOM-internal path to scale (e.g. /layers/normalized)")
    parser.add_argument("--output_meta", required=True,  metavar="LOOM-internal path for the scaled output (e.g. /layers/scaled_1_toto)")
    parser.add_argument("--method",      required=True,  choices=["scale"], metavar="Scaling method")

    # scale parameters (defaults match sc.pp.scale)
    parser.add_argument("--zero_center",    dest="zero_center", action="store_true",  default=True,  help="[default: True]")
    parser.add_argument("--no_zero_center", dest="zero_center", action="store_false",                help="Disable centering")
    parser.add_argument("--max_value",      type=float,         default=None,                        help="[default: None = no clipping]")
    parser.add_argument("--features",       default=None,                                            help="/row_attrs/ 0/1 gene flags: scale only these genes [default: every gene]")

    args = parser.parse_args()
    scale(args)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # uncaught library error: still report a displayed_error (ErrorJSON itself exits via SystemExit)
        import traceback
        traceback.print_exc(file=sys.stderr)
        ErrorJSON(f"Unexpected error: {type(e).__name__}: {e}")
