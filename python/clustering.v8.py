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
DEFAULT_NP_DTYPE       = np.float64
LOOM_COMPRESSION       = "gzip"
LOOM_COMPRESSION_LEVEL = 2
OUTPUT_JSON_NAME       = "output.json"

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

def _write_dataset_1d_int(f_out: h5py.File, path: str, data: np.ndarray) -> int:
    """Write a 1D integer array (cluster labels). Returns on-disk size in bytes."""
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

## Main clustering function
def clustering(args):
    input_path = Path(args.f).resolve()
    if not input_path.is_file():
        ErrorJSON(f"Input LOOM file not found: {args.f}")

    out_dir = Path(args.o).resolve() if args.o else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    output_json_path = str(out_dir / OUTPUT_JSON_NAME) if out_dir else None

    if not args.output_meta.startswith("/"):
        ErrorJSON(f"--output_meta must start with / (e.g. /col_attrs/clusters_Py_leiden), got: {args.output_meta!r}")

    try:
        import os as _os
        _os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        _os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
        import scanpy as sc
        from importlib.metadata import version as _pkg_version
        tool_version = _pkg_version("scanpy")
    except ImportError:
        ErrorJSON("scanpy is not installed. Install it with: pip install scanpy")

    warnings: list[str] = []

    result: dict = {
        "parameters": {},
        "clustering": {"tool": "scanpy", "tool_version": tool_version,
                       "method": args.method, "n_dims": -1,
                       "n_neighbors": args.n_neighbors, "resolution": args.resolution,
                       "n_clusters": -1},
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

        ca_len   = f_in[_CELL_ID_PATH].shape[0]
        cell_ids = _read_string_dataset(f_in, _CELL_ID_PATH)

        s0, s1 = int(node.shape[0]), int(node.shape[1])
        # Orientation: Python-written = (n_cells, n_pcs); R-written = (n_pcs, n_cells) → transpose.
        if s0 == ca_len:
            emb_cxp = node[:, :].astype(DEFAULT_NP_DTYPE)
        else:
            emb_cxp = node[:, :].astype(DEFAULT_NP_DTYPE).T

    n_cells, n_pcs = emb_cxp.shape

    # Resolve n_dims
    n_dims = min(args.n_dims, n_pcs) if args.n_dims is not None else n_pcs
    if args.n_dims is not None and args.n_dims > n_pcs:
        warnings.append(f"--n_dims ({args.n_dims}) exceeds available PCs ({n_pcs}); using all {n_pcs}.")

    result["parameters"] = {
        "loom_path":        str(input_path),
        "input_loom_path":  args.input_meta,
        "output_loom_path": args.output_meta,
        "method":           args.method,
        "n_dims":           n_dims,
        "n_neighbors":      args.n_neighbors,
        "metric":           args.metric,
        "resolution":       args.resolution,
        "random_state":     args.random_state,
    }
    result["clustering"]["n_dims"] = n_dims

    # Build AnnData with PCA embeddings, run neighbors + clustering
    import anndata
    adata               = anndata.AnnData(X=np.zeros((n_cells, 1), dtype=np.float32))
    adata.obs_names     = list(cell_ids)
    adata.obsm["X_pca"] = emb_cxp[:, :n_dims].astype(DEFAULT_NP_DTYPE)

    sc.pp.neighbors(
        adata,
        n_neighbors  = args.n_neighbors,
        n_pcs        = n_dims,
        use_rep      = "X_pca",
        metric       = args.metric,
        random_state = args.random_state,
    )

    if args.method == "leiden":
        sc.tl.leiden(
            adata,
            resolution    = args.resolution,
            random_state  = args.random_state,
            flavor        = "igraph",
            n_iterations  = 2,
            directed      = False,
        )
        cluster_key = "leiden"
    else:  # louvain
        # sc.tl.louvain's default flavor needs the unmaintained 'louvain' package (not installed), and its "igraph"
        # flavor ignores --resolution. So run igraph's multilevel (Louvain) algorithm on the same kNN graph directly.
        import random
        import igraph as ig
        # Undirected weighted graph built like scanpy's get_igraph_from_adjacency
        adjacency = adata.obsp["connectivities"]
        sources, targets = adjacency.nonzero()
        weights = np.asarray(adjacency[sources, targets]).ravel()
        g = ig.Graph(directed=False)
        g.add_vertices(adjacency.shape[0])
        g.add_edges(list(zip(sources, targets)))
        g.es["weight"] = weights
        random.seed(args.random_state)  # python-igraph draws from Python's random module
        membership = np.asarray(g.community_multilevel(weights="weight", resolution=args.resolution).membership)
        # Relabel by decreasing cluster size (0 = largest), as leidenalg does
        order = np.argsort(-np.bincount(membership), kind="stable")
        relabel = np.empty_like(order)
        relabel[order] = np.arange(order.size)
        adata.obs["louvain"] = relabel[membership]
        result["clustering"]["implementation"] = f"python-igraph {ig.__version__} community_multilevel"
        cluster_key = "louvain"

    cluster_labels = adata.obs[cluster_key].astype(int).values.astype(np.int32)
    clusts, counts = np.unique(cluster_labels, return_counts=True)
    n_clusters = int(clusts.shape[0])
    result["clustering"]["n_clusters"] = n_clusters
    # Legacy top-level key still read by the clustering runs table / dashboard card.
    result["nber_clusters"] = n_clusters
    categories = {str(a): int(b) for a, b in zip(clusts, counts)}

    # Write cluster labels into the LOOM
    f_rw, wt = _open_loom_with_retry(str(input_path), "r+")
    result["wait_time"] += wt
    with f_rw:
        out_path = args.output_meta
        if out_path in f_rw or out_path.lstrip("/") in f_rw:
            warnings.append(f"Path '{out_path}' already exists and will be overwritten.")
        size_cl = _write_dataset_1d_int(f_rw, out_path, cluster_labels)

    # Same DISCRETE metadata shape as parse.v8 / legacy clustering (categories for Annot.nber_cats).
    result["metadata"] = [{"name": args.output_meta, "on": "CELL", "type": "DISCRETE",
                            "nber_rows": 1, "nber_cols": n_cells,
                            "categories": categories,
                            "dataset_size": size_cl, "imported": 0}]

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
Clustering Script — scanpy backend

Reads PCA cell embeddings from a LOOM file, runs sc.pp.neighbors +
sc.tl.leiden or Louvain (igraph community_multilevel), writes cluster labels into the input LOOM,
and writes output.json.

Options:
  -f             Input LOOM file.                                            [required]
  --input_meta   Path to PCA cell embeddings in the LOOM.                   [required]
                   Example: /col_attrs/pca_Py_scaled_ln
  --output_meta  Path in /col_attrs/ where cluster labels are stored.        [required]
                   Example: /col_attrs/clusters_Py_leiden
  --method       Clustering algorithm: leiden | louvain                      [required]
  -o             Output folder for output.json. [optional, default: stdout]

  -- sc.pp.neighbors parameters ────────────────────────────────────────────────
  --n_dims          Number of PCA dims to use (NULL = all).  [default: all]
  --n_neighbors     k for kNN graph.                         [default: 15]
  --metric          Distance metric.                         [default: euclidean]

  -- Leiden / Louvain parameters ───────────────────────────────────────────────
  --resolution      Clustering resolution.                   [default: 0.5]
  --random_state    Random seed.                             [default: 0]

  --help         Show this message and exit.
"""

def main():
    if "--help" in sys.argv:
        print(HELP_TEXT)
        sys.exit(0)

    parser = argparse.ArgumentParser(description="Clustering Script (scanpy)", add_help=False)
    parser.add_argument("-f",            required=True)
    parser.add_argument("-o",            required=False, default=None)
    parser.add_argument("--input_meta",  required=True)
    parser.add_argument("--output_meta", required=True)
    parser.add_argument("--method",      required=True, choices=["leiden", "louvain"])
    parser.add_argument("--n_dims",       type=int,   default=None)
    parser.add_argument("--n_neighbors",  type=int,   default=15)
    parser.add_argument("--metric",       type=str,   default="euclidean")
    parser.add_argument("--resolution",   type=float, default=0.5)
    parser.add_argument("--random_state", type=int,   default=0)

    args = parser.parse_args()
    clustering(args)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # uncaught library error: still report a displayed_error (ErrorJSON itself exits via SystemExit)
        import traceback
        traceback.print_exc(file=sys.stderr)
        ErrorJSON(f"Unexpected error: {type(e).__name__}: {e}")
