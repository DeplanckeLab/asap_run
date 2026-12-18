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
import warnings as _warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import h5py
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Any, Optional

## Constants
LOOM_COMPRESSION       = "gzip"
LOOM_COMPRESSION_LEVEL = 2
OUTPUT_JSON_NAME       = "output.json"
READ_BLOCK_CELLS       = 1024   # cells per streamed block (whole chunks along the cell axis)
READ_THREADS           = max(1, min(16, int(_os.environ["OMP_NUM_THREADS"])))  # blocks decoded and reduced in parallel
GENE_SLICE             = 2048   # genes of a block converted to float64 at once (bounds the temporaries)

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

def _write_dataset_1d_int(f_out: h5py.File, path: str, data: np.ndarray) -> int:
    """Write a 1D integer array (0/1 HVG flags). Returns on-disk size in bytes."""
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

## Streaming over cell blocks
def _read_cells(ds: h5py.Dataset, decode, cells_first: bool, c0: int, c1: int) -> np.ndarray:
    """Cells c0:c1 (c0 on a chunk boundary) as a genes x cells array (a transposed view for cells x genes storage)."""
    if decode is None:
        with _H5_LOCK:
            return ds[c0:c1, :].T if cells_first else ds[:, c0:c1]
    n_genes = decode.ds_shape[1] if cells_first else decode.ds_shape[0]
    cg, cc = (decode.chunks[1], decode.chunks[0]) if cells_first else decode.chunks
    out = np.empty((c1 - c0, n_genes) if cells_first else (n_genes, c1 - c0), dtype=decode.dtype)
    for g0 in range(0, n_genes, cg):
        g1 = min(g0 + cg, n_genes)
        for k0 in range(c0, c1, cc):
            k1 = min(k0 + cc, c1)
            if cells_first:
                out[k0 - c0:k1 - c0, g0:g1] = decode((k0, g0))[:k1 - k0, :g1 - g0]
            else:
                out[g0:g1, k0 - c0:k1 - c0] = decode((g0, k0))[:g1 - g0, :k1 - k0]
    return out.T if cells_first else out

def _for_cell_blocks(ds: h5py.Dataset, cells_first: bool, n_cells: int, fn, combine) -> None:
    """fn(c0, c1, block) on consecutive cell blocks (block: genes x cells) in worker threads; combine(result) in the
    main thread, in block order, so that sums do not depend on the number of threads."""
    decode = _chunk_decoder(ds)
    cc = (ds.chunks[0] if cells_first else ds.chunks[1]) if ds.chunks else READ_BLOCK_CELLS
    step = cc * max(1, READ_BLOCK_CELLS // cc)
    def task(c0):
        c1 = min(c0 + step, n_cells)
        return fn(c0, c1, _read_cells(ds, decode, cells_first, c0, c1))
    starts = iter(range(0, n_cells, step))
    with ThreadPoolExecutor(READ_THREADS) as ex:
        pending = deque(ex.submit(task, c0) for _, c0 in zip(range(2 * READ_THREADS), starts))
        while pending:
            combine(pending.popleft().result())
            c0 = next(starts, None)
            if c0 is not None:
                pending.append(ex.submit(task, c0))

def _stream_gene_sums(ds, cells_first, n_genes, n_cells, codes, n_batches, *, log_scale=None, expm1=False,
                      clip=None, want_pos=False, want_nz=False, want_int=False) -> dict:
    """Per batch and gene: sum and sum of squares (float64) of f(x) over cells, f = optional log-base scaling, expm1
    and clipping at clip[batch, gene]. Optionally: which genes have a value > 0 per batch (scanpy filter_genes
    min_cells=1), a non-zero value (any batch), and whether every value is a non-negative integer."""
    acc = {"s1": np.zeros((n_batches, n_genes)), "s2": np.zeros((n_batches, n_genes)),
           "pos": np.zeros((n_batches, n_genes), dtype=bool), "nz": np.zeros(n_genes, dtype=bool), "is_count": True,
           "neg": False}

    def fn(c0, c1, blk):
        cols = [slice(None)] if codes is None else [np.flatnonzero(codes[c0:c1] == b) for b in range(n_batches)]
        s1 = np.zeros((n_batches, n_genes))
        s2 = np.zeros((n_batches, n_genes))
        pos = np.zeros((n_batches, n_genes), dtype=bool) if want_pos else None
        nz = np.zeros(n_genes, dtype=bool) if want_nz else None
        is_count = True
        neg = False
        for g0 in range(0, n_genes, GENE_SLICE):
            g1 = min(g0 + GENE_SLICE, n_genes)
            x32 = blk[g0:g1]
            neg = neg or bool((x32 < 0).any())
            if want_nz:
                nz[g0:g1] = (x32 != 0).any(axis=1)
            if want_int and is_count:
                is_count = not (np.signbit(x32).any() or np.any((x32 % 1) != 0))
            x = x32.astype(np.float64)
            if log_scale is not None:
                x *= log_scale
            if expm1:
                np.expm1(x, out=x)
            for b, c in enumerate(cols):
                xb = x if isinstance(c, slice) else x[:, c]
                if want_pos:
                    pos[b, g0:g1] = (x32[:, c] > 0).any(axis=1)
                if clip is not None:
                    xb = np.minimum(xb, clip[b, g0:g1, None])
                s1[b, g0:g1] = xb.sum(axis=1)
                s2[b, g0:g1] = np.square(xb).sum(axis=1)
        return s1, s2, pos, nz, is_count, neg

    def combine(r):
        acc["s1"] += r[0]
        acc["s2"] += r[1]
        if want_pos: acc["pos"] |= r[2]
        if want_nz:  acc["nz"] |= r[3]
        acc["is_count"] &= r[4]
        acc["neg"] |= r[5]

    _for_cell_blocks(ds, cells_first, n_cells, fn, combine)
    return acc

def _mean_var(s1: np.ndarray, s2: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and unbiased variance from sums, the formula of scanpy's mean_var (fast_array_utils, correction=1)."""
    mean = s1 / n
    var = s2 / n - mean ** 2
    if n != 1:
        var *= n / (n - 1)
    return mean, var

## scanpy 1.12.1 sc.pp.highly_variable_genes, from per-gene statistics (same steps as
## _highly_variable_genes_single_batch / _highly_variable_genes_batched / _highly_variable_genes_seurat_v3)
def _mad(a):
    from statsmodels.robust import mad
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", category=RuntimeWarning)
        return mad(a)

def _nth_highest(x: np.ndarray, n: int) -> float:
    x = x[~np.isnan(x)]
    if n > x.size:
        _warnings.warn(f"`n_top_genes` (={n}) > number of normalized dispersions (={x.size}), "
                       "returning all genes with normalized dispersions.", UserWarning)
        n = x.size
    x[::-1].sort()
    return x[n - 1]

def _hvg_single_batch(mean: np.ndarray, var: np.ndarray, gene_index: list, flavor: str, n_bins: int,
                      n_top_genes: int) -> pd.DataFrame:
    mean = mean.copy()
    mean[mean == 0] = 1e-12
    dispersion = var / mean
    if flavor == "seurat":
        dispersion[dispersion == 0] = np.nan
        dispersion = np.log(dispersion)
        mean = np.log1p(mean)
    df = pd.DataFrame(dict(zip(["means", "dispersions"], (mean, dispersion), strict=True)))
    bins = n_bins if flavor == "seurat" else np.r_[-np.inf, np.percentile(df["means"], np.arange(10, 105, 5)), np.inf]
    rv = pd.cut(df["means"], bins=bins)
    df["mean_bin"] = rv.cat.set_categories(rv.cat.categories.astype("string"), rename=True)
    disp_grouped = df.groupby("mean_bin", observed=True)["dispersions"]
    if flavor == "seurat":
        disp_bin_stats = disp_grouped.agg(avg="mean", dev="std")
        one_gene_per_bin = disp_bin_stats["dev"].isnull()
        if len(np.flatnonzero(one_gene_per_bin.loc[df["mean_bin"]])) > 0:
            disp_bin_stats.loc[one_gene_per_bin, "dev"] = disp_bin_stats.loc[one_gene_per_bin, "avg"]
            disp_bin_stats.loc[one_gene_per_bin, "avg"] = 0
    else:
        disp_bin_stats = disp_grouped.agg(avg="median", dev=_mad)
    disp_stats = disp_bin_stats.loc[df["mean_bin"]].set_index(df.index)
    df["dispersions_norm"] = (df["dispersions"] - disp_stats["avg"]) / disp_stats["dev"]
    n_top = min(n_top_genes, len(df))
    dispersion_norm = df["dispersions_norm"].to_numpy()
    df["highly_variable"] = np.nan_to_num(dispersion_norm, nan=-np.inf) >= _nth_highest(dispersion_norm.copy(), n_top)
    df.index = gene_index
    return df

def _hvg_dispersion(acc: dict, counts: np.ndarray, gene_ids: list, flavor: str, n_bins: int, n_top_genes: int,
                    batched: bool) -> pd.DataFrame:
    """adata.var columns of flavor 'seurat' / 'cell_ranger' (one batch, or batched with per-batch gene filtering)."""
    if not batched:
        mean, var = _mean_var(acc["s1"][0], acc["s2"][0], int(counts[0]))
        df = _hvg_single_batch(mean, var, gene_ids, flavor, n_bins, n_top_genes)
        var_df = pd.DataFrame(index=pd.Index(gene_ids))
        for col in ("highly_variable", "means", "dispersions"):
            var_df[col] = df[col]
        var_df["dispersions_norm"] = df["dispersions_norm"].astype(np.float32)
        return var_df
    genes = np.asarray(gene_ids, dtype=object)
    dfs = []
    for b in range(len(counts)):
        filt = acc["pos"][b]
        mean, var = _mean_var(acc["s1"][b][filt], acc["s2"][b][filt], int(counts[b]))
        df = _hvg_single_batch(mean, var, list(genes[filt]), flavor, n_bins, n_top_genes)
        n_removed = int(np.sum(~filt))
        if n_removed > 0:
            missing_hvg = pd.DataFrame(np.zeros((n_removed, len(df.columns))), columns=df.columns)
            missing_hvg["highly_variable"] = missing_hvg["highly_variable"].astype(bool)
            missing_hvg.index = list(genes[~filt])
            df = pd.concat([df, missing_hvg]).loc[list(gene_ids)]
        dfs.append(df)
    df = pd.concat(dfs, axis=0)
    df["highly_variable"] = df["highly_variable"].astype(int)
    df = df.groupby(df.index, observed=True).agg(dict(means="mean", dispersions="mean", dispersions_norm="mean",
                                                      highly_variable="sum"))
    df["highly_variable_nbatches"] = df["highly_variable"]
    df["highly_variable_intersection"] = df["highly_variable_nbatches"] == len(counts)
    df.sort_values(["highly_variable_nbatches", "dispersions_norm"], ascending=False, na_position="last", inplace=True)
    df["highly_variable"] = np.arange(df.shape[0]) < n_top_genes
    df = df.loc[list(gene_ids)]
    var_df = pd.DataFrame(index=pd.Index(gene_ids))
    for col in ("highly_variable", "means", "dispersions"):
        var_df[col] = df[col]
    var_df["dispersions_norm"] = df["dispersions_norm"].astype(np.float32)
    for col in ("highly_variable_nbatches", "highly_variable_intersection"):
        var_df[col] = df[col]
    return var_df

def _seurat_v3_clip(acc: dict, counts: np.ndarray, span: float):
    """Per batch: mean, regularized sd (loess of log10 variance on log10 mean) and clip value sqrt(n) sd + mean."""
    from skmisc.loess import loess
    means, reg_stds, clips = [], [], []
    for b in range(len(counts)):
        mean, var = _mean_var(acc["s1"][b], acc["s2"][b], int(counts[b]))
        estimat_var = np.zeros(mean.shape[0], dtype=np.float64)
        if (not_const := var > 0).any():
            model = loess(np.log10(mean[not_const]), np.log10(var[not_const]), span=span, degree=2)
            model.fit()
            estimat_var[not_const] = model.outputs.fitted_values
        reg_std = np.sqrt(10 ** estimat_var)
        means.append(mean)
        reg_stds.append(reg_std)
        clips.append(reg_std * np.sqrt(int(counts[b])) + mean)
    return means, reg_stds, np.vstack(clips)

def _hvg_seurat_v3(acc: dict, clipped: dict, means: list, reg_stds: list, counts: np.ndarray, gene_ids: list,
                   n_top_genes: int, batched: bool) -> pd.DataFrame:
    df = pd.DataFrame(index=pd.Index(gene_ids))
    df["means"], df["variances"] = _mean_var(acc["s1"].sum(axis=0), acc["s2"].sum(axis=0), int(counts.sum()))
    norm_gene_vars = []
    for b in range(len(counts)):
        n_obs, mean, reg_std = int(counts[b]), means[b], reg_stds[b]
        norm_gene_var = (1 / ((n_obs - 1) * np.square(reg_std))) * (
            (n_obs * np.square(mean)) + clipped["s2"][b] - 2 * clipped["s1"][b] * mean)
        norm_gene_vars.append(norm_gene_var.reshape(1, -1))
    norm_gene_vars = np.concatenate(norm_gene_vars, axis=0)
    ranked_norm_gene_vars = np.argsort(np.argsort(-norm_gene_vars, axis=1), axis=1)
    ranked_norm_gene_vars = ranked_norm_gene_vars.astype(np.float32)
    num_batches_high_var = np.sum((ranked_norm_gene_vars < n_top_genes).astype(int), axis=0)
    ranked_norm_gene_vars[ranked_norm_gene_vars >= n_top_genes] = np.nan
    ma_ranked = np.ma.masked_invalid(ranked_norm_gene_vars)
    median_ranked = np.ma.median(ma_ranked, axis=0).filled(np.nan)
    df = df.assign(gene_name=df.index, highly_variable_nbatches=num_batches_high_var,
                   highly_variable_rank=median_ranked, variances_norm=np.mean(norm_gene_vars, axis=0))
    sort_cols = ["highly_variable_rank", "highly_variable_nbatches"]
    sorted_index = df[sort_cols].sort_values(sort_cols, ascending=[True, False], na_position="last").index
    df["highly_variable"] = False
    df.loc[sorted_index[: int(n_top_genes)], "highly_variable"] = True
    var_df = pd.DataFrame(index=pd.Index(gene_ids))
    for col in ("highly_variable", "highly_variable_rank", "means", "variances"):
        var_df[col] = df[col].to_numpy()
    var_df["variances_norm"] = df["variances_norm"].to_numpy().astype("float64", copy=False)
    if batched:
        var_df["highly_variable_nbatches"] = df["highly_variable_nbatches"].to_numpy()
    return var_df

## Main HVG function
def hvg(args):
    input_path = Path(args.f).resolve()
    if not input_path.is_file():
        ErrorJSON(f"Input LOOM file not found: {args.f}")

    out_dir = Path(args.o).resolve() if args.o else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    output_json_path = str(out_dir / OUTPUT_JSON_NAME) if out_dir else None
    plot_dir         = out_dir if out_dir else input_path.parent
    plot_png_path    = str(plot_dir / "plot.hvg.png")
    plot_json_path   = str(plot_dir / "plot.hvg.json")

    if not args.output_meta.startswith("/row_attrs/"):
        ErrorJSON(f"--output_meta must be under /row_attrs/ (e.g. /row_attrs/highly_variable), got: {args.output_meta!r}")

    try:
        from importlib.metadata import version as _pkg_version, PackageNotFoundError
        tool_version = _pkg_version("scanpy")
    except (ImportError, PackageNotFoundError):
        ErrorJSON("scanpy is not installed. Install it with: pip install scanpy")

    warnings: list[str] = []

    result: dict = {
        "parameters": {},
        "hvg":        {"tool": "scanpy", "tool_version": tool_version,
                       "method": args.method, "n_top_genes": args.n_top_genes, "n_hvg_found": -1},
        "metadata":   [],
        "plots":      [],
        "wait_time":  0,
    }

    # sc.pp.highly_variable_genes only needs per-gene means and variances (per batch): they are summed over blocks of
    # cells read from the Loom, so the matrix is never held in memory. seurat_v3 reads the matrix a second time for
    # the sums of the clipped values.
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
        # Stored genes x cells (Loom layout), or cells x genes; a square matrix is taken as genes x cells
        cells_first = s0 == ca_len and s1 == ra_len and not (s0 == ra_len and s1 == ca_len)
        n_genes, n_cells = (s1, s0) if cells_first else (s0, s1)

        gene_ids = _read_string_dataset(f_in, _GENE_ID_PATH)

        # Log base of the input layer (flavor=seurat undoes the log with expm1, which assumes ln unless told otherwise).
        # --log_base wins; otherwise use the base normalize.v8.py records on the layer; otherwise natural log.
        log_base = args.log_base
        if log_base is None and "log1p_base" in node.attrs:
            log_base = float(node.attrs["log1p_base"])

        # Batch labels: --batch_key is a /col_attrs/ name or full path
        batch_values = None
        if args.batch_key is not None:
            batch_path = args.batch_key if args.batch_key.startswith("/") else f"/col_attrs/{args.batch_key}"
            if batch_path not in f_in or not isinstance(f_in[batch_path], h5py.Dataset):
                ErrorJSON(f"--batch_key {args.batch_key!r}: no cell metadata found at {batch_path}.")
            batch_values = _read_string_dataset(f_in, batch_path)
            if len(batch_values) != n_cells:
                ErrorJSON(f"--batch_key {args.batch_key!r}: {batch_path} has {len(batch_values)} values, expected one per cell ({n_cells}).")

        result["parameters"] = {
            "loom_path":        str(input_path),
            "input_loom_path":  args.input_meta,
            "output_loom_path": args.output_meta,
            "method":           args.method,
            "n_top_genes":      args.n_top_genes,
            "min_mean":         args.min_mean         if args.method in ("seurat", "seurat_v3", "cell_ranger") else None,
            "max_mean":         args.max_mean         if args.method in ("seurat", "seurat_v3", "cell_ranger") else None,
            "min_disp":         args.min_disp         if args.method in ("seurat", "seurat_v3", "cell_ranger") else None,
            "span":             args.span             if args.method == "seurat_v3"                            else None,
            "n_bins":           args.n_bins,
            "batch_key":        args.batch_key,
            "log_base":         log_base,
        }

        # Batches in sorted order, as scanpy (categories of the batch column)
        if batch_values is None:
            codes, n_batches = None, 1
            counts = np.array([n_cells])
        else:
            batch_names, codes = np.unique(np.asarray(batch_values), return_inverse=True)
            n_batches = len(batch_names)
            counts = np.bincount(codes, minlength=n_batches)

        log_scale = np.log(log_base) if (args.method == "seurat" and log_base is not None) else None
        acc = _stream_gene_sums(node, cells_first, n_genes, n_cells, codes, n_batches, log_scale=log_scale,
                                expm1=args.method == "seurat",
                                want_pos=batch_values is not None and args.method != "seurat_v3",
                                want_nz=batch_values is None and args.method == "cell_ranger",
                                want_int=args.method == "seurat_v3")

        # Every flavor assumes counts or log-normalized values (seurat takes expm1, seurat_v3 models counts): on SCTransform
        # residuals or a scaled matrix the selected genes would mean nothing.
        if acc["neg"]:
            ErrorJSON(f"{args.input_meta} has negative values: it looks like SCTransform residuals or a scaled matrix. "
                      "HVG methods need counts or log-normalized values: choose the raw counts or a log-normalized output "
                      "as input. After SCTransform, skip this step: SCTransform has already chosen its variable genes, and "
                      "PCA on its layer uses only them.")

        # flavor='cell_ranger' groups genes by percentiles of their mean. Genes detected in no cell all have the same mean (0), so
        # when more than ~10% of the genes are never detected (a full reference gene list, a subset of cells), bin edges repeat
        # and pandas fails with "Bin edges must be unique". scanpy already leaves these genes out when it works per batch
        # (batch_key): do the same without a batch. They cannot be variable, and are reported as not HVG.
        expressed = None
        if args.method == "cell_ranger" and batch_values is None:
            expressed = acc["nz"]
            if not expressed.any():
                ErrorJSON(f"No gene is detected in any cell of {args.input_meta}: there is no variable gene to find.")
            if expressed.all():
                expressed = None

        try:
            if args.method == "seurat_v3":
                if not acc["is_count"]:
                    _warnings.warn(f"`flavor={args.method!r}` expects raw count data, but non-integers were found.", UserWarning)
                means, reg_stds, clip = _seurat_v3_clip(acc, counts, args.span)
                clipped = _stream_gene_sums(node, cells_first, n_genes, n_cells, codes, n_batches, clip=clip)
                adata_var = _hvg_seurat_v3(acc, clipped, means, reg_stds, counts, gene_ids, args.n_top_genes,
                                           batch_values is not None)
            elif expressed is not None:
                sub = {"s1": acc["s1"][:, expressed], "s2": acc["s2"][:, expressed]}
                adata_var = _hvg_dispersion(sub, counts, [g for g, keep in zip(gene_ids, expressed) if keep],
                                            args.method, args.n_bins, args.n_top_genes, False)
            else:
                adata_var = _hvg_dispersion(acc, counts, gene_ids, args.method, args.n_bins, args.n_top_genes,
                                            batch_values is not None)
        except (ValueError, ImportError) as e:
            if "Bin edges must be unique" in str(e):
                ErrorJSON(f"HVG method 'cell_ranger' failed: too many genes have exactly the same mean expression in "
                          f"{args.input_meta} (the method groups genes by percentiles of their mean). "
                          f"Use the 'seurat' or 'seurat_v3' method instead.")
            message = f"sc.pp.highly_variable_genes failed with method '{args.method}': {e}."
            if args.method == "seurat_v3":
                message += (" For 'seurat_v3' this usually means skmisc is missing or has a binary incompatibility "
                            "with the installed numpy version (try: pip install --upgrade skmisc).")
            ErrorJSON(message)

    hvg_var = adata_var
    if expressed is not None:
        # Back to all genes, in file order: the undetected genes are not HVG and have a mean of 0 (as scanpy reports them
        # per batch); their dispersions stay NaN, so the plot leaves them out.
        hvg_var = adata_var.reset_index(drop=True)
        hvg_var.index = np.flatnonzero(expressed)
        hvg_var = hvg_var.reindex(range(n_genes))
        hvg_var["highly_variable"] = hvg_var["highly_variable"].eq(True)
        hvg_var["means"] = hvg_var["means"].fillna(0.0)
        hvg_var.index = list(gene_ids)
        n_undetected = int(n_genes - expressed.sum())
        warnings.append(f"{n_undetected} of {n_genes} genes are detected in no cell: they were left out of the "
                        f"'cell_ranger' computation and are not HVG.")

    # scanpy adds adata.var["highly_variable"] as a boolean column
    hvg_flags   = hvg_var["highly_variable"].values.astype(np.int32)
    n_hvg_found = int(hvg_flags.sum())
    result["hvg"]["n_hvg_found"] = n_hvg_found

    # Append HVG flags into the LOOM
    f_rw, wt = _open_loom_with_retry(str(input_path), "r+")
    result["wait_time"] += wt
    with f_rw:
        out_path = args.output_meta
        if out_path in f_rw:
            warnings.append(f"Path '{out_path}' already exists and will be overwritten.")
        size_hvg = _write_dataset_1d_int(f_rw, out_path, hvg_flags)

    ## ── Generate plots ───────────────────────────────────────────────────────
    try:
        import plotly.graph_objects as go
        import plotly.io as pio

        var_df = hvg_var.copy()
        # Determine y-axis column based on method
        if args.method == "seurat_v3":
            y_col, y_label = "variances_norm",    "Normalized variance"
        else:
            y_col, y_label = "dispersions_norm",  "Normalized dispersion"
        x_label = "Mean expression"

        hvg_mask    = var_df["highly_variable"].values
        x_all       = var_df["means"].values
        y_all       = var_df[y_col].values
        names_all   = var_df.index.tolist()

        fig = go.Figure()
        # Non-HVG trace
        non_mask = ~hvg_mask
        fig.add_trace(go.Scattergl(
            x=x_all[non_mask], y=y_all[non_mask],
            mode="markers", name="Other genes",
            text=[names_all[i] for i in range(len(names_all)) if non_mask[i]],
            hovertemplate="%{text}<br>mean=%{x:.3f}<br>" + y_label + "=%{y:.3f}<extra></extra>",
            marker=dict(color="#CCCCCC", size=3, opacity=0.6)
        ))
        # HVG trace
        fig.add_trace(go.Scattergl(
            x=x_all[hvg_mask], y=y_all[hvg_mask],
            mode="markers", name="HVG",
            text=[names_all[i] for i in range(len(names_all)) if hvg_mask[i]],
            hovertemplate="%{text}<br>mean=%{x:.3f}<br>" + y_label + "=%{y:.3f}<extra></extra>",
            marker=dict(color="#E87C3E", size=5, opacity=0.9)
        ))

        fig.update_layout(
            title=f"Highly Variable Genes — {args.method} ({n_hvg_found}/{n_genes} selected)",
            xaxis_title=x_label, yaxis_title=y_label,
            template="simple_white", width=800, height=600,
            legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99)
        )

        # Save plotly JSON
        pio.write_json(fig, plot_json_path)
        result["plots"].append({"path": plot_json_path, "type": "plotly_json"})

        # Save the same plot as PNG with matplotlib: plotly's PNG export (kaleido 1.x) needs a Chrome install
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig_png, ax = plt.subplots(figsize=(8, 6), dpi=150)  # 1200 x 900 px, like the former 800 x 600 at scale 1.5
            ax.scatter(x_all[non_mask], y_all[non_mask], s=4, c="#CCCCCC", alpha=0.6, linewidths=0,
                       label="Other genes", rasterized=True)
            ax.scatter(x_all[hvg_mask], y_all[hvg_mask], s=9, c="#E87C3E", alpha=0.9, linewidths=0, label="HVG")
            ax.set_title(f"Highly Variable Genes — {args.method} ({n_hvg_found}/{n_genes} selected)")
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(loc="upper right", frameon=False)
            fig_png.tight_layout()
            fig_png.savefig(plot_png_path, format="png")
            plt.close(fig_png)
            result["plots"].append({"path": plot_png_path, "type": "png"})
        except Exception as e_png:
            warnings.append(f"PNG export failed: {e_png}")

    except Exception as e_plot:
        warnings.append(f"Plot generation failed: {e_plot}")

    result["metadata"] = [{"name": args.output_meta, "on": "GENE", "type": "DISCRETE",
                            "nber_rows": n_genes, "nber_cols": 1,
                            "dataset_size": size_hvg, "imported": 0}]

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
HVG Script — scanpy backend

Options:
  -f             Input LOOM file.                                            [required]
  --input_meta   Path to the count/normalized matrix inside the LOOM.       [required]
  --output_meta  Path in /row_attrs/ where the 0/1 HVG flag is stored.      [required]
                   Example: /row_attrs/highly_variable
  --method       HVG method: seurat | seurat_v3 | cell_ranger               [required]
                   seurat, cell_ranger : expects log-normalized data as --input_meta
                   seurat_v3          : expects raw counts as --input_meta
  -o             Output folder for output.json. [optional, default: stdout]

  -- sc.pp.highly_variable_genes parameters --------------------------------------
  --n_top_genes   Number of top variable genes.              [default: 2000]
  --min_mean      Min mean expression threshold.             [default: 0.0125]
  --max_mean      Max mean expression threshold.             [default: 3.0]
  --min_disp      Min dispersion threshold.                  [default: 0.5]
  --span          Span for loess (seurat_v3 only).           [default: 0.3]
  --n_bins        Number of bins for mean expression.        [default: 20]
  --batch_key     Cell metadata holding the batch: a /col_attrs/ name or path
                    (e.g. batch or /col_attrs/batch).         [default: None]
  --log_base      Log base of --input_meta (seurat flavor undoes the log before
                    computing dispersions). [default: the log1p_base attribute
                    normalize.v8.py stores on the layer, else natural log]

  The matrix is read in blocks of cells: memory does not grow with the number of cells.

  --help         Show this message and exit.
"""

def main():
    if "--help" in sys.argv:
        print(HELP_TEXT)
        sys.exit(0)

    parser = argparse.ArgumentParser(description="HVG Script (scanpy)", add_help=False)
    parser.add_argument("-f",            required=True)
    parser.add_argument("-o",            required=False, default=None)
    parser.add_argument("--input_meta",  required=True)
    parser.add_argument("--output_meta", required=True)
    parser.add_argument("--method",      required=True, choices=["seurat", "seurat_v3", "cell_ranger"])
    parser.add_argument("--n_top_genes", type=int,   default=2000)
    parser.add_argument("--min_mean",    type=float, default=0.0125)
    parser.add_argument("--max_mean",    type=float, default=3.0)
    parser.add_argument("--min_disp",    type=float, default=0.5)
    parser.add_argument("--span",        type=float, default=0.3)
    parser.add_argument("--n_bins",      type=int,   default=20)
    parser.add_argument("--batch_key",   type=str,   default=None)
    parser.add_argument("--log_base",    type=float, default=None)

    args = parser.parse_args()
    hvg(args)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # uncaught library error: still report a displayed_error (ErrorJSON itself exits via SystemExit)
        import traceback
        traceback.print_exc(file=sys.stderr)
        ErrorJSON(f"Unexpected error: {type(e).__name__}: {e}")
