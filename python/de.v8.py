from __future__ import annotations
# OpenBLAS in the numpy/scipy wheels supports at most 64 threads. On nodes with more cores, OpenMP code that calls BLAS from
# every thread (e.g. scikit-learn neighbour search in t-SNE) overflows that limit and segfaults ("OpenBLAS warning:
# precompiled NUM_THREADS exceeded ... Segmentation fault"). Cap both pools before numpy/scipy/sklearn are loaded.
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    _n = _os.environ.get(_v, "").strip()
    _os.environ[_v] = str(max(1, min(int(_n) if _n.isdigit() else (_os.cpu_count() or 1), 64)))

## Standard library
import argparse        # Argument parsing
import json            # For writing output files
import os              # For path/directory operations
import sys             # For ErrorJSON exit
import time            # For retry sleep
import warnings        # For non-fatal warnings
from pathlib import Path  # For path manipulation
from typing import Final

## Scientific stack
import h5py            # For reading/writing loom (HDF5) files
import numpy as np     # For array calculations
import scipy.sparse as sp  # For sparse matrix handling
import pandas as pd # For matrix computation

## DE / stats (scanpy, anndata, statsmodels, pydeseq2 imported lazily where needed)
# scanpy, anndata  → run_scanpy_method() / run_scanpy_all_markers()
# pydeseq2         → run_deseq2() / run_deseq2_all_markers()

## Constants
AVAILABLE_METHODS: Final[list] = [
    "wilcoxon",             # Wilcoxon rank-sum test           (scanpy)
    "t_test",               # Welch's t-test (unequal variances; scanpy 't-test')
    "t_test_overestim_var", # Welch's t-test, rest variance over the group size (scanpy 't-test_overestim_var')
    "deseq2",               # Negative-binomial GLM            (pydeseq2, counts only)
]
METHOD_NAME_MAP: Final[dict[str, str]] = {
    "wilcoxon": "wilcoxon",
    "t_test": "t-test",
    "t_test_overestim_var": "t-test_overestim_var",
    "deseq2": "deseq2",
}
COUNT_ONLY_METHODS: Final[set] = {"deseq2"}
BATCH_SUPPORT:      Final[set] = {"deseq2"}
DE_HEADERS: Final[list] = ["log Fold-Change", "p-value", "FDR", "Avg. Exp. Group 1", "Avg. Exp. Group 2", "Tau", "Specificity"]
DE_NB_COLS: Final[int] = len(DE_HEADERS)  # Number of DE statistic columns per comparison

# FindAllMarkers (each group vs. rest): 11 columns — tested group label, ids, gene name, stable_id, then seven stats
FIND_ALL_MARKERS_GROUP_HEADER: Final[str] = "Compared group"
DE_HEADERS_FIND_ALL: Final[list[str]] = [
    "log Fold-Change",
    "p-value",
    "FDR",
    "Avg. exp. (tested group)",
    "Avg. exp. (other cells)",
    "Tau",
    "Specificity",
]

## Gene specificity metrics
# Specificity = pct.1 / (pct.2 + SPECIFICITY_PSEUDOCOUNT), the Seurat-style ratio of detection rates.
SPECIFICITY_PSEUDOCOUNT: Final[float] = 1e-3
# A cell counts as expressing a gene when its value is strictly above this threshold.
DETECTION_THRESHOLD: Final[float] = 0.0
# Tau is computed either over every category of --group-dataset ("all-groups", default) or over the
# two compared cell sets only ("comparison").
TAU_SCOPES: Final[tuple] = ("all-groups", "comparison")

# Column layout written to /attrs, output.tsv / cat_N.tsv and output.json (must match nber_cols / headers in output.json):
#   pairwise:        ensembl_id, gene_name, stable_id, 7 stats
#   FindAllMarkers:  Compared group, ensembl_id, gene_name, stable_id, 7 stats
# stable_id is /row_attrs/_StableID of the gene row, the only unique row key: ensembl_id (Accession) repeats for R
# make.unique copies (Flg, Flg.1) and for every gene missing from the DB ("__unknown"). It follows gene_name so that
# readers taking the first Ensembl-like header as the gene id (asap_web) still find ensembl_id, and the stats keep
# following the identity block.
DE_ID_HEADERS: Final[list[str]] = ["ensembl_id", "gene_name", "stable_id"]
DE_METADATA_HEADERS_PAIRWISE: Final[list[str]] = DE_ID_HEADERS + DE_HEADERS
DE_METADATA_HEADERS_ALL_MARKERS: Final[list[str]] = [FIND_ALL_MARKERS_GROUP_HEADER] + DE_ID_HEADERS + DE_HEADERS_FIND_ALL

## Streamed methods
# wilcoxon / t_test / t_test_overestim_var on a dense loom dataset never load the matrix, at any size: the statistics
# are streamed over the gene-chunked copy that de_approx.v8.py also uses (<loom>.chunked_by_gene.loom, built once per
# matrix), with the same formulas as scanpy's rank_genes_groups.
STREAM_METHODS: Final[set] = {"wilcoxon", "t-test", "t-test_overestim_var"}
# Tie correction of the Wilcoxon z-score (scanpy tie_correct=True). Single-cell data are mostly zeros, one big tie.
WILCOXON_TIE_CORRECT: Final[bool] = True

## Error handling
class ErrorJSON(Exception):
    """
    Prints a JSON error payload to stdout and exits immediately.
    """
    def __init__(self, message: str):
        super().__init__(message)
        print(json.dumps({"displayed_error": message}, ensure_ascii=False), flush=True) # flush: os._exit() skips stdio flushing, so a piped stdout would lose the message
        os._exit(1)


CELL_UNIVERSE_FILTER_HINT = (
    " A cell-universe filter was applied; this is likely due to too stringent filtering "
    "that removed all cells for this group. Relax or clear the cell filter and retry."
)


def _with_cell_universe_hint(message: str, cell_universe_applied: bool) -> str:
    if not cell_universe_applied:
        return message
    return message + CELL_UNIVERSE_FILTER_HINT


def _preview_parse_args(args: argparse.Namespace) -> tuple[bool, float | None, int, int, int]:
    """Returns (active, cell_fraction_or_none, seed, min_cells, max_cells). Preview is on only when --preview-cell-fraction is set."""
    fr = getattr(args, "preview_cell_fraction", None)
    seed = int(getattr(args, "preview_seed", 42))
    min_cells = int(getattr(args, "preview_min_cells", 1000))
    max_cells = int(getattr(args, "preview_max_cells", 10000))
    if min_cells < 1:
        ErrorJSON("--preview-min-cells must be >= 1")
    if max_cells < 1:
        ErrorJSON("--preview-max-cells must be >= 1")
    if max_cells < min_cells:
        ErrorJSON("--preview-max-cells must be >= --preview-min-cells")
    if fr is None:
        return False, None, seed, min_cells, max_cells
    if fr <= 0.0 or fr > 1.0:
        ErrorJSON("--preview-cell-fraction must be in (0, 1] when set")
    return True, fr, seed, min_cells, max_cells


def _preview_cap_total_cells(cell_idx: np.ndarray, max_cells: int, rng: np.random.Generator) -> np.ndarray:
    cell_idx = np.asarray(cell_idx, dtype=np.intp)
    n = int(cell_idx.size)
    if n <= max_cells:
        return cell_idx
    return np.sort(rng.choice(cell_idx, size=max_cells, replace=False))


def _preview_stratified_cell_indices(
    labels: np.ndarray,
    fraction: float | None,
    rng: np.random.Generator,
    min_cells: int,
    max_cells: int,
) -> np.ndarray:
    labels = np.asarray(labels)
    n = int(labels.shape[0])
    if fraction is None or fraction >= 1.0:
        return np.arange(n, dtype=np.intp)
    picked: list[np.ndarray] = []
    for g in np.unique(labels):
        ix = np.flatnonzero(labels == g)
        ng = int(ix.size)
        if ng < min_cells:
            picked.append(ix)
            continue
        k_frac = int(min(ng, round(fraction * float(ng))))
        k = int(min(ng, max(min_cells, min(max_cells, k_frac))))
        if k >= ng:
            picked.append(ix)
        else:
            picked.append(rng.choice(ix, size=k, replace=False))
    return np.sort(np.concatenate(picked))


## Loom File I/O class
class LoomHandler:
    """
    Wraps h5py access to a loom (HDF5) file with:
      - persistent open/close lifecycle (avoids reopening for every operation)
      - automatic retry on locked file (up to MAX_RETRIES attempts, RETRY_DELAY s apart)
      - clear ErrorJSON on file-not-found or unrecoverable I/O errors
      - context-manager support (with LoomHandler(...) as loom:)
    """

    MAX_RETRIES: int   = 7200  # Open attempts when the file is locked (4 h: a 1M-cell job can hold the write lock for an hour)
    RETRY_DELAY: float = 2.0  # Seconds to wait between retry attempts

    def __init__(self, loom_path: str, mode: str = "r"):
        """
        Parameters
        ----------
        loom_path : str
            Path to the .loom (HDF5) file.
        mode : str
            h5py open mode. Use "r" for read-only (default), "r+" for read-write.
        """
        self._path  = loom_path
        self._mode  = mode
        self._file: h5py.File | None = None

    def open(self) -> None:
        """
        Open the loom file, retrying on BlockingIOError (file locked by another process).
        Raises ErrorJSON immediately on file-not-found or any other OSError.
        """
        if not Path(self._path).is_file():
            ErrorJSON(f"Loom file not found: {self._path}")

        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                if self._mode == "r":  # once no job writes, read without holding the lock: a long read must not block writers
                    h5py.File(self._path, "r").close()
                    self._file = h5py.File(self._path, "r", locking=False)
                else:
                    self._file = h5py.File(self._path, self._mode)
                return
            except BlockingIOError:
                # File is locked — wait and retry
                if attempt == self.MAX_RETRIES:
                    ErrorJSON(f"Loom file is still locked after {self.MAX_RETRIES} attempts: {self._path}")
                if attempt == 1 or attempt % 30 == 0:
                    warnings.warn(f"Loom file locked (attempt {attempt}/{self.MAX_RETRIES}), retrying every {self.RETRY_DELAY:.0f}s ...")
                time.sleep(self.RETRY_DELAY)
            except OSError as exc:
                ErrorJSON(f"Cannot open loom file {self._path!r}: {exc}")

    def close(self) -> None:
        """Close the loom file if it is currently open."""
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> "LoomHandler":
        self.open()
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def _require_open(self) -> h5py.File:
        """Return the open file handle, or raise if the file has not been opened."""
        if self._file is None:
            raise RuntimeError("LoomHandler: file is not open — call open() first.")
        return self._file

    @staticmethod
    def _decode_str_array(arr: np.ndarray) -> np.ndarray:
        """Decode a bytes/object array to a plain Python-str array."""
        if arr.dtype.kind in ("S", "O"):
            return np.array([v.decode() if isinstance(v, (bytes, np.bytes_)) else str(v) for v in arr])
        return arr.astype(str)

    def read_vector(self, dataset_path: str) -> np.ndarray | None:
        """
        Read a 1-D dataset from the open loom file.
        Returns None if the path is absent or does not point to a Dataset.
        """
        f = self._require_open()
        if dataset_path not in f:
            return None
        node = f[dataset_path]
        if not isinstance(node, h5py.Dataset):
            return None
        return node[:]

    def read_matrix(self, dataset_path: str) -> np.ndarray | None:
        """
        Read an expression matrix from the open loom file.
        Returns a dense float64 array of shape (n_genes, n_cells), or None if absent.
        Handles dense datasets and CSR/CSC sparse groups.
        """
        f = self._require_open()
        if dataset_path not in f:
            return None
        node = f[dataset_path]

        # Sparse group (CSR / CSC)
        if isinstance(node, h5py.Group) and all(k in node for k in ("data", "indices", "indptr")):
            enc = node.attrs.get("encoding-type", b"csr_matrix")
            if isinstance(enc, bytes):
                enc = enc.decode()

            shape_attr = node.attrs.get("shape", None)
            if shape_attr is not None:
                shape = tuple(int(x) for x in shape_attr)
            else:
                indptr_len = int(node["indptr"].shape[0]) - 1
                max_idx    = int(np.max(node["indices"][:])) + 1
                shape = (indptr_len, max_idx) if enc == "csr_matrix" else (max_idx, indptr_len)

            mat_data = node["data"][:]
            indices  = node["indices"][:]
            indptr   = node["indptr"][:]
            if enc == "csr_matrix":
                return sp.csr_matrix((mat_data, indices, indptr), shape=shape).toarray().astype(np.float64)
            else:
                return sp.csc_matrix((mat_data, indices, indptr), shape=shape).toarray().astype(np.float64)

        # Dense dataset
        if isinstance(node, h5py.Dataset):
            return node[:].astype(np.float64)

        return None

    def write_dataset(self, dataset_path: str, data: np.ndarray) -> None:
        """Write (or overwrite) a dataset inside the open loom file."""
        f = self._require_open()
        if dataset_path in f:
            del f[dataset_path]
        parent = dataset_path.rsplit("/", 1)[0]
        if parent and parent not in f:
            f.require_group(parent)
        dtype = None
        if isinstance(data, np.ndarray) and data.dtype.kind in ("U", "S", "O"):
            dtype = h5py.string_dtype(encoding="utf-8")
            data = data.astype(object)
        f.create_dataset(dataset_path, data=data, dtype=dtype, compression="gzip", compression_opts=4)

## Output helpers
def _stable_id_strings(raw: np.ndarray | None, n_genes: int) -> list[str] | None:
    """
    /row_attrs/_StableID as one string per gene row, or None when the loom has no usable _StableID.
    Integers are written without a decimal part so they compare equal to the loom values as text.
    """
    if raw is None:
        return None
    arr = np.asarray(raw).reshape(-1)
    if int(arr.shape[0]) != int(n_genes):
        return None
    if arr.dtype.kind in ("i", "u"):
        return [str(int(v)) for v in arr]
    if arr.dtype.kind == "f":
        return [str(int(v)) if np.isfinite(v) else "" for v in arr]
    return [v.strip() for v in LoomHandler._decode_str_array(arr).tolist()]

def write_tsv(out_path: str, ens_ids: list[str], gene_names: list[str], stable_ids: list[str], rows: list[tuple]) -> str:
    """
    Write DE results to a TSV file.
    rows is a list of (group_label | None, lfc, pvals, fdr, ave_g1, ave_g2, tau, specificity).
    If group_label is not None for the first entry, a leading 'group' column is included.
    """
    has_group = rows[0][0] is not None
    headers   = list(DE_METADATA_HEADERS_ALL_MARKERS) if has_group else list(DE_METADATA_HEADERS_PAIRWISE)
    n_genes   = len(gene_names)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\t".join(headers) + "\n")
        for grp, lfc, pvals, fdr, ave_g1, ave_g2, tau, spec in rows:
            pvals_for_sort = np.where(np.isnan(pvals), np.inf, pvals)  # NaN → inf so they sort last
            sort_idx = np.lexsort((-lfc, pvals_for_sort))  # primary: ascending p-value; secondary: descending lfc
            for i in sort_idx:
                row = []
                if has_group:
                    row.append(grp)
                row += [
                    ens_ids[i],
                    gene_names[i],
                    stable_ids[i],
                    f"{lfc[i]}"   if not np.isnan(lfc[i])   else "NA",
                    f"{pvals[i]}" if not np.isnan(pvals[i]) else "NA",
                    f"{fdr[i]}"   if not np.isnan(fdr[i])   else "NA",
                    f"{ave_g1[i]}",
                    f"{ave_g2[i]}",
                    f"{tau[i]}"   if not np.isnan(tau[i])   else "NA",
                    f"{spec[i]}"  if not np.isnan(spec[i])  else "NA",
                ]
                fh.write("\t".join(row) + "\n")
    return out_path

def write_volcano_json(logfc: np.ndarray, pvals: np.ndarray, gene_names: list[str], ens_ids: list[str], output_dir: str) -> str | None:
    """Writes a plotly volcano plot to output.plot.json."""
    try:
        import plotly.graph_objects as go

        not_na = ~(np.isnan(logfc) | np.isnan(pvals) | (pvals < 0))
        x      = logfc[not_na]
        # p-values that underflow to 0 are the strongest hits: plot them at the smallest non-zero p-value instead of dropping them
        p_pos  = pvals[not_na & (pvals > 0)]
        p_min  = float(p_pos.min()) if p_pos.size else float(np.finfo(np.float64).tiny)
        y      = -np.log10(np.maximum(pvals[not_na], p_min))
        na_idx = np.where(not_na)[0]
        text   = [
            f"log FC: {lfc:.3f}<br>p-value: {pv:.3e}"
            f"<br>Ensembl: {ens_ids[i]}<br>Gene: {gene_names[i]}"
            for lfc, pv, i in zip(x, pvals[not_na], na_idx)
        ]
        fig = go.Figure(go.Scatter(x=x, y=y, mode="markers", text=text, hoverinfo="text", marker=dict(size=4, opacity=0.7)))
        fig.update_layout(title="Volcano plot", xaxis_title="log Fold-Change", yaxis_title="-log10(p-value)")
        out_path = os.path.join(output_dir, "output.plot.json")
        fig.write_json(out_path)
        return out_path
    except Exception as exc:
        warnings.warn(f"Could not generate volcano plot: {exc}")
        return None

def _unique_categories_sorted(groups: np.ndarray) -> list[str]:
    """
    Unique category labels from a 1-D loom metadata vector, sorted alphanumerically
    (same ordering as Ruby Array#sort on strings).
    """
    labels = [str(x) for x in groups.tolist()]
    return sorted(set(labels))

def build_result_json(
    output_dataset: str | None,
    nber_rows: int,
    unique_groups: list[str] | None = None,
) -> dict:
    """
    Build the output.json metadata dict for the /attrs dataset.
    nber_cols and headers match the matrix from build_metadata_matrix_* (same order as
    column_names on the HDF5 node). Uses key "headers" (plural) for Rails finish_run.
    """
    if unique_groups is not None:
        # FindAllMarkers: 11 columns — compared group, ids, gene name, stable_id, then seven vs-rest statistics
        return {
            "metadata": [
                {
                    "name":      output_dataset,
                    "on":        "GLOBAL",
                    "type":      "NUMERIC",
                    "nber_cols": len(DE_METADATA_HEADERS_ALL_MARKERS),
                    "nber_rows": nber_rows,
                    "headers":  list(DE_METADATA_HEADERS_ALL_MARKERS),
                    "groups":   unique_groups,
                }
            ]
        }
    # Single-marker or two-group: one row per gene after sorting — ensembl_id, gene_name, stable_id, then DE_HEADERS
    return {
        "metadata": [
            {
                "name":      output_dataset,
                "on":        "GLOBAL",
                "type":      "NUMERIC",
                "nber_cols": len(DE_METADATA_HEADERS_PAIRWISE),
                "nber_rows": nber_rows,
                "headers":  list(DE_METADATA_HEADERS_PAIRWISE),
            }
        ]
    }

def build_metadata_matrix_single(ens_ids: list[str], gene_names: list[str], stable_ids: list[str], lfc: np.ndarray, pvals: np.ndarray, fdr: np.ndarray, ave_g1: np.ndarray, ave_g2: np.ndarray, tau: np.ndarray, specificity: np.ndarray) -> tuple[np.ndarray, list[str]]:
    headers = list(DE_METADATA_HEADERS_PAIRWISE)
    # Sort: ascending p-value (NaN last), secondary: descending lfc
    pvals_for_sort = np.where(np.isnan(pvals), np.inf, pvals)
    sort_idx = np.lexsort((-lfc, pvals_for_sort))
    ens_ids_s   = [ens_ids[i]   for i in sort_idx]
    gene_names_s = [gene_names[i] for i in sort_idx]
    stable_ids_s = [stable_ids[i] for i in sort_idx]
    lfc_s   = lfc[sort_idx];   pvals_s = pvals[sort_idx]
    fdr_s   = fdr[sort_idx];   ave_g1_s = ave_g1[sort_idx];  ave_g2_s = ave_g2[sort_idx]
    tau_s   = tau[sort_idx];   spec_s   = specificity[sort_idx]
    data = np.column_stack([
        np.array(ens_ids_s, dtype=object),
        np.array(gene_names_s, dtype=object),
        np.array(stable_ids_s, dtype=object),
        np.array([f"{v}" if not np.isnan(v) else "NA" for v in lfc_s], dtype=object),
        np.array([f"{v}" if not np.isnan(v) else "NA" for v in pvals_s], dtype=object),
        np.array([f"{v}" if not np.isnan(v) else "NA" for v in fdr_s], dtype=object),
        np.array([f"{v}" for v in ave_g1_s], dtype=object),
        np.array([f"{v}" for v in ave_g2_s], dtype=object),
        np.array([f"{v}" if not np.isnan(v) else "NA" for v in tau_s], dtype=object),
        np.array([f"{v}" if not np.isnan(v) else "NA" for v in spec_s], dtype=object),
    ])
    return data, headers

def build_metadata_matrix_all_markers(ens_ids: list[str], gene_names: list[str], stable_ids: list[str], unique_groups: list[str], all_results: dict[str, tuple[np.ndarray, ...]]) -> tuple[np.ndarray, list[str]]:
    """
    Builds the metadata matrix for FindAllMarkers in the same tall format as the TSV:
    one row per gene per group, sorted by ascending p-value then descending lfc,
    with a leading 'group' column. Matches write_tsv() output exactly.
    """
    headers = list(DE_METADATA_HEADERS_ALL_MARKERS)
    rows = []
    for grp in unique_groups:
        pvals, padj, lfc, ave_g1, ave_g2, tau, spec = all_results[grp]
        pvals_for_sort = np.where(np.isnan(pvals), np.inf, pvals)
        sort_idx = np.lexsort((-lfc, pvals_for_sort))
        for i in sort_idx:
            rows.append([
                str(grp),
                str(ens_ids[i]),
                str(gene_names[i]),
                str(stable_ids[i]),
                f"{lfc[i]}"   if not np.isnan(lfc[i])   else "NA",
                f"{pvals[i]}" if not np.isnan(pvals[i]) else "NA",
                f"{padj[i]}"  if not np.isnan(padj[i])  else "NA",
                f"{ave_g1[i]}",
                f"{ave_g2[i]}",
                f"{tau[i]}"   if not np.isnan(tau[i])   else "NA",
                f"{spec[i]}"  if not np.isnan(spec[i])  else "NA",
            ])
    return np.array(rows, dtype=object), headers

def write_metadata_dataset(loom_path: str, dataset_path: str, data: np.ndarray, headers: list[str]) -> str:
    """Writes metadata dataset under /attrs and stores the column names as an attribute."""
    if not dataset_path.startswith("/attrs/"):
        ErrorJSON("--write-metadata path should refer to the /attrs/ path (e.g. /attrs/_de_2_wilcoxon)")
    if data.ndim != 2:
        ErrorJSON(f"Metadata matrix must be 2-D, got shape {data.shape!r}")
    if data.shape[1] != len(headers):
        ErrorJSON(
            f"Metadata column mismatch: dataset has {data.shape[1]} columns but {len(headers)} headers {headers!r}"
        )
    # Object tables (FindAllMarkers + pairwise): force plain str per cell so HDF5 vlen UTF-8 write
    # does not coerce or drop the leading category column.
    if data.dtype == object and data.ndim == 2:
        r, c = data.shape
        norm = np.empty((r, c), dtype=object)
        for i in range(r):
            for j in range(c):
                v = data[i, j]
                norm[i, j] = "" if v is None else str(v)
        data = norm

    with LoomHandler(loom_path, mode="r+") as loom:
        loom.write_dataset(dataset_path, data)
        node = loom._require_open()[dataset_path]
        if "column_names" in node.attrs:
            del node.attrs["column_names"]
        node.attrs["column_names"] = np.array(headers, dtype=h5py.string_dtype(encoding="utf-8"))
    return dataset_path

def _count_tested(pvals: np.ndarray) -> int:
    return int(np.sum(~np.isnan(pvals)))

def _count_significant(fdr: np.ndarray, cutoff: float = 0.05) -> int:
    return int(np.sum((~np.isnan(fdr)) & (fdr <= cutoff)))

## Gene specificity metrics (tau + pct-based specificity score)
def _gene_block_rows(n_cells: int, target_elements: int = 32_000_000) -> int:
    """Gene rows per block so one dense float32 block stays around 128 MB."""
    return max(1, int(target_elements // max(int(n_cells), 1)))

def _column_sums_blocked(matrix, gblock: int | None = None) -> np.ndarray:
    """Per-cell library sizes (sum over genes). Works on an ndarray or an h5py Dataset."""
    n_genes, n_cells = int(matrix.shape[0]), int(matrix.shape[1])
    gblock = gblock or _gene_block_rows(n_cells)
    out = np.zeros(n_cells, dtype=np.float64)
    for g0 in range(0, n_genes, gblock):
        g1 = min(n_genes, g0 + gblock)
        out += np.asarray(matrix[g0:g1, :], dtype=np.float64).sum(axis=0)
    return out

def _count_scale_from_library_sizes(lib_sizes: np.ndarray) -> np.ndarray:
    """Per-cell factor that normalizes counts to 10 000 per cell (0 for empty cells)."""
    lib = np.asarray(lib_sizes, dtype=np.float64).ravel()
    scale = np.zeros(lib.shape[0], dtype=np.float64)
    np.divide(1e4, lib, out=scale, where=lib > 0)
    return scale

def _blocked_detection_and_means(
    matrix,
    masks: list[np.ndarray],
    scale: np.ndarray | None = None,
    log1p: bool = False,
    gblock: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    One blocked pass over genes computing, for each mask:
      - detection fraction: share of cells in the mask with value > DETECTION_THRESHOLD (Seurat's pct.x)
      - mean expression:    mean over the cells in the mask

    matrix : (n_genes, n_cells) ndarray or h5py Dataset (streaming path).
    masks  : list of boolean arrays of length n_cells; they need not be disjoint.
    scale / log1p : optional per-cell scaling then log1p applied before the means only
                    (counts → 10k + log1p, same scale the DE tests use). Detection is always
                    computed on the input values — a positive monotone transform cannot change it.

    Sums are accumulated as (block_mask_products).T so no gene loop runs in Python; blocks keep
    peak memory bounded for looms too large to densify twice.

    Returns (pct, means, n_per_mask): pct/means shape (n_masks, n_genes), n_per_mask shape (n_masks,).
    NaN for masks that contain no cell.
    """
    if not masks:
        ErrorJSON("Internal error: no cell mask given for the specificity metrics.")
    n_genes, n_cells = int(matrix.shape[0]), int(matrix.shape[1])
    gblock = gblock or _gene_block_rows(n_cells)
    n_masks = len(masks)

    M = np.zeros((n_cells, n_masks), dtype=np.float32)  # one-hot membership, one column per mask
    for k, m in enumerate(masks):
        mm = np.asarray(m, dtype=bool).ravel()
        if mm.shape[0] != n_cells:
            ErrorJSON("Internal error: specificity mask length does not match the number of cells.")
        M[mm, k] = 1.0
    n_per = M.sum(axis=0, dtype=np.float64)

    det = np.zeros((n_masks, n_genes), dtype=np.float64)
    tot = np.zeros((n_masks, n_genes), dtype=np.float64)
    scale32 = None if scale is None else np.asarray(scale, dtype=np.float32).ravel()

    for g0 in range(0, n_genes, gblock):
        g1 = min(n_genes, g0 + gblock)
        block = np.asarray(matrix[g0:g1, :], dtype=np.float32, order="C")
        det[:, g0:g1] = ((block > DETECTION_THRESHOLD).astype(np.float32) @ M).T
        if scale32 is not None:
            block = block * scale32
        if log1p:
            np.log1p(block, out=block)
        tot[:, g0:g1] = (block @ M).T

    denom = n_per[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        pct   = np.where(denom > 0, det / denom, np.nan)
        means = np.where(denom > 0, tot / denom, np.nan)
    return pct, means, n_per

def compute_tau(group_means: np.ndarray) -> np.ndarray:
    """
    Tau specificity index (Yanai et al. 2005), per gene, from mean expression per group:

        tau = sum_i (1 - x_i / max_i(x_i)) / (n_groups - 1)

    tau = 0 → the gene is expressed at the same level in every group (housekeeping-like);
    tau = 1 → the gene is expressed in a single group only (perfect marker).
    Negative means are clipped to 0. NaN when fewer than 2 groups are available or when the
    gene is not detected anywhere (max = 0).

    group_means : (n_groups, n_genes)
    """
    x = np.asarray(group_means, dtype=np.float64)
    if x.ndim != 2:
        ErrorJSON("Internal error: compute_tau expects a (n_groups, n_genes) matrix.")
    n_groups, n_genes = x.shape
    tau = np.full(n_genes, np.nan)
    if n_groups < 2:
        return tau
    x = np.clip(np.where(np.isfinite(x), x, 0.0), 0.0, None)
    xmax = x.max(axis=0)
    ok = xmax > 0
    if np.any(ok):
        tau[ok] = np.sum(1.0 - (x[:, ok] / xmax[ok]), axis=0) / float(n_groups - 1)
    return tau

def compute_specificity(pct1: np.ndarray, pct2: np.ndarray, pseudocount: float = SPECIFICITY_PSEUDOCOUNT) -> np.ndarray:
    """
    Seurat-style specificity score: pct.1 / (pct.2 + pseudocount), where pct.x is the fraction of
    cells expressing the gene in each compared set. The pseudocount (1e-3) keeps the score finite
    when the gene is undetected in group 2; high values flag genes restricted to group 1.
    """
    p1 = np.asarray(pct1, dtype=np.float64)
    p2 = np.asarray(pct2, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return p1 / (p2 + float(pseudocount))

def _tau_category_masks(
    group_labels: np.ndarray,
    universe_mask: np.ndarray | None = None,
    exclude_labels: tuple = (),
) -> list[np.ndarray]:
    """One boolean mask per category present in group_labels (restricted to universe_mask)."""
    labels = np.asarray(group_labels).astype(str)
    universe = np.ones(labels.shape[0], dtype=bool) if universe_mask is None else np.asarray(universe_mask, dtype=bool)
    excluded = set(exclude_labels)
    masks: list[np.ndarray] = []
    for cat in sorted({str(v) for v in labels[universe].tolist()} - excluded):
        m = (labels == cat) & universe
        if bool(m.any()):
            masks.append(m)
    return masks

def specificity_metrics_pairwise(
    matrix,
    mask1: np.ndarray,
    mask2: np.ndarray,
    group_labels: np.ndarray | None = None,
    tau_universe_mask: np.ndarray | None = None,
    tau_scope: str = "all-groups",
    is_count: bool = False,
    exclude_labels: tuple = (),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Tau and specificity for a single comparison (single-marker or two-group mode).

    Specificity always uses the two compared cell sets: pct(mask1) / (pct(mask2) + 1e-3).
    Tau uses every category of group_labels inside tau_universe_mask when tau_scope is
    "all-groups" (a gene-level specificity independent of the contrast), or the two compared
    sets only when tau_scope is "comparison".

    masks and group_labels are full-length (n_cells of matrix); cells outside both masks are
    ignored for the specificity score.
    Returns (tau, specificity), each shape (n_genes,).
    """
    masks = [np.asarray(mask1, dtype=bool), np.asarray(mask2, dtype=bool)]
    n_comparison_masks = len(masks)
    if tau_scope == "all-groups" and group_labels is not None:
        masks += _tau_category_masks(group_labels, tau_universe_mask, exclude_labels)

    scale = None
    log1p = False
    if is_count:
        # Tau on counts is computed on 10k-normalized log1p values, i.e. the scale the DE tests use,
        # so that uneven sequencing depth between groups does not drive the score.
        scale = _count_scale_from_library_sizes(_column_sums_blocked(matrix))
        log1p = True

    pct, means, n_per = _blocked_detection_and_means(matrix, masks, scale=scale, log1p=log1p)
    specificity = compute_specificity(pct[0], pct[1])

    if len(masks) > n_comparison_masks:  # tau over the categories of the annotation column
        tau_means, tau_n = means[n_comparison_masks:], n_per[n_comparison_masks:]
    else:                                # tau over the two compared cell sets
        tau_means, tau_n = means[:n_comparison_masks], n_per[:n_comparison_masks]
    tau = compute_tau(tau_means[tau_n > 0])
    return tau, specificity

def specificity_metrics_all_markers(
    matrix,
    group_labels: np.ndarray,
    unique_groups: list[str],
    keep_mask: np.ndarray | None = None,
    is_count: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Tau and per-group specificity for FindAllMarkers, in one pass over the matrix.

    Tau is a single per-gene vector over all groups in unique_groups (it does not depend on which
    group is being tested). Specificity for group g is pct(g) / (pct(rest) + 1e-3) where "rest" is
    every kept cell outside g — derived exactly from the per-group detection counts, so no extra
    pass over the matrix is needed.

    Returns (tau, {group: specificity}).
    """
    labels = np.asarray(group_labels).astype(str)
    keep = np.ones(labels.shape[0], dtype=bool) if keep_mask is None else np.asarray(keep_mask, dtype=bool)
    masks = [(labels == str(grp)) & keep for grp in unique_groups]

    scale = None
    log1p = False
    if is_count:
        scale = _count_scale_from_library_sizes(_column_sums_blocked(matrix))
        log1p = True

    pct, means, n_per = _blocked_detection_and_means(matrix, masks, scale=scale, log1p=log1p)

    det = np.where(np.isnan(pct), 0.0, pct) * n_per[:, None]  # back to detected-cell counts
    det_total = det.sum(axis=0)
    n_total = float(n_per.sum())

    specificity: dict[str, np.ndarray] = {}
    for i, grp in enumerate(unique_groups):
        n_rest = n_total - float(n_per[i])
        if n_rest <= 0:
            pct_rest = np.full(det_total.shape[0], np.nan)
        else:
            pct_rest = (det_total - det[i]) / n_rest
        specificity[str(grp)] = compute_specificity(pct[i], pct_rest)

    tau = compute_tau(means[n_per > 0])
    return tau, specificity

## DE method runners
def run_scanpy_method(
    data_matrix:  np.ndarray,   # (n_genes, n_cells) — already subset to G1 + G2 cells
    group_labels: np.ndarray,   # 1-D int array: 1 or 2 per cell
    gene_names:   list[str],
    method:       str,
    is_count:     bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Wraps scanpy.tl.rank_genes_groups for any native scanpy method.
    Returns (pvals, padj, lfc, ave_g1, ave_g2) all shape (n_genes,), NaN for genes not returned.
    """
    import anndata as ad # Lazy loading
    import scanpy as sc # Lazy loading

    n_genes, n_cells = data_matrix.shape

    adata = ad.AnnData(X=data_matrix.T.astype(np.float32))
    adata.obs_names = [f"cell_{i}" for i in range(n_cells)]
    adata.var_names = [str(i) for i in range(n_genes)] # Positional keys: gene names can be duplicated, so they cannot be used to map results back
    adata.obs["group"] = pd.Categorical([str(g) for g in group_labels], categories=["1", "2"])

    sc.settings.verbosity = 0
    if is_count:
        # Normalize to 10 000 counts per cell, then log1p-transform. This ensures rank_genes_groups computes LFC on a comparable log scale.
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
    # scanpy's LFC = log2((expm1(mean_g1) + 1e-9) / (expm1(mean_g2) + 1e-9)) on the log1p-scale means, i.e. it assumes log1p (natural log) input.
    with warnings.catch_warnings(): # PerformanceWarning: DataFrame is highly fragmented. [...]
        warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning, module="scanpy")
        sc.tl.rank_genes_groups(adata, groupby="group", groups=["1"], reference="2", method=method, use_raw=False, n_genes=n_genes, tie_correct=WILCOXON_TIE_CORRECT)

    res          = adata.uns["rank_genes_groups"]
    result_genes = np.array(res["names"]["1"])
    result_pvals = np.array(res["pvals"]["1"])
    result_padj  = np.array(res["pvals_adj"]["1"])
    result_lfc   = np.array(res["logfoldchanges"]["1"])

    # Map result_genes (scanpy order) → original indices in one shot
    original_idx = np.asarray(result_genes).astype(np.intp) # var_names are positional keys

    pvals = np.full(n_genes, np.nan)
    lfc   = np.full(n_genes, np.nan)
    padj  = np.full(n_genes, np.nan)
    pvals[original_idx] = result_pvals
    lfc[original_idx]   = result_lfc
    padj[original_idx]  = result_padj

    # Averages computed on the original input matrix (--input-dataset values, before any normalization/log-transform).
    # np.asarray + ravel guards against adata.X being sparse after preprocessing (sparse .mean() returns a matrix, not a 1-D array).
    mask_1 = group_labels == 1
    mask_2 = group_labels == 2
    ave_g1 = data_matrix[:, mask_1].mean(axis=1)  # shape (n_genes,)
    ave_g2 = data_matrix[:, mask_2].mean(axis=1)

    return pvals, padj, lfc, ave_g1, ave_g2

def run_scanpy_all_markers(
    data_matrix:  np.ndarray,   # (n_genes, n_cells) — all cells
    group_labels: np.ndarray,   # 1-D str array: group name per cell
    gene_names:   list[str],
    method:       str,
    is_count:     bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Runs scanpy.tl.rank_genes_groups for ALL groups simultaneously vs. rest
    (equivalent to Seurat's FindAllMarkers). This is a single-pass operation —
    much faster than looping over groups individually.

    Returns a dict keyed by group name:
        group_name → (pvals, padj, lfc, ave_g1, ave_g2)  each shape (n_genes,)
    where ave_g1 is the mean expression of that group and ave_g2 is the mean
    of all remaining cells.
    """
    import anndata as ad
    import scanpy as sc

    n_genes, n_cells = data_matrix.shape
    unique_groups = sorted(set(group_labels))

    adata = ad.AnnData(X=data_matrix.T.astype(np.float32))
    adata.obs_names = [f"cell_{i}" for i in range(n_cells)]
    adata.var_names = [str(i) for i in range(n_genes)] # Positional keys: gene names can be duplicated, so they cannot be used to map results back
    adata.obs["group"] = pd.Categorical(group_labels.tolist(), categories=unique_groups)

    sc.settings.verbosity = 0
    if is_count:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

    # Single pass: all groups vs. rest simultaneously
    with warnings.catch_warnings(): # PerformanceWarning: DataFrame is highly fragmented. [...]
        warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning, module="scanpy")
        sc.tl.rank_genes_groups(adata, groupby="group", reference="rest", method=method, use_raw=False, n_genes=n_genes, tie_correct=WILCOXON_TIE_CORRECT)

    res = adata.uns["rank_genes_groups"]

    results: dict = {}
    for grp in unique_groups:
        result_genes = np.array(res["names"][grp])
        result_pvals = np.array(res["pvals"][grp])
        result_padj  = np.array(res["pvals_adj"][grp])
        result_lfc   = np.array(res["logfoldchanges"][grp])

        # Map result_genes (scanpy order) → original indices in one shot
        original_idx = np.asarray(result_genes).astype(np.intp) # var_names are positional keys

        pvals = np.full(n_genes, np.nan)
        lfc   = np.full(n_genes, np.nan)
        padj  = np.full(n_genes, np.nan)
        pvals[original_idx] = result_pvals
        lfc[original_idx]   = result_lfc
        padj[original_idx]  = result_padj

        # np.asarray + ravel guards against adata.X being sparse after preprocessing (sparse .mean() returns a matrix, not a 1-D array).
        mask_grp  = np.array(group_labels) == grp
        mask_rest = ~mask_grp
        ave_g1 = data_matrix[:, mask_grp].mean(axis=1)    # shape (n_genes,), original input-dataset values
        ave_g2 = data_matrix[:, mask_rest].mean(axis=1)

        results[grp] = (pvals, padj, lfc, ave_g1, ave_g2)

    return results

def run_deseq2(
    data_matrix:  np.ndarray,         # (n_genes, n_cells), integer counts
    group_labels: np.ndarray,         # 1-D int array: 1 or 2 per cell
    batch_data:   np.ndarray | None,  # (n_cells, n_covariates) or None
    batch_names:  list[str],          # This method allows for batch as covariate in the model
    gene_names:   list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Runs DESeq2 via pydeseq2 (counts required).
    Returns (pvals, padj, lfc, ave_g1, ave_g2) all shape (n_genes,), NaN for untested genes.
    """
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds  import DeseqStats

    n_genes, n_cells = data_matrix.shape
    counts   = np.round(data_matrix.T).astype(int)  # cells x genes
    cell_ids = [f"cell_{i}" for i in range(n_cells)]

    meta = pd.DataFrame({"group": [str(g) for g in group_labels]}, index=cell_ids)
    # Covariates get internal names (batch_0, batch_1, ...): the loom column names can contain characters that are
    # invalid in a design formula (".", "-", spaces, leading digit), collide after "_" stripping, or be called "group".
    batch_factors: list[str] = []
    if batch_data is not None:
        for j, _bname in enumerate(batch_names):
            batch_factors.append(f"batch_{j}")
            meta[f"batch_{j}"] = batch_data[:, j].astype(str)

    gene_keys      = [str(i) for i in range(n_genes)] # Positional keys: gene names can be duplicated (reindex would fail)
    counts_df      = pd.DataFrame(counts, index=cell_ids, columns=gene_keys)
    design_factors = batch_factors + ["group"]
    design = "~ " + " + ".join(design_factors)

    dds = DeseqDataSet(counts=counts_df, metadata=meta, design=design, quiet=True, n_cpus = 1) # n_cpus intentionally set to 1: pydeseq2 multiprocessing triggers a Python 3.12 ResourceTracker bug (ChildProcessError on worker cleanup). Single-threaded is also typically faster for per-group DESeq2 runs due to joblib spawn overhead.
    with warnings.catch_warnings(): # UserWarning: Every gene contains at least one zero, cannot compute log geometric means. Switching to iterative mode.
        warnings.filterwarnings("ignore", category=UserWarning, message="Every gene contains at least one zero")
        dds.deseq2()

    stat_res = DeseqStats(dds, contrast=("group", "1", "2"), quiet=True)
    stat_res.summary()
    df = stat_res.results_df

    # Reindex by gene_keys in one vectorised step; genes absent from results become NaN.
    df_reindexed = df.reindex(gene_keys)
    pvals = df_reindexed["pvalue"].to_numpy()
    padj  = df_reindexed["padj"].to_numpy()
    lfc   = df_reindexed["log2FoldChange"].to_numpy()

    # Averages computed on the original input count matrix (--input-dataset values).
    mask_1 = np.array(meta["group"] == "1")
    mask_2 = np.array(meta["group"] == "2")
    ave_g1 = data_matrix[:, mask_1].mean(axis=1)   # shape (n_genes,)
    ave_g2 = data_matrix[:, mask_2].mean(axis=1)

    return pvals, padj, lfc, ave_g1, ave_g2

def run_deseq2_all_markers(
    data_matrix:  np.ndarray,         # (n_genes, n_cells), integer counts
    group_labels: np.ndarray,         # 1-D str array: group name per cell
    batch_data:   np.ndarray | None,
    batch_names:  list[str],
    gene_names:   list[str],
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Runs DESeq2 for ALL groups vs. rest (FindAllMarkers equivalent for DESeq2).
    Loops once per group — unavoidable since DESeq2 is inherently pairwise.

    Returns a dict keyed by group name:
        group_name → (pvals, padj, lfc, ave_g1, ave_g2)  each shape (n_genes,)
    """
    unique_groups = sorted(set(group_labels.tolist()))
    results: dict = {}

    for grp in unique_groups:
        binary_labels = np.where(group_labels == grp, 1, 2).astype(int)
        pvals, padj, lfc, ave_g1, ave_g2 = run_deseq2(data_matrix, binary_labels, batch_data, batch_names, gene_names)
        results[grp] = (pvals, padj, lfc, ave_g1, ave_g2)

    return results

## Streaming runners (wilcoxon / t-tests on a dense loom dataset)
# The matrix is never loaded: one pass over the gene-chunked sidecar gives, per gene and per group of cells, the rank
# sum (zeros ranked once as one tie block), the tie term, the sums of the tested values and of their squares, the sum
# of the input values and the number of expressing cells (de_t_test_approx_stream.group_stats_stream). The tests below
# then apply scanpy's rank_genes_groups formulas to these sums, so the results equal run_scanpy_method /
# run_scanpy_all_markers up to float rounding (summation order).
class StreamInput:
    """The loom matrix to stream, and the loom columns of the cells analysed (after cell universe and preview)."""

    def __init__(self, loom_path: str, input_dataset: str, n_cells_full: int):
        self.loom_path = loom_path
        self.input_dataset = input_dataset
        self.n_cells_full = int(n_cells_full)
        self.active_idx = np.arange(self.n_cells_full, dtype=np.intp)

    def code_vector(self, local_codes: np.ndarray) -> np.ndarray:
        """Per-cell codes of the analysed cells (-1 = unused) placed on the full loom cell axis."""
        code = np.full(self.n_cells_full, -1, dtype=np.int32)
        code[self.active_idx] = np.asarray(local_codes, dtype=np.int32)
        return code

def _use_stream(node, method: str) -> bool:
    return method in STREAM_METHODS and isinstance(node, h5py.Dataset) and node.ndim == 2

def _stream_scales_fn(stream_input: StreamInput, is_count: bool):
    """For count input: per-cell divisor of scanpy normalize_total(target_sum=1e4) (float32 arithmetic, zero sums
    divided by 1) and the 1e4 / library size factor of the tau means; library sizes as in de_approx streaming."""
    if not is_count:
        return None
    import de_t_test_approx_stream as de_stream

    def scales(matrix):
        lib = de_stream.library_sizes(stream_input.loom_path, stream_input.input_dataset, matrix, int(matrix.shape[1]))
        divisor = np.asarray(lib, dtype=np.float32) / np.float32(1e4)
        divisor = divisor + (divisor == 0)
        tau_scale = _count_scale_from_library_sizes(lib).astype(np.float32)
        return divisor, tau_scale
    return scales

def _scanpy_mean_var(s1: np.ndarray, s2: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """fast_array_utils.stats.mean_var(x, axis=0, correction=1) from the sums of x and of float32 x**2."""
    mean = s1 / n
    var = s2 / n - mean ** 2
    if n != 1:
        var *= n / (n - 1)
    return mean, var

def _scanpy_lfc(mean1: np.ndarray, mean2: np.ndarray) -> np.ndarray:
    """rank_genes_groups log2 fold change on the log1p-scale means, stored as float32 like adata.uns."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        lfc = np.log2((np.expm1(mean1) + 1e-9) / (np.expm1(mean2) + 1e-9))
    return lfc.astype(np.float32).astype(np.float64)

def _scanpy_bh(pvals: np.ndarray) -> np.ndarray:
    from statsmodels.stats.multitest import multipletests
    p = np.array(pvals, dtype=np.float64)
    p[np.isnan(p)] = 1
    return multipletests(p, alpha=0.05, method="fdr_bh")[1]

def _scanpy_wilcoxon(rank_sum: np.ndarray, tie: np.ndarray, n_active: int, m_active: int, pairwise: bool) -> np.ndarray:
    """rank_genes_groups Wilcoxon p-values: group of n_active cells against a reference of m_active cells
    (pairwise) or against the rest (n_cells = n_active + m_active), z-score with the normal approximation."""
    from scipy import stats
    n_cells = n_active + m_active
    with np.errstate(divide="ignore", invalid="ignore"):
        if WILCOXON_TIE_CORRECT:
            size = np.float64(n_cells)
            coef = 1.0 - tie / (size ** 3 - size) if size >= 2 else np.ones_like(tie)
        else:
            coef = 1
        if pairwise:
            std_dev = np.sqrt(coef * n_active * m_active * (n_active + m_active + 1) / 12.0)
            scores = (rank_sum - (n_active * ((n_active + m_active + 1) / 2.0))) / std_dev
        else:
            std_dev = np.sqrt(coef * n_active * (n_cells - n_active) * (n_cells + 1) / 12.0)
            scores = (rank_sum - (n_active * (n_cells + 1) / 2.0)) / std_dev
    scores = np.asarray(scores, dtype=np.float64)
    scores[np.isnan(scores)] = 0
    return 2 * stats.distributions.norm.sf(np.abs(scores))

def _scanpy_t_test(mean1, var1, n1: int, mean2, var2, n2: int, method: str) -> np.ndarray:
    """rank_genes_groups t-test p-values (Welch); t-test_overestim_var uses the group size for the reference too."""
    from scipy import stats
    ns_rest = n2 if method == "t-test" else n1
    with np.errstate(invalid="ignore", divide="ignore"):
        _, pvals = stats.ttest_ind_from_stats(
            mean1=mean1, std1=np.sqrt(var1), nobs1=n1, mean2=mean2, std2=np.sqrt(var2), nobs2=ns_rest, equal_var=False,
        )
    pvals = np.asarray(pvals, dtype=np.float64)
    pvals[np.isnan(pvals)] = 1
    return pvals

def _stream_group_stats(stream_input: StreamInput, code_local: np.ndarray, n_codes: int,
                        tau_local: np.ndarray, n_tau: int, method: str, is_count: bool) -> dict:
    import de_t_test_approx_stream as de_stream
    try:
        return de_stream.group_stats_stream(
            stream_input.loom_path,
            stream_input.input_dataset,
            stream_input.code_vector(code_local),
            n_codes,
            stream_input.code_vector(tau_local),
            n_tau,
            ranks=method == "wilcoxon",
            scales_fn=_stream_scales_fn(stream_input, is_count),
        )
    except (ValueError, OSError) as exc:  # OSError: loom still locked after the retry window
        ErrorJSON(str(exc))

def run_stream_pairwise(
    stream_input: StreamInput,
    cell_group: np.ndarray,          # per analysed cell: 1 = group 1, 2 = group 2, 0 = not tested
    method: str,
    is_count: bool,
    group_labels: np.ndarray,        # --group-dataset labels of the analysed cells (tau categories)
    tau_universe_mask: np.ndarray,
    tau_scope: str,
) -> tuple[np.ndarray, ...]:
    """run_scanpy_method + specificity_metrics_pairwise in one pass: (pvals, padj, lfc, ave_g1, ave_g2, tau, specificity)."""
    code = np.where(cell_group == 1, 0, np.where(cell_group == 2, 1, -1))
    if tau_scope == "all-groups":
        labels = np.asarray(group_labels).astype(str)
        universe = np.asarray(tau_universe_mask, dtype=bool)
        tau_cats = sorted({str(v) for v in labels[universe].tolist()})
        tau_code = np.full(labels.shape[0], -1, dtype=np.int32)
        for t, cat in enumerate(tau_cats):
            tau_code[(labels == cat) & universe] = t
        n_tau = len(tau_cats)
    else:  # tau over the two compared cell sets
        tau_code, n_tau = code, 2
    st = _stream_group_stats(stream_input, code, 2, tau_code, n_tau, method, is_count)

    n1, n2 = int(st["n"][0]), int(st["n"][1])
    mean1, var1 = _scanpy_mean_var(st["s1"][0], st["s2"][0], n1)
    mean2, var2 = _scanpy_mean_var(st["s1"][1], st["s2"][1], n2)
    if method == "wilcoxon":
        pvals = _scanpy_wilcoxon(st["rank"][0], st["tie"], n1, n2, pairwise=True)
    else:
        pvals = _scanpy_t_test(mean1, var1, n1, mean2, var2, n2, method)
    padj = _scanpy_bh(pvals)
    lfc = _scanpy_lfc(mean1, mean2)
    ave_g1 = st["raw"][0] / n1
    ave_g2 = st["raw"][1] / n2

    specificity = compute_specificity(st["det"][0] / n1, st["det"][1] / n2)
    n_tau_cells = st["n_tau"].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        tau_means = st["tau"] / n_tau_cells[:, None]
    tau = compute_tau(tau_means[n_tau_cells > 0])
    return pvals, padj, lfc, ave_g1, ave_g2, tau, specificity

def run_stream_all_markers(
    stream_input: StreamInput,
    group_labels: np.ndarray,        # group name per analysed cell
    unique_groups: list[str],
    method: str,
    is_count: bool,
) -> dict[str, tuple[np.ndarray, ...]]:
    """run_scanpy_all_markers + specificity_metrics_all_markers in one pass: group -> (pvals, padj, lfc, ave_g1,
    ave_g2, tau, specificity); each group against every other analysed cell."""
    labels = np.asarray(group_labels).astype(str)
    code = np.full(labels.shape[0], -1, dtype=np.int32)
    for k, grp in enumerate(unique_groups):
        code[labels == str(grp)] = k
    n_groups = len(unique_groups)
    st = _stream_group_stats(stream_input, code, n_groups, code, n_groups, method, is_count)

    n_k = st["n"].astype(np.int64)
    n_cells = int(n_k.sum())
    s1_all, s2_all, raw_all, det_all = (st[key].sum(axis=0) for key in ("s1", "s2", "raw", "det"))
    n_per = n_k.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        tau = compute_tau((st["tau"] / n_per[:, None])[n_per > 0])

    results: dict = {}
    for k, grp in enumerate(unique_groups):
        n_g, n_r = int(n_k[k]), n_cells - int(n_k[k])
        mean_g, var_g = _scanpy_mean_var(st["s1"][k], st["s2"][k], n_g)
        mean_r, var_r = _scanpy_mean_var(s1_all - st["s1"][k], s2_all - st["s2"][k], n_r)
        if method == "wilcoxon":
            pvals = _scanpy_wilcoxon(st["rank"][k], st["tie"], n_g, n_r, pairwise=False)
        else:
            pvals = _scanpy_t_test(mean_g, var_g, n_g, mean_r, var_r, n_r, method)
        padj = _scanpy_bh(pvals)
        lfc = _scanpy_lfc(mean_g, mean_r)
        ave_g1 = st["raw"][k] / n_g
        ave_g2 = (raw_all - st["raw"][k]) / n_r
        pct_rest = (det_all - st["det"][k]) / n_r if n_r > 0 else np.full(det_all.shape[0], np.nan)
        specificity = compute_specificity(st["det"][k] / n_g, pct_rest)
        results[str(grp)] = (pvals, padj, lfc, ave_g1, ave_g2, tau, specificity)
    return results

## Core logic
def run(args: argparse.Namespace) -> None:
    """Core DE logic, called after argument validation."""

    # Resolve output directory
    input_path = Path(args.f).resolve()
    output_dir = Path(args.o).resolve() if args.o else input_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir = str(output_dir)

    # Parse scalar arguments
    method_arg = args.method.strip()
    method = METHOD_NAME_MAP[method_arg]

    is_count_table = _parse_bool_string(args.is_count, "--is-count")
    write_tsv_output      = args.write_tsv
    write_volcano_output  = args.write_volcano
    write_metadata_output = args.write_metadata is not None

    if (write_tsv_output or write_volcano_output) and not args.o:
        ErrorJSON("--write-tsv and --write-volcano require -o to be set (output folder is needed to write the files).")

    if method in COUNT_ONLY_METHODS and not is_count_table:
        ErrorJSON(f"Data should be a count table in order to run {method_arg}")

    if write_metadata_output:
        if not args.write_metadata.startswith("/attrs/"):
            ErrorJSON("--write-metadata path should refer to the /attrs/ path (e.g. /attrs/_de_2_wilcoxon)")

    tau_scope = str(getattr(args, "tau_scope", "all-groups")).strip().lower()
    if tau_scope not in TAU_SCOPES:
        ErrorJSON(f"--tau-scope must be one of: {', '.join(TAU_SCOPES)}")

    data_warnings: list = []

    lt_warning = _log_transform_warning(is_count_table, getattr(args, "log_transform", None))
    if lt_warning:
        data_warnings.append(lt_warning)

    if _null(args.group_dataset):
        ErrorJSON("--group-dataset is required (loom HDF5 path to the cell metadata column, e.g. /col_attrs/cell_type).")

    # ── Resolve group dataset paths (loom only; category lists come from the vectors) ──
    group1_raw: str | None = None if _null(args.group1) else args.group1.strip()
    group2_raw: str | None = None if _null(args.group2) else args.group2.strip()

    group_dataset_path:   str = args.group_dataset.strip()
    group_dataset_2_path: str | None = None if _null(args.group_dataset_2) else args.group_dataset_2.strip()
    group1: str | None = group1_raw
    group2: str | None = group2_raw
    all_categories:   list[str] | None = None  # sorted unique categories for per-category cat_N.tsv (FindAllMarkers default)
    list_cats_json_1: list[str] | None = None  # filled after reading loom; exposed in output JSON only in FindAllMarkers

    # ── Determine execution mode ─────────────────────────────────────────────────
    # Mode A — FindAllMarkers: --group omitted
    # Mode B — Single marker:  --group set, --group-2 / second dataset absent
    # Mode C — Two-group DE:   --group and --group-2 both set (second dataset optional)

    if group1 is None:
        # Mode A — FindAllMarkers
        if group2 is not None:
            ErrorJSON("When --group is omitted (FindAllMarkers mode), --group-2 must also be omitted.")
        mode = "all_markers"
    elif group2 is None and group_dataset_2_path is None:
        # Mode B — Single-group marker
        mode = "single_marker"
    else:
        # Mode C — Standard two-group DE
        if group2 is None:
            ErrorJSON("When a second group dataset is provided, --group-2 must also be provided.")
        if group_dataset_2_path is None:
            # Default: group 2 lives in the same annotation column as group 1
            group_dataset_2_path = group_dataset_path
        mode = "two_group"

    merge_files = bool(getattr(args, "merge_files", False))
    if merge_files:
        if not write_tsv_output:
            ErrorJSON("--merge-files requires --write-tsv to be set.")
        if not args.o:
            ErrorJSON("--merge-files requires -o (output folder for output.tsv).")
        if mode != "all_markers":
            ErrorJSON("--merge-files is only valid in FindAllMarkers mode (omit --group and --group-2).")

    # FindAllMarkers: default one cat_N.tsv per category; --merge-files writes a single output.tsv with a group column.
    write_fam_per_category_tsv = mode == "all_markers" and write_tsv_output and bool(args.o) and not merge_files

    # Open the loom file for reading (close it afterwards to avoid locking during DE)
    with LoomHandler(str(input_path), mode="r") as loom:
        # Read count matrix from Loom file (STREAM_METHODS on a dense dataset: streamed later)
        f_in = loom._require_open()
        stream_input: StreamInput | None = None
        if args.input_dataset in f_in and _use_stream(f_in[args.input_dataset], method):
            data_matrix = None
            n_genes, n_cells = (int(x) for x in f_in[args.input_dataset].shape)
            stream_input = StreamInput(str(input_path), args.input_dataset, n_cells)
        else:
            data_matrix = loom.read_matrix(args.input_dataset)
            if data_matrix is None:
                ErrorJSON(f"Input dataset {args.input_dataset!r} does not exist in the Loom file")
            n_genes, n_cells = data_matrix.shape

        # Gene annotations (used for volcano plot and output labeling)
        ens_raw  = loom.read_vector("/row_attrs/Accession")
        gene_raw = loom.read_vector("/row_attrs/Gene")
        ens_ids    = LoomHandler._decode_str_array(ens_raw).tolist()   if ens_raw  is not None else [f"Gene_{i}" for i in range(n_genes)]
        gene_names = LoomHandler._decode_str_array(gene_raw).tolist()  if gene_raw is not None else [f"Gene_{i}" for i in range(n_genes)]
        stable_ids = _stable_id_strings(loom.read_vector("/row_attrs/_StableID"), n_genes)
        if stable_ids is None:
            data_warnings.append("/row_attrs/_StableID is missing or does not have one value per gene: the stable_id column is left empty.")
            stable_ids = [""] * n_genes

        # Read primary group metadata (always required)
        groups_raw_1 = loom.read_vector(group_dataset_path)
        if groups_raw_1 is None:
            ErrorJSON(f"Group dataset {group_dataset_path!r} does not exist in the Loom file")
        groups_1 = LoomHandler._decode_str_array(groups_raw_1)

        # Second metadata column: two-group DE, or FindAllMarkers with optional --group-dataset-2 (union category list)
        need_groups_2 = mode == "two_group" or (
            mode == "all_markers"
            and group_dataset_2_path is not None
            and group_dataset_2_path.strip() != group_dataset_path.strip()
        )
        if need_groups_2:
            if group_dataset_2_path.strip() == group_dataset_path.strip():
                groups_2 = groups_1
            else:
                groups_raw_2 = loom.read_vector(group_dataset_2_path)
                if groups_raw_2 is None:
                    ErrorJSON(f"Group dataset 2 {group_dataset_2_path!r} does not exist in the Loom file")
                groups_2 = LoomHandler._decode_str_array(groups_raw_2)
                if int(groups_2.shape[0]) != n_cells:
                    ErrorJSON(
                        f"Group dataset 2 {group_dataset_2_path!r} length {int(groups_2.shape[0])} does not match "
                        f"number of cells ({n_cells}) in the loom."
                    )
        else:
            groups_2 = None

        # Read batch / covariate metadata
        batch_names: list[str] = []
        batch_data:  np.ndarray | None = None
        if not _null(args.batch):
            batch_paths = [p.strip() for p in args.batch.split(",") if p.strip()]
            if batch_paths:
                cols = []
                for bp in batch_paths:
                    bvec = loom.read_vector(bp)
                    if bvec is None:
                        ErrorJSON(f"Batch dataset {bp!r} does not exist in the Loom file")
                    cols.append(bvec.reshape(-1))
                    leaf = bp.split("/")[-1].lstrip("_")
                    batch_names.append(leaf)
                batch_data = np.column_stack(cols)  # (n_cells, n_batch_cols)
        if batch_data is not None and method not in BATCH_SUPPORT: # Warn if batch was requested for a method that does not support it
            data_warnings.append(f"Method '{method_arg}' does not support covariates — batch column(s) ignored. Covariate-aware DE is currently only supported by: {', '.join(sorted(BATCH_SUPPORT))}.")
            batch_data  = None
            batch_names = []

        cell_universe_filter_applied = False
        universe = _load_cell_universe_mask(
            getattr(args, "cell_universe_file", None),
            getattr(args, "cell_universe_mode", None),
            n_cells,
        )
        if not bool(np.all(universe)):
            cell_universe_filter_applied = True
            n_keep = int(universe.sum())
            data_warnings.append(
                f"Cell universe filter applied: kept {n_keep} of {n_cells} cells "
                f"(mode={getattr(args, 'cell_universe_mode', None)!s})."
            )
            if stream_input is not None:
                stream_input.active_idx = stream_input.active_idx[universe]
            else:
                data_matrix = data_matrix[:, universe]
            groups_1 = groups_1[universe]
            if groups_2 is not None:
                groups_2 = groups_2[universe]
            if batch_data is not None:
                batch_data = batch_data[universe, :]
            n_cells = n_keep
            universe = np.ones(n_cells, dtype=bool)

        preview_active, preview_fr, preview_seed, preview_min_cells, preview_max_cells = _preview_parse_args(args)
        if preview_active:
            rng = np.random.default_rng(preview_seed)
            cell_idx = _preview_stratified_cell_indices(
                groups_1, preview_fr, rng, preview_min_cells, preview_max_cells
            )
            if preview_fr is None or preview_fr >= 1.0:
                cell_idx = _preview_cap_total_cells(cell_idx, preview_max_cells, rng)
            if stream_input is not None:
                stream_input.active_idx = stream_input.active_idx[cell_idx]
            else:
                data_matrix = data_matrix[:, cell_idx]
            groups_1 = groups_1[cell_idx]
            if groups_2 is not None:
                groups_2 = groups_2[cell_idx]
            if batch_data is not None:
                batch_data = batch_data[cell_idx, :]
            n_cells = int(len(cell_idx))
            data_warnings.append(
                f"Preview subsample enabled: kept {n_cells} cells "
                f"(cell_fraction={preview_fr!s} min_cells={preview_min_cells} "
                f"max_cells={preview_max_cells} seed={preview_seed})."
            )
            universe = np.ones(n_cells, dtype=bool)

    # Loom file is now closed

    list_cats_json_1 = _unique_categories_sorted(groups_1)
    if mode == "all_markers" and groups_2 is not None:
        list_cats_json_1 = sorted(set(list_cats_json_1) | set(_unique_categories_sorted(groups_2)))

    if write_fam_per_category_tsv:
        all_categories = list_cats_json_1

    result: dict = {}
    tsv_path: str | None = None
    split_tsv_paths: list[str] = []
    volcano_path: str | None = None
    metadata_path: str | None = None

    # ------------------------------------------------------------------ #
    # Mode A — FindAllMarkers                                             #
    # ------------------------------------------------------------------ #
    if mode == "all_markers":
        present_primary = {str(x) for x in groups_1.tolist()}
        unique_groups = [c for c in list_cats_json_1 if c in present_primary]
        if len(unique_groups) < 2:
            ErrorJSON("FindAllMarkers mode requires at least 2 distinct groups in --group-dataset.")

        # Validate minimum cell count per group
        group_sizes = {}
        for grp in unique_groups:
            cnt = int((groups_1 == grp).sum())
            group_sizes[grp] = cnt
            if cnt < 3:
                ErrorJSON(f"Group {grp!r} contains only {cnt} cell(s); at least 3 are required.")

        if stream_input is not None:
            # Tests, tau and specificity from one pass over the gene-chunked sidecar.
            all_results = run_stream_all_markers(stream_input, groups_1, unique_groups, method, is_count_table)
        else:
            if method == "deseq2":
                all_results = run_deseq2_all_markers(data_matrix, groups_1, batch_data, batch_names, gene_names)
            else:
                all_results = run_scanpy_all_markers(data_matrix, groups_1, gene_names, method, is_count=is_count_table)

            # Tau (one vector for all groups) + per-group specificity, from a single pass over the matrix.
            tau_all, spec_by_group = specificity_metrics_all_markers(
                data_matrix, groups_1, unique_groups, is_count=is_count_table
            )
            for grp in unique_groups:
                all_results[grp] = tuple(all_results[grp]) + (tau_all, spec_by_group[grp])

        # Stack results as (7 * n_groups, n_genes) in DE_HEADERS order
        # [lfc, pvals, fdr, ave_g1, ave_g2, tau, specificity] per group.
        blocks = []
        n_genes_tested = 0
        n_genes_fdr_le_5pct = 0
        for grp in unique_groups:
            pvals, padj, lfc, ave_g1, ave_g2, tau, spec = all_results[grp]
            blocks.append(np.vstack([lfc, pvals, padj, ave_g1, ave_g2, tau, spec]))
            n_genes_tested += _count_tested(pvals)
            n_genes_fdr_le_5pct += _count_significant(padj)
        data_out = np.vstack(blocks)  # shape: (7 * n_groups, n_genes)

        # TSV output — Extra leading column "group" to identify which group each row belongs to.
        if write_tsv_output:
            if write_fam_per_category_tsv:
                # One file per group; file name is cat_{1-based index in sorted unique categories}.tsv
                if all_categories is None:
                    ErrorJSON("FindAllMarkers per-category TSV requires a category list; internal error (all_categories unset).")
                cat_index_map = {cat: i + 1 for i, cat in enumerate(all_categories)}
                for grp in unique_groups:
                    pvals_g, padj_g, lfc_g, ave_g1_g, ave_g2_g, tau_g, spec_g = all_results[grp]
                    grp_idx = cat_index_map.get(grp)
                    if grp_idx is None:
                        ErrorJSON(
                            f"Group {grp!r} was not found in the sorted unique category list for --group-dataset. "
                            "Cannot determine output file index for cat_N.tsv."
                        )
                    out_tsv = os.path.join(output_dir, f"cat_{grp_idx}.tsv")
                    write_tsv(out_tsv, ens_ids, gene_names, stable_ids, [(None, lfc_g, pvals_g, padj_g, ave_g1_g, ave_g2_g, tau_g, spec_g)])
                    split_tsv_paths.append(out_tsv)
            else:
                # (grp, lfc, pvals, fdr, ave_g1, ave_g2, tau, specificity)
                tsv_rows = [(grp, all_results[grp][2], all_results[grp][0], all_results[grp][1], all_results[grp][3], all_results[grp][4], all_results[grp][5], all_results[grp][6]) for grp in unique_groups]
                out_tsv = os.path.join(output_dir, "output.tsv")
                tsv_path = write_tsv(out_tsv, ens_ids, gene_names, stable_ids, tsv_rows)

        # Volcano plot — not supported in FindAllMarkers mode (no single pairwise comparison to plot)
        if write_volcano_output:
            data_warnings.append("--write-volcano is not supported in FindAllMarkers mode and was skipped.")

        # Metadata output
        if write_metadata_output:
            metadata_data, metadata_headers = build_metadata_matrix_all_markers(ens_ids, gene_names, stable_ids, unique_groups, all_results)
            metadata_path = write_metadata_dataset(str(input_path), args.write_metadata, metadata_data, metadata_headers)

        # JSON metadata
        result = build_result_json(
            args.write_metadata if write_metadata_output else None,
            n_genes * len(unique_groups),
            unique_groups,
        )
        result["mode"] = "FindAllMarkers"
        result["tau_scope"] = "all-groups"  # tau always spans every tested group in this mode
        result["number_of_groups"] = len(unique_groups)
        result["group_sizes"] = group_sizes
        result["number_of_genes_tested"] = n_genes_tested
        result["number_of_genes_with_fdr_le_5pct"] = n_genes_fdr_le_5pct
        result["overlapping_cells"] = 0

    # ------------------------------------------------------------------ #
    # Mode B — Single-group marker (group1 vs. all other cells)           #
    # ------------------------------------------------------------------ #
    elif mode == "single_marker":
        candidates_1 = np.where(groups_1 == group1)[0]
        if len(candidates_1) == 0:
            ErrorJSON(_with_cell_universe_hint(
                f"Group 1 label {group1!r} was not found in {group_dataset_path!r}.",
                cell_universe_filter_applied,
            ))

        cell_group = np.zeros(n_cells, dtype=int)
        cell_group[candidates_1] = 1
        cell_group[(cell_group == 0) & universe] = 2  # other cells inside the analysis universe only

        group1_size = int((cell_group == 1).sum())
        group2_size = int((cell_group == 2).sum())

        if group1_size < 3:
            ErrorJSON(f"Group 1 ({group1!r}) contains fewer than 3 cells.")
        if group2_size < 3:
            ErrorJSON("Group 2 (all other cells) contains fewer than 3 cells.")

        if stream_input is not None:
            out_pvals, out_fdr, out_lfc, ave_g1, ave_g2, out_tau, out_spec = run_stream_pairwise(
                stream_input, cell_group, method, is_count_table, groups_1, cell_group > 0, tau_scope
            )
        else:
            if method == "deseq2":
                out_pvals, out_fdr, out_lfc, ave_g1, ave_g2 = run_deseq2(data_matrix, cell_group, batch_data, batch_names, gene_names)
            else:
                out_pvals, out_fdr, out_lfc, ave_g1, ave_g2 = run_scanpy_method(data_matrix, cell_group, gene_names, method, is_count=is_count_table)

            # Specificity: group 1 vs. the other cells. Tau: across every category of --group-dataset
            # inside the analysis universe (or across the two compared sets with --tau-scope comparison).
            out_tau, out_spec = specificity_metrics_pairwise(
                data_matrix,
                cell_group == 1,
                cell_group == 2,
                group_labels=groups_1,
                tau_universe_mask=cell_group > 0,
                tau_scope=tau_scope,
                is_count=is_count_table,
            )

        data_out = np.vstack([out_lfc, out_pvals, out_fdr, ave_g1, ave_g2, out_tau, out_spec])  # (7, n_genes)

        # TSV — no extra "group" column
        if write_tsv_output:
            out_tsv = os.path.join(output_dir, "output.tsv")
            tsv_path = write_tsv(out_tsv, ens_ids, gene_names, stable_ids, [(None, out_lfc, out_pvals, out_fdr, ave_g1, ave_g2, out_tau, out_spec)])

        # VOLCANO plot - write as JSON
        if write_volcano_output:
            volcano_path = write_volcano_json(out_lfc, out_pvals, gene_names, ens_ids, output_dir)

        # Metadata output
        if write_metadata_output:
            metadata_data, metadata_headers = build_metadata_matrix_single(ens_ids, gene_names, stable_ids, out_lfc, out_pvals, out_fdr, ave_g1, ave_g2, out_tau, out_spec)
            metadata_path = write_metadata_dataset(str(input_path), args.write_metadata, metadata_data, metadata_headers)

        # JSON for output JSON file
        result = build_result_json(args.write_metadata if write_metadata_output else None, n_genes)
        result["mode"] = "Single marker"
        result["tau_scope"] = tau_scope
        result["group_name"] = group1
        result["group2_name"] = None
        result["group_size"] = group1_size
        result["group2_size"] = group2_size
        result["number_of_genes_tested"] = _count_tested(out_pvals)
        result["number_of_genes_with_fdr_le_5pct"] = _count_significant(out_fdr)
        result["overlapping_cells"] = 0

    # ------------------------------------------------------------------ #
    # Mode C — Standard two-group DE                                      #
    # ------------------------------------------------------------------ #
    else:  # mode == "two_group"
        candidates_1 = np.where(groups_1 == group1)[0]
        candidates_2 = np.where(groups_2 == group2)[0]

        if len(candidates_1) == 0:
            ErrorJSON(_with_cell_universe_hint(
                f"Group 1 label {group1!r} was not found in {group_dataset_path!r}.",
                cell_universe_filter_applied,
            ))
        if len(candidates_2) == 0:
            ErrorJSON(_with_cell_universe_hint(
                f"Group 2 label {group2!r} was not found in {group_dataset_2_path!r}.",
                cell_universe_filter_applied,
            ))

        # Remove cells that appear in both groups from group 2
        overlap = np.intersect1d(candidates_1, candidates_2)
        if len(overlap) > 0:
            data_warnings.append(f"{len(overlap)} cell(s) appear in both group 1 ({group1!r}) and group 2 ({group2!r}). These cells were removed from group 2 to avoid overlap. Affected indices (first 20): {overlap[:20].tolist()} {' ...' if len(overlap) > 20 else ''}")
        non_overlap_2 = np.setdiff1d(candidates_2, candidates_1)

        cell_group = np.zeros(n_cells, dtype=int)
        cell_group[candidates_1]  = 1
        cell_group[non_overlap_2] = 2

        # Keep only assigned cells
        keep_idx        = np.where(cell_group > 0)[0]
        data_matrix_sub = data_matrix[:, keep_idx] if data_matrix is not None else None
        cell_group_sub  = cell_group[keep_idx]
        batch_data_sub  = batch_data[keep_idx] if batch_data is not None else None

        group1_size = int((cell_group_sub == 1).sum())
        group2_size = int((cell_group_sub == 2).sum())

        if group1_size < 3:
            ErrorJSON(f"Group 1 ({group1!r}) contains fewer than 3 cells.")
        if group2_size < 3:
            ErrorJSON(f"Group 2 ({group2!r}) contains fewer than 3 cells after removing overlapping cells.")

        if stream_input is not None:
            out_pvals, out_fdr, out_lfc, ave_g1, ave_g2, out_tau, out_spec = run_stream_pairwise(
                stream_input, cell_group, method, is_count_table, groups_1, universe, tau_scope
            )
        else:
            if method == "deseq2":
                out_pvals, out_fdr, out_lfc, ave_g1, ave_g2 = run_deseq2(data_matrix_sub, cell_group_sub, batch_data_sub, batch_names, gene_names)
            else:
                out_pvals, out_fdr, out_lfc, ave_g1, ave_g2 = run_scanpy_method(data_matrix_sub, cell_group_sub, gene_names, method, is_count=is_count_table)

            # Specificity: group 1 vs. group 2 (overlapping cells already removed from group 2), i.e. the
            # exact contrast that was tested. Tau: over all categories of --group-dataset by default, so it
            # stays comparable between comparisons; use --tau-scope comparison to restrict it to group 1 vs 2.
            # Computed on the full matrix with full-length masks — equivalent to using the tested subset.
            out_tau, out_spec = specificity_metrics_pairwise(
                data_matrix,
                cell_group == 1,
                cell_group == 2,
                group_labels=groups_1,
                tau_universe_mask=universe,
                tau_scope=tau_scope,
                is_count=is_count_table,
            )

        data_out = np.vstack([out_lfc, out_pvals, out_fdr, ave_g1, ave_g2, out_tau, out_spec])  # (7, n_genes)

        if write_tsv_output:
            out_tsv = os.path.join(output_dir, "output.tsv")
            tsv_path = write_tsv(out_tsv, ens_ids, gene_names, stable_ids, [(None, out_lfc, out_pvals, out_fdr, ave_g1, ave_g2, out_tau, out_spec)])

        if write_volcano_output:
            volcano_path = write_volcano_json(out_lfc, out_pvals, gene_names, ens_ids, output_dir)

        if write_metadata_output:
            metadata_data, metadata_headers = build_metadata_matrix_single(ens_ids, gene_names, stable_ids, out_lfc, out_pvals, out_fdr, ave_g1, ave_g2, out_tau, out_spec)
            metadata_path = write_metadata_dataset(str(input_path), args.write_metadata, metadata_data, metadata_headers)

        result = build_result_json(args.write_metadata if write_metadata_output else None, n_genes)
        result["mode"] = "Two-group DE"
        result["tau_scope"] = tau_scope
        result["group_name"] = group1
        result["group2_name"] = group2
        result["group_size"] = group1_size
        result["group2_size"] = group2_size
        result["number_of_genes_tested"] = _count_tested(out_pvals)
        result["number_of_genes_with_fdr_le_5pct"] = _count_significant(out_fdr)
        result["overlapping_cells"] = len(overlap)

    # JSON output (ordered category lists are only attached for FindAllMarkers / all-vs-rest)
    if mode == "all_markers":
        result["list_cats_json"] = list_cats_json_1
    if tsv_path is not None:
        result["tsv_path"] = tsv_path
    if split_tsv_paths:
        result["tsv_paths"] = split_tsv_paths
    if volcano_path is not None:
        result["volcano_path"] = volcano_path
    if data_warnings:
        result["warnings"] = data_warnings

    if args.o:
        out_json = os.path.join(output_dir, "output.json")
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, allow_nan=True)
    else:
        print(json.dumps(result, ensure_ascii=False, allow_nan=True))

## Helpers
def _null(s: str | None) -> bool:
    """Returns True if a string argument represents an absent/null value."""
    return s is None or s.strip().lower() in ("", "null", "na", "none")

def _load_cell_universe_mask(path: str | None, mode: str | None, n_cells: int) -> np.ndarray:
    """Bool mask length n_cells; True = cell is in the analysis universe."""
    if _null(path):
        return np.ones(n_cells, dtype=bool)
    mode_s = (mode or "in").strip().lower()
    if mode_s not in ("in", "out"):
        ErrorJSON("--cell-universe-mode must be 'in' or 'out'")
    file_path = Path(str(path).strip())
    if not file_path.is_file():
        ErrorJSON(f"Cell universe file not found: {path!r}")
    raw = np.fromfile(file_path, dtype="<u4")
    if raw.size:
        if int(raw.min()) < 0 or int(raw.max()) >= n_cells:
            ErrorJSON(f"Cell universe indices out of range for n_cells={n_cells}")
    mask = np.zeros(n_cells, dtype=bool)
    if raw.size:
        mask[raw.astype(np.intp, copy=False)] = True
    if mode_s == "out":
        mask = ~mask
    if not bool(mask.any()):
        ErrorJSON("Cell universe is empty after applying filtered_in/out mask")
    return mask


# Fold changes assume natural-log (log1p) input. asap_web passes the input's recorded log transformation
# (--log-transform none|log10|log2|ln; anything else, or no flag, is unknown).
def _log_transform_warning(is_count_table: bool, log_transform) -> str | None:
    if is_count_table:
        return None
    lt = str(log_transform or "").strip().lower()
    if lt == "ln":
        return None
    if lt in ("log2", "log10"):
        return (f"The input matrix is {lt}-transformed, but fold changes assume natural-log (log1p) values: they are wrong. "
                "Use a matrix normalized with a natural log (e.g. LogNormalize).")
    if lt == "none":
        return ("The input matrix is neither counts nor log-transformed, but fold changes assume natural-log (log1p) values: "
                "they are wrong. Use the counts or a log-normalized matrix.")
    return "Fold changes assume natural-log (log1p) values; check that the input matrix is log-normalized."

def _parse_bool_string(value: str, parameter_name: str) -> bool:
    """Parses a string boolean argument."""
    raw_value = value.strip().lower()
    if raw_value == "true":
        return True
    if raw_value == "false":
        return False
    ErrorJSON(f"{parameter_name} should be 'true' or 'false'")

## Help text
custom_help = """
Differential Expression (Python / Scanpy)

Execution modes
───────────────
  FindAllMarkers  Omit --group and --group-2. Every group in --group-dataset is tested vs. rest.
                  Optional --group-dataset-2 merges unique values from both columns for
                  list_cats_json (still DE on --group-dataset only). Categories are sorted
                  alphanumerically (Ruby-like string order). list_cats_json is in output.json and drives default cat_N.tsv indices
                  (1-based N in sorted unique categories). Use --merge-files for one output.tsv with a group column.

  Single marker   Provide --group only (omit --group-2 and --group-dataset-2).
                  Runs group vs. all other cells.

  Two-group DE    Provide --group and --group-2 with the exact category names in the loom columns.
                  Standard pairwise DE; overlapping cells are removed from group 2.

Annotation columns (loom HDF5 paths only, no database):
  --group-dataset            Required. Path to the obs-level metadata column (e.g. /col_attrs/cell_type).
  --group-dataset-2          Optional second column for two-group DE when group 1 and group 2
                             use different metadata. Defaults to --group-dataset when omitted.

Options:
  -f                         Path to the input .loom file.
  -o                         Output folder (default: same directory as -f).
  --method                   DE method: wilcoxon | t_test | t_test_overestim_var | deseq2
  --input-dataset            Loom path to the expression matrix (e.g. /layers/norm_data).
  --batch                    Comma-separated loom paths for batch/covariate columns, or "null".
                             Only used by deseq2.

  --group-dataset            Loom path to the primary cell annotation column (required).
  --group-dataset-2          Loom path to the second annotation column when needed.

  --group                    Category name in the primary column, or null for FindAllMarkers.
  --group-2                  Category name in the second column for two-group DE.

  --is-count                 true | false (default false). Required true for deseq2.
  --write-tsv                Write output.tsv (requires -o).
  --write-volcano            Write output.plot.json volcano plot (requires -o).
  --write-metadata           Write metadata dataset in the loom at the given /attrs/ path.
  --merge-files              FindAllMarkers + -o + --write-tsv only: write a single output.tsv with a leading
                             group column (all categories in one file). Default without this flag is one cat_N.tsv
                             per category (N = 1-based index in sorted unique categories from the loom).
  --tau-scope                all-groups (default) | comparison. Which cell sets tau spans (see below).
  --help                     Show this help message and exit.

Output columns (TSV, /attrs matrix and output.json headers)
──────────────
  Pairwise:        ensembl_id, gene_name, stable_id, log Fold-Change, p-value, FDR, Avg. Exp. Group 1,
                   Avg. Exp. Group 2, Tau, Specificity
  FindAllMarkers:  Compared group, then the same columns (averages: tested group / other cells).
  stable_id is /row_attrs/_StableID of the gene row: use it, not ensembl_id, to find the row in the loom
  (ensembl_id repeats for R make.unique copies and is "__unknown" for genes missing from the database).

Specificity columns
───────────────────
Every output table carries two extra columns after the average-expression columns:

  Tau          Yanai et al. (2005) specificity index of the gene, per gene:
                   tau = sum_i (1 - x_i / max_i(x_i)) / (n_groups - 1)
               with x_i the mean expression in group i. 0 = expressed evenly everywhere,
               1 = expressed in a single group. With --tau-scope all-groups (default) the groups
               are all categories of --group-dataset inside the analysis universe, so tau does not
               depend on the contrast being tested and is comparable across runs; --tau-scope
               comparison instead uses only the two compared cell sets. NA when the gene is
               detected nowhere or fewer than 2 groups are available. On count data tau is computed
               on 10k-normalized log1p values (the scale the tests use), not on raw counts.

  Specificity  pct.1 / (pct.2 + 1e-3), where pct.1 / pct.2 are the fractions of cells expressing the
               gene (value > 0) in group 1 and group 2 of the tested contrast — the Seurat
               FindMarkers convention. In FindAllMarkers mode group 2 is "all other cells". High
               values flag genes detected in group 1 and (almost) nowhere else; with pct.2 = 0 the
               score saturates at pct.1 * 1000.

Rows stay sorted by ascending p-value then descending log fold-change; sort by Specificity or Tau
downstream if you want the marker-first ordering.

Memory
──────
wilcoxon, t_test and t_test_overestim_var do not load the matrix: they stream a gene-chunked copy of
it (<loom>.chunked_by_gene.loom, built once per matrix and shared with de_approx.v8.py), rank only
the non-zero values of each gene (zeros form one tie block) and apply scanpy's rank_genes_groups
formulas (Wilcoxon with tie correction) to per-group sums.
"""

## Entry point
def main() -> None:
    if "--help" in sys.argv:
        print(custom_help)
        sys.exit(0)

    parser = argparse.ArgumentParser(description="Differential Expression Script", add_help=False)
    parser.add_argument("-f",                    metavar="Input loom file",                                              required=True)
    parser.add_argument("-o",                    metavar="Output folder",                                                required=False)
    parser.add_argument("--method",              metavar="DE method",                       choices=AVAILABLE_METHODS,   required=True)
    parser.add_argument("--input-dataset",       metavar="Input matrix dataset",                                         required=True,  dest="input_dataset")
    parser.add_argument("--batch",               metavar="Batch/covariate datasets",        default="null",              required=False)

    parser.add_argument("--group-dataset",       metavar="Group 1 annotation path",                                      required=False, dest="group_dataset",   default=None)
    parser.add_argument("--group-dataset-2",     metavar="Group 2 annotation path",         default=None,                required=False, dest="group_dataset_2")

    # Group labels
    parser.add_argument("--group",             metavar="Group 1 label (null = all)",      default="null",              required=False, dest="group1")
    parser.add_argument("--group-2",           metavar="Group 2 label",                   default="null",              required=False, dest="group2")

    # Flags
    parser.add_argument("--is-count",          metavar="Is count table [true|false]",     default="false",             required=False, dest="is_count")
    parser.add_argument("--log-transform",     metavar="Input log transformation [none|log10|log2|ln|unknown]", default="unknown", required=False, dest="log_transform")
    parser.add_argument("--write-tsv",         action="store_true",                       required=False,              dest="write_tsv")
    parser.add_argument("--write-volcano",     action="store_true",                       required=False,              dest="write_volcano")
    parser.add_argument("--write-metadata",    metavar="Output metadata dataset path",    required=False,              dest="write_metadata", default=None)
    parser.add_argument("--merge-files",       action="store_true",                       required=False,              dest="merge_files")
    parser.add_argument("--tau-scope",         metavar="all-groups|comparison",           default="all-groups",        required=False, dest="tau_scope", choices=list(TAU_SCOPES))
    parser.add_argument("--preview-cell-fraction", type=float, default=None, required=False, dest="preview_cell_fraction", metavar="F")
    parser.add_argument("--preview-max-cells", type=int, default=10000, required=False, dest="preview_max_cells", metavar="C")
    parser.add_argument("--preview-min-cells", type=int, default=1000, required=False, dest="preview_min_cells", metavar="C")
    parser.add_argument("--preview-seed", type=int, default=42, required=False, dest="preview_seed", metavar="S")
    parser.add_argument("--cell-universe-file", metavar="filtered_in.bin|filtered_out.bin", required=False, dest="cell_universe_file", default=None)
    parser.add_argument("--cell-universe-mode", metavar="in|out", required=False, dest="cell_universe_mode", default=None)

    args = parser.parse_args()

    run(args)

if __name__ == "__main__":
    main()