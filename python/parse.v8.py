from __future__ import annotations
import dataclasses
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Set, Tuple, Any, Final
from contextlib import contextmanager
import psycopg2 # Postgresql adapter
from psycopg2.extensions import connection as PGConnection # Postgresql adapter
from psycopg2.extras import RealDictCursor # Postgresql adapter
from urllib.parse import urlparse # For parsing host string
import argparse # Needed to parse arguments
import sys # Needed for ErrorJSON
import os # Needed for pathjoin and path/create dirs
import tempfile # Needed for the Seurat meta.data TSV round-trip
import h5py # Needed for parsing hdf5 files
import json # For writing output files
import numpy as np # For diverse array calculations
import re # Regex for gene to db comparison
from pathlib import Path # Needed for file extension manipulation
from collections import Counter # To count categories occurrences
import scipy.sparse as sp # For handling sparse matrices
import polars as pl # For fast-reading text matrices (csv, tsv, ...)
import rpy2.robjects as ro # For reading RDS files
from rpy2.robjects.packages import importr # For reading RDS files
from rpy2.robjects import pandas2ri
from rpy2.robjects import numpy2ri # explicit R-matrix -> numpy (rpy2 >= 3.6 has no default numpy conv)
from rpy2.robjects.conversion import localconverter # rpy2 >= 3.6 removed pandas2ri.activate()
import pandas as pd # For handling dataframes (especially used with RDS files)

## Constants
# For defining variable as categorical (arbitrary thresholds)
CATEGORICAL_NMIN: Final[int] = 10 # Less than 10 unique values = categorical
CATEGORICAL_NMAX: Final[int] = 500 # More than 500 unique values = non-categorical
CATEGORICAL_PC_UNIQUE: Final[float] = 0.10 # Else, categorical only if unique values < 10% of all values
DEFAULT_BLOCK_CELLS: Final[int] = 1024 # For reading in chunks
LOOM_FILENAME: Final[str] = "output.loom" # Output LOOM file name
LOOM_CHUNK_GENES: Final[int] = 1024 # Output LOOM chunked policy (rows)
LOOM_CHUNK_CELLS: Final[int] = 1024 # Output LOOM chunked policy (cols)
LOOM_COMPRESSION: Final[str] = "gzip" # Output LOOM compression
LOOM_COMPRESSION_LEVEL: Final[int] = 4 # Output LOOM compression level
LOOM_DTYPE: Final[str] = "float32" # Output LOOM numeric format
DEFAULT_DB_PORT: Final[int] = 5432 # Default DB port for PostgreSQL
DEFAULT_CONNECT_TIMEOUT: Final[int] = 10 # Default DB connection timeout for PostgreSQL
DEFAULT_RIBO_GO_TERM: Final[str] = "GO:0003735" # GO Term used for inferring ribo genes for QC
DEFAULT_TEXT_DELIM: Final[str] = "\t" # For TextHandler, default delim
DEFAULT_NP_DTYPE = np.float64 # Keeping internal best precision

# scFAIR schema (https://github.com/scFAIR/scFAIR)
SCFAIR_SCHEMA_VERSION: Final[str] = "7.1.0" # scFAIR schema version filled into /attrs/schema_version
SCFAIR_SCHEMA_REFERENCE: Final[str] = "https://github.com/scFAIR/scFAIR/blob/main/schema/7.1.0/schema.md" # /attrs/schema_reference
SCFAIR_ANALYSIS_SCHEMA_VERSION: Final[str] = "7.1.0+scfair1.0" # analysis_json schema_version (analysis_pipeline)

# ERCC spike-in detection (scFAIR: feature_biotype "spike-in", feature_type "synthetic")
ERCC_PATTERN: Final = re.compile(r"^ERCC[-_](\d+)$", re.IGNORECASE) # Matches ERCC-00003 / ERCC_00003
ERCC_TAXON: Final[str] = "NCBITaxon:32630" # NCBITaxon for synthetic constructs (ERCC feature_reference)



# Maps ensembl_subdomains.name (ASAP DB) -> scFAIR ensembl_database label
from ensembl_release_names import (  # noqa: E402
    DEFAULT_ENSEMBL_DATA_DIR,
    ENSEMBL_DB_LABELS,
    compute_feature_names as _compute_feature_names_shared,
    resolve_ensembl_release_gene_names as _resolve_ensembl_release_gene_names_shared,
    normalize_ensembl_stable_id,
    normalize_ercc_id,
)
from text_input_checks import delimiter_hint, html_page_message  # noqa: E402  (sibling module in /srv)
from anndata_store import (  # noqa: E402  (sibling module in /srv)
    MuDataRnaView,
    StoreError,
    is_dataset,
    is_group,
    open_zarr_anndata,
)

# Gene-detection sanity warnings (percent of input genes)
HIGH_MISSING_PCT: Final[float] = 90.0 # > this % of genes NOT detected -> probably the wrong organism
FEW_MISSING_PCT: Final[float] = 5.0  # genes missing but <= this % -> probably a few mistyped/outdated IDs


def load_ensembl_release_gene_names(**kwargs):
    """Parse wrapper: surface dump/resolution failures via ErrorJSON.

    Returns (names, used_release). used_release may differ from the requested
    release when gene.txt/xref.txt are missing or empty locally.
    """
    try:
        return _resolve_ensembl_release_gene_names_shared(**kwargs)
    except ValueError as e:
        ErrorJSON(str(e))


## Format Handlers

# Helper
def _is_compound_dataset(node: h5py.HLObject) -> bool:
    return is_dataset(node) and node.dtype.fields is not None

class H5ADHandler:
    
    @staticmethod
    def get_size(f: h5py.File, path: str) -> tuple[int, int]:
        node = f[path]
        shape = node.attrs.get("shape", None)
        if shape is None:
            shape = node.attrs.get("h5sparse_shape", None)
        if shape is not None:
            return tuple(int(x) for x in shape)

        if is_dataset(node):
            return tuple(int(x) for x in node.shape)

        if is_group(node) and all(k in node for k in ("data", "indices", "indptr")):
            enc = node.attrs.get("encoding-type", "csr_matrix")
            if isinstance(enc, bytes): enc = enc.decode()
            enc = str(enc)
            major = int(node["indptr"].shape[0] - 1)
            max_idx = int(np.max(node["indices"][:])) if int(node["indices"].shape[0]) else -1
            minor = int(max_idx + 1) if max_idx >= 0 else 0
            if enc == "csr_matrix":
                return (major, minor)  # (cells, genes)
            if enc == "csc_matrix":
                return (minor, major)  # (genes, cells) - swapped because H5AD CSC has genes as columns
            ErrorJSON(f"Unsupported encoding-type={enc!r} at {path}")

        ErrorJSON(f"Could not determine shape for {path}")

    @staticmethod
    def index_or_fallback(f: h5py.File, path: str, candidates: tuple[str, ...], n_expected: int, orientation: str, result: dict) -> tuple[list[str], str]:
        """Names of the obs/var table at `path`, and the table actually used.

        Some exporters write no /var or /obs at all (seen with a Bgee h5ad). Then another table with the right number of
        rows is used (e.g. /raw/var). Failing that, cells get generated names (Cell_1 ...), as preparse shows them in its
        preview. Genes cannot: they must be matched to the gene database, so a clear error is raised instead.
        """
        if path in f:
            return H5ADHandler.extract_index(f, path), path
        what = "gene" if orientation == "GENE" else "cell"
        for alt in candidates:
            if alt != path and alt in f:
                names = H5ADHandler.extract_index(f, alt)
                if len(names) == n_expected:
                    result.setdefault("warnings", []).append(f"No {path} table in the file: {what} names were read from {alt}.")
                    return names, alt
        if orientation == "CELL":
            result.setdefault("warnings", []).append(f"No {path} table in the file: cells are named Cell_1 ... Cell_{n_expected}.")
            return [f"Cell_{i + 1}" for i in range(n_expected)], path
        ErrorJSON(f"This H5AD file has no gene table ({path}), so the gene names or IDs are unknown and cannot be matched to "
                  f"our database. Please add them to the AnnData object (adata.var_names) and upload the file again.")

    @staticmethod
    def extract_index(f: h5py.File, path: str) -> list[str]:
        node = f[path]
        if is_group(node):
            raw = node.attrs.get("_index", "index")
            index_col_name = raw.decode() if isinstance(raw, bytes) else raw
            full_path = f"{path.rstrip('/')}/{index_col_name.lstrip('/')}"
            if full_path not in f:
                full_path = f"{path.rstrip('/')}/_index"
            if full_path not in f:
                ErrorJSON(f"Could not find the index column of {path} (looked for {index_col_name!r} and '_index').")
            item = f[full_path]
            # Dataset index (classic AnnData string/_index column)
            if is_dataset(item):
                return [v.decode() if isinstance(v, bytes) else str(v) for v in item[:]]
            if is_group(item):
                # Nullable string/integer/boolean: {values, mask}
                if "values" in item and "mask" in item:
                    decoded = H5ADHandler._decode_nullable_group(item)
                    if decoded is None:
                        ErrorJSON(f"Could not decode nullable index group at {full_path}")
                    return [str(v) for v in decoded.ravel()]
                # Categorical index: {categories, codes}
                if "categories" in item and "codes" in item:
                    cats = H5ADHandler._decode_categories(item["categories"])
                    if cats is None:
                        ErrorJSON(f"Unsupported categories of the index column at {full_path} "
                                  f"(keys={list(item['categories'].keys())})")
                    codes = item["codes"][:]
                    return [cats[c] if 0 <= c < len(cats) else "nan" for c in codes] # -1 = missing; out-of-range = corrupted
                enc = item.attrs.get("encoding-type", None)
                if isinstance(enc, bytes):
                    enc = enc.decode()
                ErrorJSON(
                    f"Unsupported Group index column at {full_path} "
                    f"(keys={list(item.keys())}, encoding-type={enc!r})"
                )
            ErrorJSON(f"Unsupported index node type at {full_path}: {type(item)}")
        if _is_compound_dataset(node):
            raw = node.attrs.get("_index", None)
            index_field = raw.decode() if isinstance(raw, bytes) else raw
            candidates = ([index_field] if index_field else []) + ["_index", "index", "obs_names", "var_names"]
            for c in candidates:
                if c in (node.dtype.names or ()):
                    vals = node[c]
                    if getattr(vals, "dtype", None) is not None and vals.dtype.kind in ("S", "O", "U"):
                        return [v.decode() if isinstance(v, (bytes, np.bytes_)) else str(v) for v in vals]
                    return [str(v) for v in vals]
            ErrorJSON(f"Could not find index field in compound table {path}.")
        ErrorJSON(f"Unsupported obs/var node at {path}")

    @staticmethod
    def _table_columns(f, table_path: str):
        """Extract column names from obs/var table.

        AnnData dataframes store the ordered column list in the ``column-order``
        attribute (see AnnData on-disk format). Nested columns appear as paths
        such as ``Region/Tooth #``. Older writers may use ``_column_names`` instead.
        Falling back to ``list(node.keys())`` is last-resort only: it incorrectly
        treats intermediate Groups (parents of nested columns) as columns.
        """
        if table_path not in f:
            return []
        
        node = f[table_path]
        if is_group(node):
            cols = node.attrs.get('column-order', None)
            if cols is None:
                cols = node.attrs.get('_column_names', None)
            if cols is None:
                cols = list(node.keys())
            if isinstance(cols, np.ndarray):
                cols = cols.tolist()
            out = []
            for c in cols:
                if isinstance(c, bytes):
                    c = c.decode()
                out.append(str(c))
            return out
        elif _is_compound_dataset(node):
            return list(node.dtype.names or [])
        else:
            return []

    @staticmethod
    def _find_categories_for_column(f, table_path: str, col: str):
        """
        Returns list[str] categories if found, else None.
        Looks in old-style __categories, cat, raw/cat, and uns locations.
        """
        candidates = []
        
        # Categories attached to table
        candidates.append(f"{table_path.rstrip('/')}/__categories/{col}")
        candidates.append(f"{table_path.rstrip('/')}/cat/{col}")
        
        # Raw-specific category store
        if table_path.startswith("raw/") or table_path.startswith("/raw/"):
            candidates.append("raw/cat/" + col)
            candidates.append("/raw/cat/" + col)
        
        # Top-level /cat
        candidates.append("cat/" + col)
        candidates.append("/cat/" + col)
        
        for p in candidates:
            if p in f and is_dataset(f[p]):
                cats = f[p][:]
                return [v.decode() if isinstance(v, (bytes, np.bytes_)) else str(v) for v in cats]

        # Fallback: categories stored in uns as "<col>_categories"
        for p in (f"uns/{col}_categories", f"/uns/{col}_categories"):
            if p in f and is_dataset(f[p]):
                cats = f[p][:]
                return [v.decode() if isinstance(v, (bytes, np.bytes_)) else str(v) for v in cats]
        
        return None

    @staticmethod
    def _decode_enum_if_needed(item: h5py.Dataset) -> np.ndarray | None:
        """If dataset is H5T_ENUM, decode integer codes to string labels. Returns None if not enum."""
        if not is_dataset(item):
            return None
        enum_dict = h5py.check_enum_dtype(item.dtype)
        if enum_dict is None:
            return None
        # Invert {label: code} -> {code: label}
        code_to_label = {v: k for k, v in enum_dict.items()}
        codes = item[:]
        return np.array([code_to_label.get(int(c), "nan") for c in codes.flat], dtype=object).reshape(codes.shape)

    @staticmethod
    def _decode_nullable_group(item: h5py.Group) -> np.ndarray | None:
        """Decode AnnData nullable-{integer,boolean,string-array} groups (values + mask)."""
        if not is_group(item) or "values" not in item or "mask" not in item:
            return None
        values = item["values"][:]
        mask = np.asarray(item["mask"][:], dtype=bool)
        enc = item.attrs.get("encoding-type", None)
        if isinstance(enc, bytes):
            enc = enc.decode()
        enc = str(enc) if enc is not None else ""

        if enc == "nullable-boolean" or values.dtype.kind == "b":
            return np.array(
                ["nan" if m else str(bool(v)) for v, m in zip(values.flat, mask.flat)],
                dtype=object,
            ).reshape(values.shape)
        if enc == "nullable-string-array" or values.dtype.kind in ("S", "U", "O"):
            out = []
            for v, m in zip(values.flat, mask.flat):
                if m:
                    out.append("nan")
                else:
                    out.append(v.decode() if isinstance(v, (bytes, np.bytes_)) else str(v))
            return np.array(out, dtype=object).reshape(values.shape)
        # nullable-integer (and any other numeric nullable): keep numeric, NaN for masked
        out = values.astype(np.float64, copy=True)
        out[mask] = np.nan
        return out

    @staticmethod
    def _decode_categories(item) -> list[str] | None:
        """Labels of a categorical column, as strings. anndata >= 0.11 with pandas >= 3 stores them as a
        nullable-string-array group {values, mask} instead of a dataset. Returns None for any other group."""
        if is_group(item):
            if "values" not in item or "mask" not in item:
                return None
            values = item["values"][:]
            mask = np.asarray(item["mask"][:], dtype=bool)
        else:
            values = item[:]
            mask = np.zeros(values.shape, dtype=bool)
        return ["nan" if m else (v.decode() if isinstance(v, (bytes, np.bytes_)) else str(v)) for v, m in zip(values.flat, mask.flat)]

    @staticmethod
    def _detect_sparse_encoding(node: h5py.Group, n_cells: int, n_genes: int) -> str:
        # Declared encoding first (AnnData "encoding-type", h5sparse "h5sparse_format"): the indptr length alone
        # cannot tell CSR from CSC when n_cells == n_genes, and a wrong guess silently transposes the matrix.
        enc = node.attrs.get("encoding-type", None)
        if enc is None:
            enc = node.attrs.get("h5sparse_format", None)
        if isinstance(enc, bytes): enc = enc.decode()
        enc = {"csr": "csr_matrix", "csc": "csc_matrix"}.get(str(enc), str(enc)) if enc is not None else None

        indptr_len = int(node["indptr"].shape[0])
        if enc in ("csr_matrix", "csc_matrix"):
            expected = n_cells + 1 if enc == "csr_matrix" else n_genes + 1
            if indptr_len != expected:
                ErrorJSON(f"Sparse matrix declared as {enc} but len(indptr)={indptr_len}, expected {expected}.")
            return enc

        if indptr_len == n_cells + 1: inferred = "csr_matrix"
        elif indptr_len == n_genes + 1: inferred = "csc_matrix"
        else:
            ErrorJSON(f"Cannot infer sparse encoding: len(indptr)={indptr_len}, expected {n_cells+1} or {n_genes+1}")

        return inferred

    @staticmethod
    def verify_sparse_readable(f, path, file_path):
        if path not in f:
            return
        node = f[path]
        if not (is_group(node) and "indptr" in node):
            return
        ds = node["indptr"]
        n = int(ds.shape[0]) if ds.shape else 0
        if n <= 0:
            return
        try:
            indptr = ds[:] # n_cells+1 (or n_genes+1) integers: small next to data/indices
        except OSError as e:
            msg = hdf5_io_error_message(e, file_path)
            ErrorJSON(msg if msg else f"Cannot read {path}/indptr: {e}")
        # A valid indptr starts at 0, never decreases, and ends at the number of stored values
        nnz = int(node["data"].shape[0]) if "data" in node and node["data"].shape else None
        if int(indptr[0]) != 0 or (nnz is not None and int(indptr[-1]) != nnz) or np.any(np.diff(indptr) < 0):
            ErrorJSON(f"The sparse matrix at {path} is corrupted: invalid indptr (first={int(indptr[0])}, last={int(indptr[-1])}, "
                      f"stored values={nnz}, non-decreasing={bool(np.all(np.diff(indptr) >= 0))}).")

    @staticmethod
    def _create_h5ad_block_reader(f: h5py.File, src_path: str, n_cells: int, n_genes: int):
        """
        Creates a block reader function for H5AD matrices.
        Returns: get_block(start, end) -> ndarray(cells x genes)
        """
        node = f[src_path]
        is_sparse = is_group(node) and all(k in node for k in ("data", "indices", "indptr"))
        is_dense = is_dataset(node)
        
        if not (is_sparse or is_dense):
            ErrorJSON(f"Unsupported matrix layout at {src_path}")
        
        if is_dense:
            def get_block(start, end): return node[start:end, :]  # cells x genes
            return get_block
        
        # Detect sparse encoding
        enc = H5ADHandler._detect_sparse_encoding(node, n_cells, n_genes)
        
        if enc == "csr_matrix":
            # Pre-load CSR row pointers. For atlas-scale H5ADs this is tens of MB,
            # not ~200 KB; still far smaller than indices/data.
            try:
                indptr_full = node["indptr"][:]
            except OSError as e:
                msg = hdf5_io_error_message(e)
                ErrorJSON(msg if msg else f"Cannot read {src_path}/indptr: {e}")
            ds_indices = node["indices"]     # Keep as HDF5 reference (lazy)
            ds_data = node["data"]           # Keep as HDF5 reference (lazy)
            
            def get_block(start, end):
                ptr = indptr_full[start:end + 1].astype(np.int64)
                p0, p1 = int(ptr[0]), int(ptr[-1])
                
                # Empty block optimization
                if p0 == p1: return sp.csr_matrix((end - start, n_genes), dtype=DEFAULT_NP_DTYPE)
                
                # Load only needed data from disk
                indptr_local = (ptr - p0).astype(np.int64, copy=False)
                block_indices = ds_indices[p0:p1]
                block_data = ds_data[p0:p1]
                
                # Return sparse CSR directly (no .toarray())
                return sp.csr_matrix((block_data.astype(DEFAULT_NP_DTYPE, copy=False), block_indices.astype(np.int64, copy=False), indptr_local), shape=(end - start, n_genes))
            return get_block
        elif enc == "csc_matrix":
            try:
                X_csc = sp.csc_matrix((node["data"][:], node["indices"][:], node["indptr"][:]), shape=(n_cells, n_genes), dtype=DEFAULT_NP_DTYPE)
            except OSError as e:
                msg = hdf5_io_error_message(e)
                ErrorJSON(msg if msg else f"Cannot read {src_path}: {e}")
            csr_view = X_csc.tocsr()
            
            def get_block(start, end):
                # Extract rows (cells) start:end from the CSR view
                return csr_view[start:end, :]
    
            return get_block
        else:
            ErrorJSON(f"Unsupported sparse encoding: {enc}")

    @staticmethod
    def _transfer_metadata(f, group_path, loom, result, n_cells, n_genes, orientation, existing_paths, silent_skip=False):
        """
        Transfer obs (CELL) or var (GENE) metadata from H5AD to Loom.
        Handles categorical decoding (codes→categories).

        silent_skip: when True, paths that already exist in the loom are skipped
        without adding a warning. Used by the fallback sweep that re-reads /obs
        or /var after /raw/obs or /raw/var has already been transferred — there,
        "already exists" is the normal, expected outcome and shouldn't be noise.
        """
        if group_path not in f:
            return
        
        cols = H5ADHandler._table_columns(f, group_path)
        if not cols:
            return
        
        # Skip these internal columns
        skip_cols = {"_index", "categories", "codes", "__categories", "cat"}
        
        # Identify index column name if available
        node = f[group_path]
        index_col = None
        if is_group(node):
            index_col = node.attrs.get('_index', '_index')
            if isinstance(index_col, bytes):
                index_col = index_col.decode()
        
        for col in cols:
            if col in skip_cols or (index_col and col == index_col):
                continue
            
            values = None
            
            # ---- CASE 1: Group-based column ----
            # column-order may use nested paths (e.g. "Region/Tooth #"); flatten "/" for loom.
            loom_col = col.replace("/", "_")
            loom_path = f"/{'col' if orientation == 'CELL' else 'row'}_attrs/{loom_col}"
            if loom_path in existing_paths:
                if not silent_skip:
                    result.setdefault("warnings", []).append(f"Skipping {group_path}/{col} -> {loom_path} transfer: already exists.")
                continue

            if is_group(node):
                # h5py "in" only checks immediate children; nested column-order
                # paths like "Region/Tooth #" must be resolved via __getitem__.
                try:
                    item = node[col]
                except KeyError:
                    result.setdefault("warnings", []).append(
                        f"Skipping {group_path}/{col}: listed in column-order but missing from group."
                    )
                    continue
                
                # New-style categorical group: {categories, codes}
                if is_group(item) and 'categories' in item and 'codes' in item:
                    cats = H5ADHandler._decode_categories(item['categories'])
                    if cats is None:
                        result.setdefault("warnings", []).append(
                            f"Skipping {group_path}/{col}: unsupported categories (keys={list(item['categories'].keys())})."
                        )
                        continue
                    codes = item['codes'][:]
                    values = np.array([cats[c] if 0 <= c < len(cats) else "nan" for c in codes], dtype=object) # -1 = missing; out-of-range = corrupted

                # Nullable integer/boolean/string: {values, mask}
                elif is_group(item) and 'values' in item and 'mask' in item:
                    values = H5ADHandler._decode_nullable_group(item)
                    if values is None:
                        result.setdefault("warnings", []).append(
                            f"Skipping {group_path}/{col}: could not decode nullable group."
                        )
                        continue

                # Unknown / nested intermediate Group (e.g. parent of nested columns)
                elif is_group(item):
                    enc = item.attrs.get("encoding-type", None)
                    if isinstance(enc, bytes):
                        enc = enc.decode()
                    result.setdefault("warnings", []).append(
                        f"Skipping {group_path}/{col}: unsupported Group column "
                        f"(keys={list(item.keys())}, encoding-type={enc!r})."
                    )
                    continue
                
                # Old-style categorical: codes in dataset, categories elsewhere
                elif is_dataset(item) and np.issubdtype(item.dtype, np.integer):
                    cats = H5ADHandler._find_categories_for_column(f, group_path, col)
                    if cats is not None:
                        codes = item[:]
                        def map_code(c):
                            if c == -1: return "nan"
                            c = int(c)
                            return cats[c] if 0 <= c < len(cats) else "nan"
                        values = np.array([map_code(c) for c in codes], dtype=object)
                    else:
                        # H5T_ENUM datasets have integer backing dtype and are caught by the
                        # branch above, so _decode_enum_if_needed must be tried here before
                        # falling back to raw integers (e.g. AnnData boolean columns).
                        decoded = H5ADHandler._decode_enum_if_needed(item)
                        if decoded is not None:
                            values = np.array([str(v) for v in decoded.flat], dtype=object).reshape(decoded.shape)
                        else:
                            values = item[:]
                
                elif is_dataset(item):
                    decoded = H5ADHandler._decode_enum_if_needed(item)
                    if decoded is not None:
                        values = np.array([str(v) for v in decoded.flat], dtype=object).reshape(decoded.shape)
                    else:
                        raw_values = item[:]
                        if raw_values.dtype.kind in ('S', 'U', 'O'):
                            values = np.array([v.decode() if isinstance(v, bytes) else str(v) for v in raw_values], dtype=object)
                        elif raw_values.dtype.kind == 'b':  # plain boolean -> string
                            values = np.array([str(bool(v)) for v in raw_values], dtype=object)
                        else:
                            values = raw_values
                else:
                    result.setdefault("warnings", []).append(
                        f"Skipping {group_path}/{col}: unsupported HDF5 type {type(item).__name__}."
                    )
                    continue
            
            # ---- CASE 2: Compound dataset ----
            else:
                raw_values = node[col]
                
                # If integer codes and categories exist, decode them
                raw_arr = np.asarray(raw_values)
                if np.issubdtype(raw_arr.dtype, np.integer):
                    cats = H5ADHandler._find_categories_for_column(f, group_path, col)
                    if cats is not None:
                        def map_code(c):
                            if c == -1: return "nan"
                            c = int(c)
                            return cats[c] if 0 <= c < len(cats) else "nan"
                        values = np.array([map_code(c) for c in raw_values], dtype=object)
                    else:
                        # Compound field values lose H5T_ENUM metadata after field extraction,
                        # so emit as plain integers.
                        values = raw_arr
                elif raw_arr.dtype.kind in ('S', 'U', 'O'):
                    values = np.array([v.decode() if isinstance(v, (bytes, np.bytes_)) else str(v) for v in raw_arr], dtype=object)
                elif raw_arr.dtype.kind == 'b':  # plain boolean -> string
                    values = np.array([str(bool(v)) for v in raw_arr], dtype=object)
                else:
                    values = raw_arr
            
            if values is None:
                continue
            
            # Dimension check
            expected_len = n_cells if orientation == "CELL" else n_genes
            if len(values) != expected_len:
                entity = "cells" if orientation == "CELL" else "genes"
                result.setdefault("warnings", []).append(f"Skipping {col} from {group_path}: length mismatch. Expected {expected_len} {entity}, but found {len(values)}.")
                continue
            
            # Write using LoomFile's write_metadata
            meta = loom.write_metadata(values, loom_path, n_cells=n_cells, n_genes=n_genes, imported=1)
            result["metadata"].append(meta)
            existing_paths.add(loom_path)

    @staticmethod
    def _transfer_multidimensional_metadata(f, group_path, loom, result, n_cells, n_genes, orientation, existing_paths, silent_skip=False):
        """
        Transfer obsm (CELL) or varm (GENE) multidimensional matrices.
        Examples: PCA, UMAP, tSNE embeddings.

        silent_skip: when True, paths that already exist in the loom are skipped
        without adding a warning. Used by the fallback sweep that re-reads /obsm
        or /varm after /raw/obsm or /raw/varm has been transferred.
        """
        if group_path not in f:
            return
        
        group = f[group_path]
        if not is_group(group):
            return
        
        prefix = "col" if orientation == "CELL" else "row"
        
        for key in group.keys():
            loom_path = f"/{prefix}_attrs/{key}"
            
            if loom_path in existing_paths:
                if not silent_skip:
                    result.setdefault("warnings", []).append(f"Skipping {group_path}/{key} -> {loom_path} transfer: already exists.")
                continue
            
            try:
                item = group[key]
                
                if not is_dataset(item):
                    result.setdefault("warnings", []).append(f"Skipping {group_path}/{key}: not a dataset.")
                    continue
                
                # Dimension check
                expected_n = n_cells if orientation == "CELL" else n_genes
                actual_shape = item.shape
                if actual_shape[0] != expected_n:
                    result.setdefault("warnings", []).append(f"Skipping {group_path}/{key}: dimension mismatch. Expected {expected_n} {orientation.lower()}s, but found {actual_shape[0]}.")
                    continue
                
                # Handle compound datasets
                if _is_compound_dataset(item):
                    H5ADHandler._write_compound_and_register(item, loom, result, n_cells, n_genes, orientation, loom_path, existing_paths)
                    continue
                
                # Normal multidim write
                data = item[:]
                meta = loom.write_metadata(data, loom_path, n_cells=n_cells, n_genes=n_genes, imported=1)
                result["metadata"].append(meta)
                existing_paths.add(loom_path)
                
            except Exception as e:
                result.setdefault("warnings", []).append(f"Could not transfer {group_path}/{key}: {str(e)}")

    @staticmethod
    def _transfer_layers(f, loom, result, n_cells, n_genes, existing_paths, input_group):
        """
        Transfer H5AD /layers/* and alternative main matrices to Loom /layers.
        """
        
        # 1. Transfer explicit /layers/* (spliced/unspliced, normalized, etc.)
        if "/layers" in f:
            for layer_name in f["/layers"].keys():
                layer_path = f"/layers/{layer_name}"
                dest_path = f"/layers/{layer_name}"
                if layer_path == input_group:
                    continue # already written as the main matrix

                if dest_path in existing_paths:
                    result.setdefault("warnings", []).append(f"Skipping {layer_path} -> {dest_path} transfer: already exists.")
                    continue
                
                try:
                    l_cells, l_genes = H5ADHandler.get_size(f, layer_path)
                    if l_cells != n_cells or l_genes != n_genes:
                        result.setdefault("warnings", []).append(f"Skipping layer {layer_name}: dimension mismatch (expected {n_cells}x{n_genes}, found {l_cells}x{l_genes})")
                        continue
                    
                    # Write layer without heavy stats (gene_metadata=None)
                    block_reader = H5ADHandler._create_h5ad_block_reader(f=f, src_path=layer_path, n_cells=n_cells, n_genes=n_genes)
                    layer_stats = loom.write_expression_matrix(get_block=block_reader, n_cells=n_cells, n_genes=n_genes, gene_metadata=None, dest_path=dest_path)
                    
                    # Register metadata
                    meta = Metadata(name=dest_path, on="EXPRESSION_MATRIX", type="NUMERIC", nber_rows=n_genes, nber_cols=n_cells, dataset_size=loom.get_dataset_size(dest_path), nber_zeros=layer_stats["total_zeros"], is_count_table=layer_stats["is_count_table"], imported=1)
                    result["metadata"].append(meta)
                    existing_paths.add(dest_path)
                    
                except Exception as e:
                    result.setdefault("warnings", []).append(f"Failed to transfer layer {layer_name}: {str(e)}")
        
        # 2. Transfer alternative main matrices to /layers
        #    (e.g., if /X was selected as primary, save /raw/X and /raw.X as layers)
        candidates = ["/X", "/raw/X", "/raw.X"]
        
        for candidate in candidates:
            # Skip if not present or is the primary matrix
            if candidate not in f or candidate == input_group:
                continue
            
            try:
                c_cells, c_genes = H5ADHandler.get_size(f, candidate)
                if c_cells != n_cells or c_genes != n_genes:
                    result.setdefault("warnings", []).append(f"Skipping alternative matrix {candidate}: dimension mismatch (expected {n_cells}x{n_genes}, found {c_cells}x{c_genes})")
                    continue
                
                # Create safe layer name (e.g., "/raw/X" → "raw_X")
                layer_name = candidate.strip("/").replace("/", "_")
                dest_path = f"/layers/{layer_name}"
                
                if dest_path in existing_paths:
                    result.setdefault("warnings", []).append(f"Skipping {candidate} -> {dest_path} transfer: already exists.")
                    continue
                
                # Write alternative matrix as a layer without heavy stats (gene_metadata=None)
                block_reader = H5ADHandler._create_h5ad_block_reader(f=f, src_path=candidate, n_cells=n_cells, n_genes=n_genes)
                alt_stats = loom.write_expression_matrix(get_block=block_reader, n_cells=n_cells, n_genes=n_genes, gene_metadata=None, dest_path=dest_path)
                
                # Register metadata
                meta = Metadata(name=dest_path, on="EXPRESSION_MATRIX", type="NUMERIC", nber_rows=n_genes, nber_cols=n_cells, dataset_size=loom.get_dataset_size(dest_path), nber_zeros=alt_stats["total_zeros"], is_count_table=alt_stats["is_count_table"], imported=1)
                result["metadata"].append(meta)
                existing_paths.add(dest_path)
                
            except Exception as e:
                result.setdefault("warnings", []).append(f"Could not transfer alternative matrix {candidate}: {str(e)}")

    @staticmethod
    def _transfer_unstructured_metadata(f, loom, result, n_cells, n_genes, existing_paths):
        """
        Transfer uns (unstructured global metadata) from H5AD to Loom /attrs.
        Skips categorical lookup tables (*_categories, *_levels, *_codes).
        Skips uns/spatial: that is handled separately by _transfer_spatial_metadata
        so that the scFAIR v7.1.0 spatial hierarchy is preserved (rather than being
        flattened with '_' separators, which is ambiguous when library_id contains
        underscores).
        """
        if "uns" not in f:
            return
        
        def should_skip_uns_key(key: str) -> bool:
            """Skip categorical lookup tables."""
            k = key.lower()
            return k.endswith("_categories") or k.endswith("_levels") or k.endswith("_codes")
        
        def walk(group, prefix=""):
            for key in group.keys():
                # Spatial metadata gets its own dedicated transfer that preserves
                # nested structure. Only skip at the top level of uns.
                if prefix == "" and key == "spatial":
                    continue

                item = group[key]
                attr_name = f"{prefix}{key}"
                
                if should_skip_uns_key(attr_name):
                    continue
                
                loom_path = f"/attrs/{attr_name}"
                
                if is_group(item):
                    walk(item, prefix=f"{attr_name}_")
                    continue
                
                if not is_dataset(item):
                    continue
                
                if loom_path in existing_paths:
                    result.setdefault("warnings", []).append(f"Skipping /uns/{attr_name} -> {loom_path} transfer: already exists.")
                    continue
                
                # Handle compound datasets
                if _is_compound_dataset(item):
                    H5ADHandler._write_compound_and_register(item, loom, result, n_cells, n_genes, "GLOBAL", loom_path, existing_paths)
                    continue
                
                try:
                    decoded = H5ADHandler._decode_enum_if_needed(item)
                    if decoded is not None:
                        val = decoded
                    else:
                        val = item[()]
                    if isinstance(val, (bytes, np.bytes_)):
                        val = val.decode("utf-8")
                    elif isinstance(val, np.ndarray) and val.dtype.kind in ("S", "U"):
                        val = np.array([v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in val.flatten()]).reshape(val.shape)
                    
                    meta = loom.write_metadata(val, loom_path, n_cells=n_cells, n_genes=n_genes, imported=1)
                    result["metadata"].append(meta)
                    existing_paths.add(loom_path)
                    
                except Exception as e:
                    result.setdefault("warnings", []).append(f"Skipping uns item {attr_name}: {str(e)}")
        
        walk(f["uns"])

    @staticmethod
    def _transfer_spatial_metadata(f, loom, result, n_cells, n_genes, existing_paths):
        """
        Transfer uns['spatial'] from an H5AD to the Loom file, preserving the
        scFAIR v7.1.0 hierarchical structure for spatial transcriptomics
        (Visium / Slide-seqV2).

        Mapping (relative to the Loom root):
            uns['spatial']['is_single']
                -> /attrs/spatial/is_single
            uns['spatial'][library_id]['images']['fullres' | 'hires']
                -> /attrs/spatial/<library_id>/images/{fullres,hires}   (uint8, 3D)
            uns['spatial'][library_id]['scalefactors']['spot_diameter_fullres' | 'tissue_hires_scalef']
                -> /attrs/spatial/<library_id>/scalefactors/{spot_diameter_fullres,tissue_hires_scalef}   (float scalars)

        Also marks ``result['is_spatial'] = True`` so downstream consumers can
        recognise that the Loom carries Space Ranger outputs.
        """
        if "uns" not in f or "spatial" not in f["uns"]:
            return

        spatial_grp = f["uns/spatial"]
        if not is_group(spatial_grp):
            return

        result["is_spatial"] = 1

        # Identify the library_id (any group child of uns/spatial that isn't is_single)
        library_id = None
        for k in spatial_grp.keys():
            if k == "is_single":
                continue
            if is_group(spatial_grp[k]):
                library_id = k
                break
        if library_id is not None:
            result["spatial_library_id"] = library_id

        def write_dataset_at(loom_path, item):
            """Write a single dataset (image, scalar, ...) into the Loom at loom_path."""
            if loom_path in existing_paths:
                result.setdefault("warnings", []).append(
                    f"Skipping {item.name} -> {loom_path}: path already exists.")
                return
            try:
                # Decode enum (e.g. booleans encoded as H5T_ENUM)
                decoded = H5ADHandler._decode_enum_if_needed(item)
                if decoded is not None:
                    val = decoded
                else:
                    val = item[()]
                if isinstance(val, (bytes, np.bytes_)):
                    val = val.decode("utf-8")
                elif isinstance(val, np.ndarray) and val.dtype.kind in ("S", "U"):
                    val = np.array(
                        [v.decode("utf-8") if isinstance(v, bytes) else str(v)
                         for v in val.flatten()]
                    ).reshape(val.shape)

                # is_single is mandated as a bool by scFAIR v7.1.0. AnnData often
                # stores it as an H5T_ENUM with labels "TRUE"/"FALSE", which the
                # decode step above turns into a scalar string. Convert back to a
                # native bool so downstream consumers (and the metadata JSON's
                # type field) see it correctly.
                if loom_path.endswith("/is_single"):
                    if isinstance(val, np.ndarray):
                        scalar = val.item() if val.shape == () else (val.flatten()[0] if val.size else None)
                    else:
                        scalar = val
                    if isinstance(scalar, (bytes, np.bytes_)):
                        scalar = scalar.decode("utf-8")
                    if isinstance(scalar, str):
                        val = scalar.strip().lower() in ("true", "1", "yes", "t")
                    elif isinstance(scalar, (int, np.integer)):
                        val = bool(int(scalar))
                    elif isinstance(scalar, (bool, np.bool_)):
                        val = bool(scalar)

                meta = loom.write_metadata(val, loom_path, n_cells=n_cells,
                                           n_genes=n_genes, imported=1)
                result["metadata"].append(meta)
                existing_paths.add(loom_path)
            except Exception as e:
                result.setdefault("warnings", []).append(
                    f"Skipping uns/spatial item {loom_path}: {str(e)}")

        def walk_spatial(grp, dest_prefix):
            """Recursively walk a spatial group, preserving hierarchy under dest_prefix."""
            for key in grp.keys():
                item = grp[key]
                dest_path = f"{dest_prefix}/{key}"

                if is_group(item):
                    walk_spatial(item, dest_path)
                    continue

                if is_dataset(item):
                    if _is_compound_dataset(item):
                        H5ADHandler._write_compound_and_register(
                            item, loom, result, n_cells, n_genes, "GLOBAL",
                            dest_path, existing_paths)
                    else:
                        write_dataset_at(dest_path, item)

        walk_spatial(spatial_grp, "/attrs/spatial")

    @staticmethod
    def _write_compound_and_register(src_obj: h5py.Dataset, loom, result: dict, n_cells: int, n_genes: int, orientation: str, loom_path: str, existing_paths: set[str]) -> None:
        """Write a compound/structured HDF5 dataset into Loom as a regular (non-compound) dataset.
        - If the compound dtype has 1 field, writes it as a 1D vector.
        - If it has multiple fields, writes it as a 2D matrix (n_rows × n_fields).
        """
        if loom_path in existing_paths: 
            result.setdefault("warnings", []).append(f"Skipping {src_obj.name} -> {loom_path} transfer: already exists.")
            return

        try:
            fields = list(src_obj.dtype.names or [])
            if not fields:
                result.setdefault("warnings", []).append(f"Skipping compound dataset {loom_path}: no fields.")
                return

            data = src_obj[()]  # structured ndarray (possibly >1D)
            arr = np.asarray(data)
            data_flat = arr.reshape(-1) if arr.ndim > 1 else arr
            n_rows = int(data_flat.shape[0])

            def field_is_numeric(fname: str) -> bool:
                dt = src_obj.dtype.fields[fname][0]
                return np.issubdtype(dt, np.number) or np.issubdtype(dt, np.bool_)

            all_numeric = all(field_is_numeric(f) for f in fields)

            if len(fields) == 1:
                col = np.asarray(data_flat[fields[0]]).reshape(-1)
                if col.dtype.kind in ("S", "O", "U"):
                    col = np.array([v.decode(errors="ignore") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in col], dtype=object)
                meta = loom.write_metadata(col, loom_path, n_cells=n_cells, n_genes=n_genes, imported=1)
                result["metadata"].append(meta)
                existing_paths.add(loom_path)
                return

            if all_numeric:
                mat = np.empty((n_rows, len(fields)), dtype=DEFAULT_NP_DTYPE)
                for j, f_ in enumerate(fields):
                    mat[:, j] = np.asarray(data_flat[f_], dtype=DEFAULT_NP_DTYPE)
            else:
                mat = np.empty((n_rows, len(fields)), dtype=object)
                for j, f_ in enumerate(fields):
                    col = np.asarray(data_flat[f_]).reshape(-1)
                    mat[:, j] = [v.decode(errors="ignore") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in col]

            meta = loom.write_metadata(mat, loom_path, n_cells=n_cells, n_genes=n_genes, imported=1)
            result["metadata"].append(meta)
            existing_paths.add(loom_path)

        except Exception as e:
            result.setdefault("warnings", []).append(f"Could not write compound dataset {loom_path}: {e}")

    @staticmethod
    def parse(args, file_path: str, out_dir: Path, gene_db: MapGene, loom, result):

        try:
            h5_file = h5py.File(file_path, "r")
        except OSError as e:
            if "truncated file" in str(e).lower():
                ErrorJSON(truncated_h5ad_error_message(e, file_path))
            raise

        with h5_file as f:
            return H5ADHandler.parse_anndata(args, f, file_path, out_dir, gene_db, loom, result)

    @staticmethod
    def parse_anndata(args, f, file_path: str, out_dir: Path, gene_db: MapGene, loom, result):
        """Parse the AnnData opened as `f`: an h5py file (.h5ad), or an h5py-like root from anndata_store (an
        AnnData-Zarr store, the RNA modality of a MuData file), read by the same code."""
        if args.sel is not None:
            if args.sel not in f:
                ErrorJSON(f"--sel path {args.sel!r} not found")
            input_group = args.sel
        else:
            candidates = ["/X", "/raw/X", "/raw.X"]
            matches = [g for g in candidates if g in f]
            if len(matches) == 0:
                ErrorJSON(f"No candidate matrix found in {candidates}. Provide --sel.")
            if len(matches) > 1:
                ErrorJSON(f"Multiple candidate matrices found {matches}. Provide --sel.")
            input_group = matches[0]

        result["input_group"] = input_group
        n_cells, n_genes = H5ADHandler.get_size(f, input_group)
        result["nber_cols"] = int(n_cells)
        result["nber_rows"] = int(n_genes)

        var_path = "/var"
        obs_path = "/obs"
        obsm_path = "/obsm"
        varm_path = "/varm"
        if input_group == "/raw.X":
            var_path = "/raw.var" if "/raw.var" in f else var_path
            obs_path = "/raw.obs" if "/raw.obs" in f else obs_path
            obsm_path = "/raw.obsm" if "/raw.obsm" in f else obsm_path
            varm_path = "/raw.varm" if "/raw.varm" in f else varm_path
        elif input_group == "/raw/X":
            var_path = "/raw/var" if "/raw/var" in f else var_path
            obs_path = "/raw/obs" if "/raw/obs" in f else obs_path
            obsm_path = "/raw/obsm" if "/raw/obsm" in f else obsm_path
            varm_path = "/raw/varm" if "/raw/varm" in f else varm_path

        gene_names, var_path = H5ADHandler.index_or_fallback(f, var_path, ("/var", "/raw/var", "/raw.var"), n_genes, "GENE", result)
        cell_ids, obs_path = H5ADHandler.index_or_fallback(f, obs_path, ("/obs", "/raw/obs", "/raw.obs"), n_cells, "CELL", result)

        # Which scFAIR feature_* columns does the original file already carry?
        # These come from var_path (and /var, since the fallback sweep also
        # transfers it). If present, we keep them and skip recomputing.
        scfair_feature_names = {"feature_biotype", "feature_type", "feature_reference",
                                "feature_chromosome", "feature_length"}
        present_cols = set(H5ADHandler._table_columns(f, var_path))
        if var_path != "/var":
            present_cols |= set(H5ADHandler._table_columns(f, "/var"))
        file_feature_cols = scfair_feature_names & present_cols

        # Which scFAIR dataset-level (uns) keys does the file already carry?
        scfair_uns_names = {"organism", "organism_ontology_term_id", "ensembl_database",
                            "ensembl_release", "ensembl_assembly", "schema_version",
                            "schema_reference"}
        file_uns_keys = set()
        if "/uns" in f and is_group(f["/uns"]):
            file_uns_keys = scfair_uns_names & set(f["/uns"].keys())

        parsed_genes, _ = loom.write_names_and_gene_db(cell_ids=cell_ids, original_gene_names=gene_names, gene_db=gene_db, output_dir=out_dir, result=result, n_cells=n_cells, n_genes=n_genes, organism_info=getattr(loom, "organism_info", None), file_feature_cols=file_feature_cols, file_uns_keys=file_uns_keys)

        # Write Expression Matrix
        H5ADHandler.verify_sparse_readable(f, input_group, file_path)
        block_reader = H5ADHandler._create_h5ad_block_reader(f=f, src_path=input_group, n_cells=n_cells, n_genes=n_genes)
        stats = loom.write_expression_matrix(get_block=block_reader, n_cells=n_cells, n_genes=n_genes, gene_metadata=parsed_genes, dest_path="/matrix")

        ## Transfer Metadata
        existing_paths = ({input_group} | {m.name for m in result["metadata"]} | LoomFile._reserved_paths())
        
        # Transfer OBS (Cells)
        H5ADHandler._transfer_metadata(f, obs_path, loom, result, n_cells, n_genes, "CELL", existing_paths)
        if obs_path != "/obs":
            # Fallback sweep: pick up any /obs columns not present in /raw/obs.
            # Columns shared with /raw/obs hit "already exists" by design — that's
            # the normal case, so suppress the warning for this pass.
            H5ADHandler._transfer_metadata(f, "/obs", loom, result, n_cells, n_genes, "CELL", existing_paths, silent_skip=True)
        
        # Transfer VAR (Genes)
        H5ADHandler._transfer_metadata(f, var_path, loom, result, n_cells, n_genes, "GENE", existing_paths)
        if var_path != "/var":
            # Fallback sweep: pick up any /var columns not present in /raw/var.
            H5ADHandler._transfer_metadata(f, "/var", loom, result, n_cells, n_genes, "GENE", existing_paths, silent_skip=True)
        
        # Transfer OBSM (Cell Embeddings)
        H5ADHandler._transfer_multidimensional_metadata(f, obsm_path, loom, result, n_cells, n_genes, "CELL", existing_paths)
        if obsm_path != "/obsm": 
            H5ADHandler._transfer_multidimensional_metadata(f, "/obsm", loom, result, n_cells, n_genes, "CELL", existing_paths, silent_skip=True)
        
        # Transfer VARM (Gene Embeddings)
        H5ADHandler._transfer_multidimensional_metadata(f, varm_path, loom, result, n_cells, n_genes, "GENE", existing_paths)
        if varm_path != "/varm": 
            H5ADHandler._transfer_multidimensional_metadata(f, "/varm", loom, result, n_cells, n_genes, "GENE", existing_paths, silent_skip=True)

        # Transfer uns (unstructured global metadata) — skips uns/spatial
        H5ADHandler._transfer_unstructured_metadata(f, loom, result, n_cells, n_genes, existing_paths)

        # Transfer uns/spatial separately (scFAIR v7.1.0 spatial schema:
        # is_single + library_id with nested images and scalefactors)
        H5ADHandler._transfer_spatial_metadata(f, loom, result, n_cells, n_genes, existing_paths)

        # Transfer Layers + Alternative matrices like 'spliced'/'unspliced' or 'transformed'
        H5ADHandler._transfer_layers(f, loom, result, n_cells, n_genes, existing_paths, input_group)

        return stats

class ZarrHandler:
    """AnnData-Zarr store archived as one .zarr.zip file (Zarr format 2 or 3): read with zarr and imported as an
    .h5ad file (same matrices, metadata and embeddings)."""
    @staticmethod
    def parse(args, file_path: str, out_dir: Path, gene_db: MapGene, loom, result):
        try:
            store = open_zarr_anndata(file_path)
        except StoreError as e:
            ErrorJSON(str(e))
        with store as f:
            result["warnings"].extend(store.notes)
            return H5ADHandler.parse_anndata(args, f, file_path, out_dir, gene_db, loom, result)

class H5MUHandler:
    """MuData .h5mu file: the project is made from the RNA modality, mod['rna'] (expression matrix, layers, raw, gene
    metadata), with the global obs columns plus the mod['rna'].obs columns as cell metadata, the global plus the
    mod['rna'] embeddings and uns (the global element wins on a name clash). The other modalities (ATAC) are not
    imported: an ASAP project holds one expression matrix."""
    @staticmethod
    def parse(args, file_path: str, out_dir: Path, gene_db: MapGene, loom, result):
        try:
            h5_file = h5py.File(file_path, "r")
        except OSError as e:
            if "truncated file" in str(e).lower():
                ErrorJSON(truncated_h5ad_error_message(e, file_path))
            raise
        with h5_file as f:
            try:
                view = MuDataRnaView(f)
            except StoreError as e:
                ErrorJSON(str(e))
            result["modalities"] = view.modalities
            note = view.modality_note()
            if note:
                print(note, file=sys.stderr)  # parsing log (stdout carries the JSON when -o is not given)
                result["messages"].append(note)
            for warning in view.warnings():
                print(warning, file=sys.stderr)
                result["warnings"].append(warning)
            return H5ADHandler.parse_anndata(args, view, file_path, out_dir, gene_db, loom, result)

class LoomHandler:
    @staticmethod
    def _find_first_existing(f: h5py.File, paths: list[str]) -> str | None:
        for p in paths:
            if p in f:
                return p
        return None

    @staticmethod
    def _as_str_list(arr) -> list[str]:
        """
        Convert HDF5 array to list of strings, handling bytes/numpy types.
        Used for reading cell IDs and gene names from Loom files.
        """
        flat = arr.ravel() if isinstance(arr, np.ndarray) else arr
        out = []
        for v in flat:
            if isinstance(v, (bytes, np.bytes_, np.void)):
                out.append(v.decode(errors="ignore"))
            else:
                out.append(str(v))
        return out

    @staticmethod
    def _infer_cell_ids(f: h5py.File, n_cells: int) -> list[str]:
        candidates = [
            "/col_attrs/CellID", "/col_attrs/cell_id", "/col_attrs/cell_ids",
            "/col_attrs/barcode", "/col_attrs/barcodes", "/col_attrs/Barcode",
            "/col_attrs/obs_names", "/col_attrs/index", "/col_attrs/_index",
        ]
        p = LoomHandler._find_first_existing(f, candidates)
        if p and isinstance(f[p], h5py.Dataset):
            vals = f[p][:]
            cell_ids = LoomHandler._as_str_list(vals)
            if len(cell_ids) == n_cells:
                return cell_ids
        return [f"Cell_{i+1}" for i in range(n_cells)]

    @staticmethod
    def _infer_gene_names(f: h5py.File, n_genes: int) -> list[str]:
        """
        Per-gene fallback across multiple candidate row_attrs vectors:
        for each gene i, take the first non-empty value from the ordered candidates.
        If all candidates are empty/missing for a gene, fall back to "Gene_{i+1}".
        """
        candidates = [
            "/row_attrs/Accession", "/row_attrs/Name", "/row_attrs/Gene", "/row_attrs/Original_Gene",
            "/row_attrs/gene", "/row_attrs/gene_name", "/row_attrs/var_names",
            "/row_attrs/index", "/row_attrs/_index",
        ]
        
        # Load all usable candidate vectors (must exist, be dataset, and have correct length)
        loaded: list[tuple[str, list[str]]] = []
        for p in candidates:
            if p in f and isinstance(f[p], h5py.Dataset):
                try:
                    vals = f[p][:]
                    vec = LoomHandler._as_str_list(vals)
                except Exception:
                    continue
                if len(vec) == n_genes:
                    loaded.append((p, vec))
        
        if not loaded:
            return [f"Gene_{i+1}" for i in range(n_genes)]
        
        def is_empty(s: str) -> bool:
            if s is None:
                return True
            ss = str(s).strip()
            # "__unknown" is what ASAP writes in Accession for genes not found in the DB: fall through to the next candidate
            return (ss == "" or ss.lower() in {"nan", "null", "0", "__unknown"})
        
        # Per-gene fallback: first non-empty across loaded candidates
        out: list[str] = []
        for i in range(n_genes):
            chosen = None
            for p, vec in loaded:
                v = vec[i]
                if not is_empty(v):
                    chosen = str(v).strip()
                    break
            
            if chosen is None:
                out.append(f"Gene_{i+1}")
            else:
                out.append(chosen)
        
        return out

    @staticmethod
    def _create_loom_block_reader(f: h5py.File, src_path: str, n_cells: int, n_genes: int):
        """
        Creates a block reader for Loom matrices.
        Returns: get_block(start, end) -> ndarray(cells x genes)
        """
        node = f[src_path]
        if not isinstance(node, h5py.Dataset):
            ErrorJSON(f"Unsupported Loom matrix layout at {src_path}: expected dataset")
        
        if tuple(node.shape) != (n_genes, n_cells):
            ErrorJSON(f"Matrix dimension mismatch at {src_path}: expected {(n_genes, n_cells)}, got {tuple(node.shape)}")
        
        def get_block(start, end):
            block_gxc = np.array(node[:, start:end], copy=False)  # genes x cells
            return block_gxc.T  # cells x genes
        
        return get_block

    @staticmethod
    def _same_dataset_values(src, dst, max_values: int = 20_000_000) -> bool:
        """True when two datasets hold the same values (strings compared decoded, numbers by value whatever the dtype)."""
        if not isinstance(src, h5py.Dataset) or not isinstance(dst, h5py.Dataset):
            return False
        def squeezed(shape):  # a scalar and a 1-element array (R writes "3.0.0" as shape (1,)) hold the same value
            return tuple(d for d in shape if d != 1)
        if squeezed(src.shape) != squeezed(dst.shape) or src.size > max_values or _is_compound_dataset(src) or _is_compound_dataset(dst):
            return False
        def flat(ds):
            x = np.asarray(ds[()]).reshape(-1)
            if x.dtype.kind in ("S", "O", "U"):
                return np.array([v.decode(errors="ignore") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in x], dtype=object)
            return x
        try:
            a, b = flat(src), flat(dst)
            if a.dtype == object or b.dtype == object:
                return a.dtype == b.dtype and bool(np.all(a == b))
            if np.issubdtype(a.dtype, np.floating) or np.issubdtype(b.dtype, np.floating):
                # Same at float32 precision (parse may store a float64 input as float32)
                return bool(np.allclose(a.astype(np.float64), b.astype(np.float64), rtol=1e-6, atol=0, equal_nan=True))
            return bool(np.array_equal(a, b))
        except (TypeError, ValueError, OSError):
            return False

    @staticmethod
    def _transfer_other_datasets(src_f: h5py.File, loom: LoomFile, result: dict, n_cells: int, n_genes: int, existing_paths: set[str]):
        """
        Transfer all other datasets from source Loom file to output Loom file.
        """
        skip_prefixes = ("/matrix",)
        
        def should_skip(full_path: str, obj: h5py.Dataset) -> bool:
            if full_path in existing_paths:
                # Parse already wrote this path (CellID, Accession, Original_Gene, LOOM_SPEC_VERSION, ...). Usually from
                # this same file (e.g. a Loom made by ASAP's integration): say nothing then; warn only if the uploaded
                # values differ, since they are dropped.
                if not LoomHandler._same_dataset_values(obj, loom.handle.get(full_path)):
                    result.setdefault("warnings", []).append(
                        f"Kept the {full_path} computed by ASAP; the uploaded file's {full_path} has different values and was not copied.")
                return True
            for spx in skip_prefixes:
                if full_path == spx or full_path.startswith(spx + "/"):
                    return True
            return False

        def write_compound_as_regular(obj: h5py.Dataset, full_path: str) -> None:
            fields = list(obj.dtype.names or [])
            if not fields:
                result["warnings"].append(f"Skipping compound dataset {full_path}: no fields.")
                return
            data = obj[:]  # structured ndarray
            data_flat = data.reshape(-1) if data.ndim > 1 else data
            n_rows = int(data_flat.shape[0])

            def field_is_numeric(fname: str) -> bool:
                dt = obj.dtype.fields[fname][0]
                return np.issubdtype(dt, np.number) or np.issubdtype(dt, np.bool_)

            all_numeric = all(field_is_numeric(f) for f in fields)

            if len(fields) == 1:
                col = np.asarray(data_flat[fields[0]]).reshape(-1)
                if col.dtype.kind in ("S", "O", "U"):
                    col = np.array([v.decode(errors="ignore") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in col], dtype=object)
                meta = loom.write_metadata(col, full_path, n_cells=n_cells, n_genes=n_genes, imported=1)
                result["metadata"].append(meta)
                existing_paths.add(full_path)
                return

            if all_numeric:
                mat = np.empty((n_rows, len(fields)), dtype=DEFAULT_NP_DTYPE)
                for j, f_ in enumerate(fields):
                    mat[:, j] = np.asarray(data_flat[f_], dtype=DEFAULT_NP_DTYPE)
            else:
                mat = np.empty((n_rows, len(fields)), dtype=object)
                for j, f_ in enumerate(fields):
                    col = np.asarray(data_flat[f_]).reshape(-1)
                    mat[:, j] = [v.decode(errors="ignore") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in col]

            meta = loom.write_metadata(mat, full_path, n_cells=n_cells, n_genes=n_genes, imported=1)
            result["metadata"].append(meta)
            existing_paths.add(full_path)

        def visitor(name: str, obj):
            full_path = "/" + name if not name.startswith("/") else name
            if not isinstance(obj, h5py.Dataset):
                return
            if should_skip(full_path, obj):
                return
            try:
                if _is_compound_dataset(obj):
                    write_compound_as_regular(obj, full_path)
                    return
                if full_path.startswith("/layers/") and tuple(obj.shape) == (n_genes, n_cells) and np.issubdtype(obj.dtype, np.number):
                    # Expression layer: copy block by block (velocyto spliced/unspliced layers can exceed RAM if read at once)
                    block_reader = LoomHandler._create_loom_block_reader(f=src_f, src_path=full_path, n_cells=n_cells, n_genes=n_genes)
                    layer_stats = loom.write_expression_matrix(get_block=block_reader, n_cells=n_cells, n_genes=n_genes, gene_metadata=None, dest_path=full_path)
                    result["metadata"].append(Metadata(name=full_path, on="EXPRESSION_MATRIX", type="NUMERIC", nber_rows=n_genes, nber_cols=n_cells, dataset_size=loom.get_dataset_size(full_path), nber_zeros=layer_stats["total_zeros"], is_count_table=layer_stats["is_count_table"], imported=1))
                    existing_paths.add(full_path)
                    return
                if full_path.startswith(("/col_graphs/", "/row_graphs/")):
                    # Graph edge lists (a, b, w) have one entry per edge, not per cell/gene: keep them in the loom, but not as metadata
                    loom.write_raw(obj[()], full_path)
                    existing_paths.add(full_path)
                    return
                val = obj[()]
                meta = loom.write_metadata(val, full_path, n_cells=n_cells, n_genes=n_genes, imported=1)
                result["metadata"].append(meta)
                existing_paths.add(full_path)
            except Exception as e:
                result["warnings"].append(f"Could not copy dataset {full_path}: {e}")

        src_f.visititems(visitor)

    @staticmethod
    def parse(args, file_path: str, out_dir: Path, gene_db: MapGene, loom, result):

        with h5py.File(file_path, "r") as f:
            matrix_path = args.sel or LoomHandler._find_first_existing(f, ["/matrix"])
            if not matrix_path or matrix_path not in f:
                ErrorJSON("Could not find Loom main matrix. Provide --sel or ensure /matrix exists.")
            node = f[matrix_path]
            if not isinstance(node, h5py.Dataset) or len(node.shape) != 2:
                ErrorJSON(f"Unsupported Loom main matrix at {matrix_path}")

            n_genes, n_cells = int(node.shape[0]), int(node.shape[1])
            result["nber_rows"] = n_genes
            result["nber_cols"] = n_cells
            result["input_group"] = matrix_path

            cell_ids = LoomHandler._infer_cell_ids(f, n_cells)
            gene_names = LoomHandler._infer_gene_names(f, n_genes)

            # Re-import of an ASAP loom: keep its Original_Gene (the user's identifiers) instead of overwriting it
            # with the inferred names, which prefer Accession and are only used as DB queries
            original_gene_names = gene_names
            if "/row_attrs/Original_Gene" in f and isinstance(f["/row_attrs/Original_Gene"], h5py.Dataset):
                orig = LoomHandler._as_str_list(f["/row_attrs/Original_Gene"][:])
                if len(orig) == n_genes:
                    original_gene_names = [o if o.strip() else g for o, g in zip(orig, gene_names)]

            parsed_genes, _ = loom.write_names_and_gene_db(cell_ids=cell_ids, original_gene_names=original_gene_names, gene_db=gene_db, gene_db_queries=gene_names, output_dir=out_dir, result=result, n_cells=n_cells, n_genes=n_genes, organism_info=getattr(loom, "organism_info", None))

            block_reader = LoomHandler._create_loom_block_reader(f=f, src_path=matrix_path, n_cells=n_cells, n_genes=n_genes)
            stats = loom.write_expression_matrix(get_block=block_reader, n_cells=n_cells, n_genes=n_genes, gene_metadata=parsed_genes, dest_path="/matrix")

            ## Transfer Metadata
            existing_paths = ({m.name for m in result["metadata"]} | LoomFile._reserved_paths())

            LoomHandler._transfer_other_datasets(src_f=f, loom=loom, result=result, n_cells=n_cells, n_genes=n_genes, existing_paths=existing_paths)

        return stats

class H510xHandler:
    @staticmethod
    def _find_10x_groups(f: h5py.File) -> list[str]:
        out = []
        for key in f.keys():
            if isinstance(f[key], h5py.Group):
                grp = f[key]
                if {"barcodes", "data", "indices", "indptr", "shape"}.issubset(grp.keys()):
                    out.append(key)
        return out

    @staticmethod
    def _pick_group(f: h5py.File, sel: str | None) -> str:
        candidates = H510xHandler._find_10x_groups(f)
        if sel is not None:
            if sel in f and isinstance(f[sel], h5py.Group):
                grp = f[sel]
                if {"barcodes", "data", "indices", "indptr", "shape"}.issubset(grp.keys()):
                    return sel
                ErrorJSON(f"--sel {sel!r} is not a valid 10x group.")
            ErrorJSON(f"--sel {sel!r} not found.")
        if len(candidates) == 0:
            ErrorJSON("No valid 10x matrix group found.")
        if len(candidates) > 1:
            ErrorJSON(f"Multiple 10x groups found: {candidates}. Use --sel.")
        return candidates[0]

    @staticmethod
    def _decode_list(arr) -> list[str]:
        out = []
        for v in arr:
            if isinstance(v, (bytes, np.bytes_, np.void)):
                try:
                    out.append(v.decode(errors="ignore"))
                except Exception:
                    out.append(str(v))
            else:
                out.append(str(v))
        return out

    @staticmethod
    def _read_feature_ids_and_names(grp: h5py.Group, n_genes: int) -> tuple[list[str], list[str] | None]:
        """
        Returns (ids, symbols). ids are the unique feature IDs (Ensembl for Cell Ranger references), used as the
        gene identifiers like the MEX path does; symbols (possibly duplicated) are returned separately, or None.
        Cell Ranger v2: genes (IDs) + gene_names (symbols). Cell Ranger v3+: features/id + features/name.
        """
        def read(ds) -> list[str]:
            vec = H510xHandler._decode_list(ds[:])
            return (vec + [f"Gene_{i+1}" for i in range(len(vec), n_genes)])[:n_genes]
        fg = grp["features"] if "features" in grp and isinstance(grp["features"], h5py.Group) else None
        ids = read(grp["genes"]) if "genes" in grp else (read(fg["id"]) if fg is not None and "id" in fg else None)
        names = read(grp["gene_names"]) if "gene_names" in grp else (read(fg["name"]) if fg is not None and "name" in fg else None)
        if ids is None:
            return (names if names is not None else [f"Gene_{i+1}" for i in range(n_genes)]), None
        return ids, names

    @staticmethod
    def _create_10x_block_reader(grp: h5py.Group, n_cells: int, n_genes: int):
        """
        Creates a block reader for 10x CSC sparse matrices.
        Returns: get_block(start, end) -> ndarray(cells x genes)
        """
        for k in ("data", "indices", "indptr", "shape"):
            if k not in grp:
                ErrorJSON(f"10x group missing '{k}'")
        
        shape = tuple(int(x) for x in grp["shape"][:])
        if shape != (n_genes, n_cells):
            ErrorJSON(f"10x shape mismatch: expected {(n_genes, n_cells)}, got {shape}")
        
        # Hybrid loading - pre-load pointers, lazy-load data
        indptr_full = grp["indptr"][:]  # Small array (~200 KB)
        ds_indices = grp["indices"]     # Keep as HDF5 reference (lazy)
        ds_data = grp["data"]           # Keep as HDF5 reference (lazy)

        if int(indptr_full.shape[0]) != n_cells + 1: ErrorJSON("Unexpected 10x indptr length (expected CSC with columns=cells).")

        def get_block(start, end):
            ptr = indptr_full[start:end + 1]
            ptr0, ptrN = int(ptr[0]), int(ptr[-1])
            
            # Empty block optimization
            if ptr0 == ptrN: return sp.csr_matrix((end - start, n_genes), dtype=DEFAULT_NP_DTYPE)
            
            # Calculate relative pointers for CSR construction
            indptr_local = (ptr - ptr0).astype(np.int64, copy=False)
            
            # Load only the data/indices required for this block from HDF5
            block_indices = ds_indices[ptr0:ptrN]
            block_data = ds_data[ptr0:ptrN]
            
            # Return sparse CSR directly (no .toarray(), no transpose)
            # Note: 10x is stored as CSC (genes × cells), we build CSR (cells × genes)
            return sp.csr_matrix((block_data.astype(DEFAULT_NP_DTYPE, copy=False), block_indices.astype(np.int64, copy=False), indptr_local), shape=(end - start, n_genes))
        
        return get_block

    @staticmethod
    def _transfer_10x_feature_extras(grp: h5py.Group, loom, result: dict, n_genes: int, n_cells: int, existing_paths: set[str]):
        """
        Write extra 10x features/* vectors into /row_attrs/<key>.
        """
        if "features" not in grp: return
        fg = grp["features"]
        # Make sure it's a group (not a dataset)
        if not hasattr(fg, "keys"): return

        for k in fg.keys():
            if k in {"name", "id"}: continue
            node = fg[k]
            if not hasattr(node, "shape"): continue # only datasets
            
            # must be feature-length vector
            try:
                if len(node.shape) != 1 or node.shape[0] != n_genes:
                    continue
            except Exception:
                continue

            path = f"/row_attrs/{k}"
            if path in existing_paths:
                result.setdefault("warnings", []).append(f"Skipping {grp}/features/{node} -> {path} transfer: already exists.")
                continue

            try:
                arr = node[:]
            except Exception:
                continue

            if hasattr(arr, "dtype") and arr.dtype.kind in ("S", "O", "U"):
                arr = np.array([v.decode(errors="ignore") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in arr], dtype=object)

            meta = loom.write_metadata(arr, path, n_cells=n_cells, n_genes=n_genes, imported=1)
            result["metadata"].append(meta)
            existing_paths.add(path)

    @staticmethod
    def parse(args, file_path: str, out_dir: Path, gene_db: MapGene, loom: LoomFile, result):

        with h5py.File(file_path, "r") as f:
            group_name = H510xHandler._pick_group(f, args.sel)
            grp = f[group_name]
            result["input_group"] = group_name

            n_genes = int(grp["shape"][0])
            n_cells = int(grp["shape"][1])
            result["nber_rows"] = n_genes
            result["nber_cols"] = n_cells

            cell_ids = H510xHandler._decode_list(grp["barcodes"][:])
            cell_ids = (cell_ids + [f"Cell_{i+1}" for i in range(len(cell_ids), n_cells)])[:n_cells]
            gene_ids, gene_symbols = H510xHandler._read_feature_ids_and_names(grp, n_genes)

            # Map genes by their IDs (unique, unambiguous), like the MEX path. Symbols are only a fallback query for IDs
            # the DB does not know (e.g. custom references), and are kept as /row_attrs/gene_name below.
            queries = list(gene_ids)
            if gene_symbols is not None:
                for i, (gid, sym) in enumerate(zip(gene_ids, gene_symbols)):
                    if gene_db.parse_gene(gid, i).biotype == "__unknown" and sym.strip():
                        queries[i] = sym

            parsed_genes, _ = loom.write_names_and_gene_db(cell_ids=cell_ids, original_gene_names=gene_ids, gene_db=gene_db, gene_db_queries=queries, output_dir=out_dir, result=result, n_cells=n_cells, n_genes=n_genes, organism_info=getattr(loom, "organism_info", None))
            if gene_symbols is not None and "/row_attrs/gene_name" not in {m.name for m in result["metadata"]}:
                result["metadata"].append(loom.write_metadata(gene_symbols, "/row_attrs/gene_name", n_cells=n_cells, n_genes=n_genes, imported=1, is_categorical=False))

            #stats = loom.write_expression_from_h510x(grp=grp, n_cells=n_cells, n_genes=n_genes, gene_metadata=parsed_genes, dest_path="/matrix")
            block_reader = H510xHandler._create_10x_block_reader(grp=grp, n_cells=n_cells, n_genes=n_genes)
            stats = loom.write_expression_matrix(get_block=block_reader, n_cells=n_cells, n_genes=n_genes, gene_metadata=parsed_genes, dest_path="/matrix")

            # Transfer extra 10x feature-level annotations into /row_attrs/*
            existing_paths = ({m.name for m in result["metadata"]} | LoomFile._reserved_paths())

            H510xHandler._transfer_10x_feature_extras(grp, loom, result, n_genes, n_cells, existing_paths)

        return stats

def _rmat_to_np(rmat, dtype=DEFAULT_NP_DTYPE):
    """Convert a raw rpy2 numeric matrix/vector to a numpy array, independent of any
    globally-active converter. rpy2 >= 3.6 does not enable numpy conversion by default
    (and pandas2ri.activate() now raises), so np.array(rmatrix) can silently lose the
    2-D shape; convert explicitly through a local numpy2ri context instead. Pass the raw
    rpy2 object (call the R function OUTSIDE this helper so it is not pre-converted)."""
    with localconverter(ro.default_converter + numpy2ri.converter) as cv:
        return np.asarray(cv.rpy2py(rmat), dtype=dtype)

class RdsHandler:
    @staticmethod
    def _detect_object_class(obj):
        """Detect the class of the R object."""
        try:
            r = ro.r
            obj_class = r['class'](obj)[0]
            return str(obj_class)
        except Exception as e:
            ErrorJSON(f"Failed to detect RDS object class: {e}")
    
    @staticmethod
    def _extract_seurat_data(obj, args):
        """Extract matrix, genes, and cells from Seurat object."""
        try:
            r = ro.r
            Seurat = importr('Seurat')
            
            # Get assay list
            seurat_assays = [str(a) for a in r["Assays"](obj)]
            
            # Determine which assay to use
            if args.sel:
                if args.sel not in seurat_assays:
                    ErrorJSON(f"Specified assay '{args.sel}' not found in Seurat object. Available assays: {seurat_assays}")
                assay_name = args.sel
            else:
                if len(seurat_assays) == 0:
                    ErrorJSON("No assays found in Seurat object")
                elif len(seurat_assays) > 1:
                    ErrorJSON(f"Multiple assays found: {seurat_assays}. Use --sel to specify which assay to use.")
                assay_name = seurat_assays[0]
            
            # Check that a "counts" matrix is retrievable. Seurat v5 exposes it as a
            # "counts" *layer* (GetAssayData(..., layer=)); Seurat v4 as a "counts"
            # *slot* (GetAssayData(..., slot=)). Try v5 first, fall back to v4 so the
            # same script handles objects (and installs) of either major version.
            _counts_ok = r('''
                function(obj, assay) {
                    d <- tryCatch(
                        GetAssayData(obj, assay = assay, layer = "counts"),
                        error = function(e) tryCatch(
                            GetAssayData(obj, assay = assay, slot = "counts"),
                            error = function(e2) NULL
                        )
                    )
                    if (is.null(d) || length(dim(d)) != 2 || (nrow(d) == 0 && ncol(d) == 0)) "MISSING" else "OK"
                }
            ''')
            if str(list(_counts_ok(obj, assay_name))[0]) == "MISSING":
                ErrorJSON(f"Assay '{assay_name}' does not contain retrievable 'counts' data (checked both the Seurat v5 'counts' layer and the v4 'counts' slot).")
            
            # Dimensions and names of the *selected* assay's counts matrix. nrow()/rownames() on the
            # Seurat object itself describe the default assay, which may not be assay_name.
            _counts_dimnames = r('''
                function(obj, assay) {
                    d <- tryCatch(
                        GetAssayData(obj, assay = assay, layer = "counts"),
                        error = function(e) GetAssayData(obj, assay = assay, slot = "counts")
                    )
                    list(as.integer(nrow(d)), as.integer(ncol(d)), as.character(rownames(d)), as.character(colnames(d)))
                }
            ''')
            _dimnames = _counts_dimnames(obj, assay_name)
            n_genes = int(_dimnames[0][0])
            n_cells = int(_dimnames[1][0])
            gene_names = list(_dimnames[2])
            cell_ids = list(_dimnames[3])
            
            # Block reader (returns genes×cells). Seurat v5 layer= / v4 slot= are both
            # handled by the tryCatch fallback, so this works for either version.
            _get_counts_block = r('''
                function(obj, assay, start_col, end_col) {
                    mat <- tryCatch(
                        GetAssayData(obj, assay = assay, layer = "counts"),
                        error = function(e) GetAssayData(obj, assay = assay, slot = "counts")
                    )
                    block <- mat[, start_col:end_col, drop = FALSE]
                    as.matrix(t(block))
                }
            ''')
            def get_block(start, end):
                # R uses 1-based, inclusive column indexing
                block_r = _get_counts_block(obj, assay_name, start + 1, end)
                return _rmat_to_np(block_r)
            
            return gene_names, cell_ids, n_genes, n_cells, get_block, assay_name
            
        except Exception as e:
            ErrorJSON(f"Failed to extract Seurat data: {e}")
    
    @staticmethod
    def _extract_dataframe_data(obj):
        """Extract matrix, genes, and cells from data.frame object."""
        try:
            # Convert R data.frame to pandas via an explicit conversion context.
            # rpy2 >= 3.6 removed pandas2ri.activate(); this works on old and new rpy2.
            _cv = ro.default_converter + pandas2ri.converter
            with localconverter(_cv):
                df = _cv.rpy2py(obj)
            
            n_genes = len(df)
            n_cells = len(df.columns)
            
            # Get gene and cell names
            if hasattr(df, 'index') and len(df.index) > 0:
                gene_names = df.index.tolist()
            else:
                gene_names = [f"Gene_{i+1}" for i in range(n_genes)]
            
            cell_ids = df.columns.tolist()
            
            # Convert to numpy for numerical processing
            try:
                matrix_data = df.to_numpy(dtype=np.float64)
            except Exception as e:
                ErrorJSON(f"data.frame contains non-numeric values and cannot be converted to expression matrix: {e}")
            
            # Create block reader function for data.frame
            def get_block(start, end):
                return matrix_data[:, start:end].T.astype(DEFAULT_NP_DTYPE)
            
            return gene_names, cell_ids, n_genes, n_cells, get_block, "data_frame"
            
        except Exception as e:
            ErrorJSON(f"Failed to extract data.frame data: {e}")
    
    @staticmethod
    def _transfer_seurat_metadata(obj, assay_name, loom, result, n_cells, n_genes, existing_paths):
        """Transfer metadata from Seurat object to Loom."""
        try:           
            r = ro.r
            
            # Transfer cell metadata (meta.data).
            # rpy2's in-memory data.frame/vector conversion is fragile across versions:
            # a single non-atomic column (list-column, AsIs/S4, matrix-column) makes the
            # whole conversion raise "Can't implicitly convert non-string objects to
            # strings" and lose everything. Instead we let R coerce every column to a
            # writable atomic form, dump the frame to a temporary TSV, and read it back
            # with pandas — which handles dtypes and NA natively and never touches rpy2's
            # converter. meta.data is a plain data.frame in both Seurat v4 and v5, so this
            # is version-agnostic.
            try:
                _tmp_fd, _tmp_path = tempfile.mkstemp(suffix=".tsv", prefix="seurat_meta_")
                os.close(_tmp_fd)
                try:
                    _dump_meta = r('''
                        function(obj, path) {
                            df <- obj@meta.data
                            if (ncol(df) == 0) { file.create(path); return(invisible(NULL)) }
                            df[] <- lapply(df, function(v) {
                                if (is.factor(v)) return(as.character(v))
                                if (is.atomic(v) && is.null(dim(v))) return(v)
                                # list-column / S4 / matrix / nested column: stringify per row
                                n <- nrow(df)
                                vapply(seq_len(n), function(i) {
                                    x <- tryCatch(v[[i]], error = function(e) tryCatch(v[i], error = function(e2) NA))
                                    if (is.null(x) || length(x) == 0) NA_character_
                                    else paste(as.character(x), collapse = ";")
                                }, character(1))
                            })
                            write.table(df, path, sep = "\t", quote = TRUE,
                                        row.names = FALSE, col.names = TRUE, na = "NA")
                            invisible(NULL)
                        }
                    ''')
                    _dump_meta(obj, _tmp_path)
                    # Column types straight from R (is.numeric), so integer-like factors
                    # (e.g. cluster IDs) are not silently re-inferred as numbers by pandas.
                    _numeric_cols = set(str(c) for c in r('''
                        function(obj) {
                            df <- obj@meta.data
                            names(df)[vapply(df, function(v) is.numeric(v) && is.null(dim(v)), logical(1))]
                        }
                    ''')(obj))
                    if os.path.getsize(_tmp_path) > 0:
                        # Read everything as text so R factors/characters stay categorical,
                        # then convert only the R-numeric columns back to numbers.
                        meta_df = pd.read_csv(_tmp_path, sep="\t", dtype=str, na_values=["NA"], keep_default_na=True)
                        for _c in meta_df.columns:
                            if _c in _numeric_cols:
                                meta_df[_c] = pd.to_numeric(meta_df[_c], errors="coerce")
                    else:
                        meta_df = pd.DataFrame()
                finally:
                    try:
                        os.remove(_tmp_path)
                    except OSError:
                        pass

                for col in meta_df.columns:
                    loom_path = f"/col_attrs/{col}"
                    
                    if loom_path in existing_paths:
                        result.setdefault("warnings", []).append(f"Skipping Seurat meta.data column '{col}': path already exists.")
                        continue
                    
                    # Handle NA values properly to avoid sentinel values like -2147483648
                    series = meta_df[col]
                    
                    # R's integer NA sentinel value
                    R_INT_NA = -2147483648
                    
                    # Check for R's integer NA sentinel first
                    if pd.api.types.is_integer_dtype(series):
                        has_r_na = (series == R_INT_NA).any()
                        if has_r_na:
                            # Replace R's NA sentinel with actual NA
                            series = series.replace(R_INT_NA, pd.NA)
                    
                    # Now handle pandas NA values
                    if series.isna().all():
                        values = np.array(["nan"] * len(series), dtype=object)
                    elif pd.api.types.is_numeric_dtype(series):
                        # Numeric column: keep it numeric, NA stays as float NaN so
                        # _coerce_for_h5 writes a NUMERIC dataset. Mixing numbers with a
                        # "nan" string would make an object array that h5py rejects for a
                        # string dataset ("Can't implicitly convert non-string objects to
                        # strings"), which is what truncated the transfer before.
                        values = series.astype("float64").to_numpy()
                    elif series.isna().any():
                        values = series.fillna("nan").to_numpy()
                    else:
                        values = series.to_numpy()
                    
                    # Dimension check
                    if len(values) != n_cells:
                        result.setdefault("warnings", []).append(f"Skipping Seurat meta.data column '{col}': length mismatch (expected {n_cells}, found {len(values)}).")
                        continue
                    
                    # Isolate per-column write failures: one unwritable column must not
                    # abort the rest. Drop any half-created dataset and record a warning.
                    try:
                        meta = loom.write_metadata(values, loom_path, n_cells=n_cells, n_genes=n_genes, imported=1)
                        result["metadata"].append(meta)
                        existing_paths.add(loom_path)
                    except Exception as _we:
                        if loom_path in loom.handle:
                            del loom.handle[loom_path]
                        result.setdefault("warnings", []).append(f"Skipping Seurat meta.data column '{col}': could not write ({_we}).")
                    
            except Exception as e:
                result.setdefault("warnings", []).append(f"Could not transfer Seurat meta.data: {str(e)}")
            
            # Transfer dimensional reductions (PCA, UMAP, tSNE, etc.)
            try:
                reductions = list(r['Reductions'](obj))
                # Reduction names come from the uploaded file: pass them as R arguments, never paste them into R source
                _get_embeddings = r('function(obj, reduction) Embeddings(obj, reduction = reduction)')

                for reduction_name in reductions:
                    try:
                        # Get embedding coordinates
                        embedding_r = _get_embeddings(obj, reduction_name)
                        embedding = _rmat_to_np(embedding_r)
                        
                        # Check dimensions
                        if embedding.shape[0] != n_cells:
                            result.setdefault("warnings", []).append(f"Skipping reduction '{reduction_name}': dimension mismatch (expected {n_cells} cells, found {embedding.shape[0]}).")
                            continue
                        
                        loom_path = f"/col_attrs/{reduction_name}"
                        
                        if loom_path in existing_paths:
                            result.setdefault("warnings", []).append(f"Skipping reduction '{reduction_name}': path already exists.")
                            continue
                        
                        meta = loom.write_metadata(embedding, loom_path, n_cells=n_cells, n_genes=n_genes, imported=1)
                        result["metadata"].append(meta)
                        existing_paths.add(loom_path)
                        
                    except Exception as e:
                        result.setdefault("warnings", []).append(f"Could not transfer reduction '{reduction_name}': {str(e)}")
                        
            except Exception as e:
                result.setdefault("warnings", []).append(f"Could not access Seurat reductions: {str(e)}")
            
            # Transfer additional layers (if any besides "counts")
            try:
                # v5 exposes named layers via Layers(); v4 Assay objects instead have
                # data / scale.data slots. List whichever applies, and define reusable
                # helpers that read a layer by name via layer= (v5) or slot= (v4).
                _list_layers = r('''
                    function(obj, assay) {
                        a <- obj[[assay]]
                        ly <- tryCatch(Layers(a), error = function(e) NULL)   # Seurat v5
                        if (!is.null(ly)) return(ly)
                        out <- character(0)                                    # Seurat v4
                        for (s in c("data", "scale.data")) {
                            m <- tryCatch(methods::slot(a, s), error = function(e) NULL)
                            if (!is.null(m) && length(dim(m)) == 2 && nrow(m) > 0 && ncol(m) > 0) out <- c(out, s)
                        }
                        out
                    }
                ''')
                _layer_dims = r('''
                    function(obj, assay, lyr) {
                        m <- tryCatch(
                            GetAssayData(obj, assay = assay, layer = lyr),
                            error = function(e) GetAssayData(obj, assay = assay, slot = lyr)
                        )
                        c(nrow(m), ncol(m))
                    }
                ''')
                _get_layer_block_r = r('''
                    function(obj, assay, lyr, start_col, end_col) {
                        mat <- tryCatch(
                            GetAssayData(obj, assay = assay, layer = lyr),
                            error = function(e) GetAssayData(obj, assay = assay, slot = lyr)
                        )
                        block <- mat[, start_col:end_col, drop = FALSE]
                        as.matrix(t(block))
                    }
                ''')
                layers = [str(x) for x in list(_list_layers(obj, assay_name))]
                
                for layer_name in layers:
                    if layer_name == "counts":
                        continue  # Skip counts as it's already the main matrix
                    
                    try:
                        # Get layer dimensions first (v5 layer= / v4 slot= via helper)
                        _dims = list(_layer_dims(obj, assay_name, layer_name))
                        layer_nrow = int(_dims[0])
                        layer_ncol = int(_dims[1])
                        
                        if layer_nrow != n_genes or layer_ncol != n_cells:
                            result.setdefault("warnings", []).append(f"Skipping layer '{layer_name}': dimension mismatch (expected {n_genes}x{n_cells}, found {layer_nrow}x{layer_ncol}).")
                            continue
                        
                        dest_path = f"/layers/{layer_name}"
                        
                        if dest_path in existing_paths:
                            result.setdefault("warnings", []).append(f"Skipping layer '{layer_name}': path already exists.")
                            continue
                        
                        # Create block reader for this layer (v5 layer= / v4 slot=)
                        def get_layer_block(start, end, ln=layer_name, an=assay_name):
                            block_r = _get_layer_block_r(obj, an, ln, start + 1, end)
                            return _rmat_to_np(block_r)
                        
                        # Write layer
                        layer_stats = loom.write_expression_matrix(get_block=get_layer_block, n_cells=n_cells, n_genes=n_genes, gene_metadata=None, dest_path=dest_path)
                        
                        # Register metadata
                        meta = Metadata(name=dest_path, on="EXPRESSION_MATRIX", type="NUMERIC", nber_rows=n_genes, nber_cols=n_cells, dataset_size=loom.get_dataset_size(dest_path), nber_zeros=layer_stats["total_zeros"], is_count_table=layer_stats["is_count_table"], imported=1)
                        result["metadata"].append(meta)
                        existing_paths.add(dest_path)
                        
                    except Exception as e:
                        result.setdefault("warnings", []).append(f"Could not transfer layer '{layer_name}': {str(e)}")
                        
            except Exception as e:
                result.setdefault("warnings", []).append(f"Could not access Seurat layers: {str(e)}")
                
        except Exception as e:
            result.setdefault("warnings", []).append(f"Error during Seurat metadata transfer: {str(e)}")
    
    @staticmethod
    def parse(args, file_path: str, out_dir: Path, gene_db: MapGene, loom, result):       
        # Initialize R and load RDS file
        r = ro.r
        base = importr('base')
        obj = base.readRDS(file_path)
        
        # Detect object class
        obj_class = RdsHandler._detect_object_class(obj)
        result["input_group"] = obj_class
        
        # Extract data based on object type
        if obj_class == "Seurat":
            gene_names, cell_ids, n_genes, n_cells, get_block, group_name = RdsHandler._extract_seurat_data(obj, args)
        elif obj_class == "data.frame":
            gene_names, cell_ids, n_genes, n_cells, get_block, group_name = RdsHandler._extract_dataframe_data(obj)
        else:
            ErrorJSON(f"Unsupported RDS object type: {obj_class}. Only 'Seurat' and 'data.frame' are supported.")
        
        # Update result with dimensions
        result["nber_rows"] = n_genes
        result["nber_cols"] = n_cells
        if obj_class == "Seurat":
            result["input_group"] = f"Seurat/{group_name}"
        else:
            result["input_group"] = group_name
        
        # Write gene and cell names + gene database info
        parsed_genes, _ = loom.write_names_and_gene_db(cell_ids=cell_ids, original_gene_names=gene_names, gene_db=gene_db, output_dir=out_dir, result=result, n_cells=n_cells, n_genes=n_genes, organism_info=getattr(loom, "organism_info", None))
        
        # Write main expression matrix
        stats = loom.write_expression_matrix(get_block=get_block, n_cells=n_cells, n_genes=n_genes, gene_metadata=parsed_genes, dest_path="/matrix")
        
        # Transfer metadata
        existing_paths = ({m.name for m in result["metadata"]} | LoomFile._reserved_paths())
        
        if obj_class == "Seurat":
            RdsHandler._transfer_seurat_metadata(obj, group_name, loom, result, n_cells, n_genes, existing_paths)
            # scFAIR: reconstruct the analysis pipeline from the Seurat command
            # log (@commands) and store it as the /attrs/analysis_pipeline JSON
            # string (analysis_json schema). This is Seurat-only.
            RdsHandler._transfer_seurat_pipeline(obj, loom, result, n_cells, n_genes, existing_paths)
        
        return stats

    # Maps a Seurat command's method name (the part before the first '.' in the
    # command name, e.g. "NormalizeData" from "NormalizeData.RNA") to an scFAIR
    # analysis_json step_category. Unmapped methods fall back to "Other".
    _SEURAT_METHOD_CATEGORY = {
        "Read10X": "Parsing",
        "CreateSeuratObject": "Parsing",
        "NormalizeData": "Normalization",
        "SCTransform": "Normalization",
        "ScaleData": "Scaling",
        "FindVariableFeatures": "Feature Selection",
        "RunPCA": "Dimensionality Reduction",
        "RunICA": "Dimensionality Reduction",
        "RunLSI": "Dimensionality Reduction",
        "JackStraw": "Dimensionality Evaluation",
        "ScoreJackStraw": "Dimensionality Evaluation",
        "RunUMAP": "Embedding",
        "RunTSNE": "Embedding",
        "FindNeighbors": "Clustering",
        "FindClusters": "Clustering",
        "FindMarkers": "Marker Gene Detection",
        "FindAllMarkers": "Marker Gene Detection",
        "FindConservedMarkers": "Marker Gene Detection",
        "CellCycleScoring": "Cell Cycle Scoring",
        "IntegrateLayers": "Integration",
        "IntegrateData": "Integration",
        "FindIntegrationAnchors": "Integration",
        "FindTransferAnchors": "Integration",
        "TransferData": "Cell Type Annotation",
        "HarmonyIntegration": "Batch Correction",
        "RunHarmony": "Batch Correction",
        "subset": "Subsetting",
        "RunCCA": "Integration",
    }

    @staticmethod
    def _seurat_param_type(value):
        """Map a Python value to an scFAIR parameters[*].type string."""
        if isinstance(value, bool):
            return "boolean"
        if isinstance(value, int):
            return "integer"
        if isinstance(value, float):
            return "float"
        if isinstance(value, (list, tuple)):
            return "array"
        return "string"

    @staticmethod
    def _seurat_commands_to_scfair(commands: list, *, seurat_version=None, r_version=None) -> dict:
        """
        Build an scFAIR v7.1.0 analysis_json document from a list of Seurat
        command dicts (one per @commands entry, in chronological order).

        Each command dict has keys:
          name        -> str   (e.g. "NormalizeData.RNA")        [SeuratCommand@name]
          call_string -> str   (the verbatim call)               [SeuratCommand@call.string]
          time_stamp  -> str   (ISO 8601, or None)               [SeuratCommand@time.stamp]
          assay_used  -> str   (e.g. "RNA", or None)             [SeuratCommand@assay.used]
          params      -> dict  ({param_name: value, ...})        [SeuratCommand@params]

        Returns the top-level pipeline object (a Python dict) ready to be JSON-encoded.
        This is pure Python so it can be unit-tested without R.
        """
        steps = []
        for cmd in commands:
            name = cmd.get("name") or ""
            # The Seurat method name is the token before the first '.'
            # ("NormalizeData.RNA" -> "NormalizeData"). Fall back to the full name.
            method = name.split(".", 1)[0] if name else None
            call_string = cmd.get("call_string")
            assay_used = cmd.get("assay_used")
            params_dict = cmd.get("params") or {}

            parameters = []
            for p_name, p_val in params_dict.items():
                parameters.append({
                    "name": p_name,
                    "value": p_val,
                    "type": RdsHandler._seurat_param_type(p_val),
                })

            step = {
                "step_label": name or (method or "Unknown"),
                "step_category": RdsHandler._SEURAT_METHOD_CATEGORY.get(method, "Other"),
                "method": f"Seurat::{method}" if method else "Seurat",
                # The Seurat command log records the call string, not a shell
                # command; it is still the most faithful "command" we have.
                "command": call_string if call_string else None,
                "software_version": seurat_version,
                "programming_language": "R",
                "programming_language_version": r_version,
                "parameters": parameters if parameters else None,
                "execution_timestamp": cmd.get("time_stamp"),
            }
            if assay_used:
                step["assay_used"] = assay_used
            steps.append(step)

        pipeline = {
            "schema_version": SCFAIR_ANALYSIS_SCHEMA_VERSION,
            "pipeline_name": "Seurat",
            "pipeline_version": seurat_version,
            "pipeline_description": "Analysis pipeline reconstructed from the Seurat object command log (@commands).",
            "pipeline_url": "https://satijalab.org/seurat/",
            "steps": steps,
        }
        return pipeline

    @staticmethod
    def _extract_seurat_commands(obj):
        """
        Pull the Seurat @commands log into a list of plain Python dicts, in order.
        Returns (commands_list, seurat_version, r_version). commands_list is [] if
        the object has no command log. All R access is isolated here so the
        conversion logic (_seurat_commands_to_scfair) stays testable without R.
        """
        r = ro.r

        # Names of the commands, in stored (chronological) order.
        names_r = r('''function(obj) {
            if (.hasSlot(obj, "commands")) names(obj@commands) else character(0)
        }''')(obj)
        cmd_names = [str(x) for x in names_r] if names_r is not ro.NULL else []
        if not cmd_names:
            return [], None, None

        # Seurat + R versions (best-effort).
        seurat_version = None
        r_version = None
        try:
            seurat_version = str(r('as.character(utils::packageVersion("Seurat"))')[0])
        except Exception:
            try:
                seurat_version = str(r('as.character(utils::packageVersion("SeuratObject"))')[0])
            except Exception:
                seurat_version = None
        try:
            r_version = str(r('paste(R.version$major, R.version$minor, sep=".")')[0])
        except Exception:
            r_version = None

        # Ensure jsonlite is loaded so the jsonlite::toJSON() call inside the R
        # helper below resolves (params can be nested/typed; jsonlite handles the
        # conversion cleanly).
        try:
            importr('jsonlite')
        except Exception:
            pass

        get_slot = r('''function(obj, cmd, slot) {
            cobj <- obj@commands[[cmd]]
            if (!.hasSlot(cobj, slot)) return(NA_character_)
            v <- slot(cobj, slot)
            if (is.null(v) || length(v) == 0) return(NA_character_)
            if (slot == "time.stamp") return(format(v, "%Y-%m-%dT%H:%M:%SZ", tz="UTC"))
            # call.string (and others) may be a multi-element character vector when
            # R deparses a long call across lines; collapse to a single string.
            paste(as.character(v), collapse = " ")
        }''')
        get_params_json = r('''function(obj, cmd) {
            cobj <- obj@commands[[cmd]]
            if (!.hasSlot(cobj, "params")) return("{}")
            p <- slot(cobj, "params")
            if (is.null(p) || length(p) == 0) return("{}")
            jsonlite::toJSON(p, auto_unbox = TRUE, null = "null", na = "null")
        }''')

        def _scalar(v):
            if v is ro.NULL:
                return None
            try:
                s = str(v[0])
            except Exception:
                s = str(v)
            if s in ("NA", "NA_character_", "NaN", ""):
                return None
            return s

        commands = []
        for cname in cmd_names:
            name = _scalar(get_slot(obj, cname, "name")) or cname
            call_string = _scalar(get_slot(obj, cname, "call.string"))
            time_stamp = _scalar(get_slot(obj, cname, "time.stamp"))
            assay_used = _scalar(get_slot(obj, cname, "assay.used"))
            params = {}
            try:
                params_json = str(get_params_json(obj, cname)[0])
                parsed = json.loads(params_json) if params_json else {}
                if isinstance(parsed, dict):
                    params = parsed
            except Exception:
                params = {}
            commands.append({
                "name": name,
                "call_string": call_string,
                "time_stamp": time_stamp,
                "assay_used": assay_used,
                "params": params,
            })

        return commands, seurat_version, r_version

    @staticmethod
    def _transfer_seurat_pipeline(obj, loom, result, n_cells, n_genes, existing_paths):
        """
        Reconstruct the analysis pipeline from a Seurat object's @commands log and,
        if non-empty, write it to /attrs/analysis_pipeline as a UTF-8 JSON string
        following the scFAIR v7.1.0 analysis_json schema. Seurat-only.

        @commands is a named list of SeuratCommand objects (in chronological
        order), each with slots: name, time.stamp, assay.used, call.string, params.
        """
        loom_path = "/attrs/analysis_pipeline"
        if loom_path in existing_paths:
            return
        try:
            commands, seurat_version, r_version = RdsHandler._extract_seurat_commands(obj)
            if not commands:
                return  # No command log: nothing to write, no warning.

            pipeline = RdsHandler._seurat_commands_to_scfair(
                commands, seurat_version=seurat_version, r_version=r_version)
            if not pipeline.get("steps"):
                return

            json_str = json.dumps(pipeline, ensure_ascii=False)
            meta = loom.write_metadata(json_str, loom_path, n_cells=n_cells, n_genes=n_genes, imported=1)
            result["metadata"].append(meta)
            existing_paths.add(loom_path)
        except Exception as e:
            result.setdefault("warnings", []).append(
                f"Could not extract analysis pipeline from Seurat @commands: {str(e)}.")

class MexHandler:
    """
    Handler for Matrix Market (MEX) format files.
    Expects either:
    - A single matrix.mtx file, OR
    - A triplet: matrix.mtx + barcodes.tsv + (features.tsv | genes.tsv)
    """
    @staticmethod
    def _discover_mex_files(matrix_path: str) -> tuple[str, str | None, str | None]:
        """
        Discover the MEX triplet files (matrix, barcodes, features).
        """       
        matrix_dir = Path(matrix_path).parent
        
        # Find barcodes file
        barcode_candidates = ['barcodes.tsv', 'barcodes.csv']
        barcodes_path = None
        for name in barcode_candidates:
            candidate = matrix_dir / name
            if candidate.exists():
                barcodes_path = str(candidate)
                break
                        
        # Find features/genes file
        feature_candidates = ['features.tsv', 'genes.tsv', 'features.csv', 'genes.csv', 'gene_names.csv', 'features.csv']
        features_path = None
        for name in feature_candidates:
            candidate = matrix_dir / name
            if candidate.exists():
                features_path = str(candidate)
                break
        
        return matrix_path, barcodes_path, features_path

    @staticmethod
    def _read_barcodes(file_path: str, n_cells: int | None = None) -> list[str]:
        """
        Read cell barcodes from barcodes file.
        Supports TSV (one barcode per line) and CSV (with optional headers).
        """
        import csv

        try:
            if file_path.endswith('.tsv'):
                with open(file_path, 'r') as f:
                    lines = [line.strip() for line in f if line.strip()]

                    # Header detection (same rule as preparse): the line count vs the matrix decides when it can,
                    # otherwise a first line with a comma or more than 2 tabs is a header. A header-less
                    # 2-column barcodes.tsv (barcode<TAB>sample) must not lose its first barcode.
                    if n_cells is not None and len(lines) in (n_cells, n_cells + 1):
                        has_header = len(lines) == n_cells + 1
                    else:
                        has_header = bool(lines) and (',' in lines[0] or lines[0].count('\t') > 2)
                    start_idx = 1 if has_header else 0

                    # Extract first tab-delimited field from each line
                    return [line.split('\t')[0].strip('"') for line in lines[start_idx:]]
                    
            elif file_path.endswith('.csv'):
                with open(file_path, 'r') as f:
                    reader = csv.DictReader(f)
                    # Use 'barcode' column if it exists, otherwise use first column
                    return [row.get('barcode', list(row.values())[0]) for row in reader]
            else:
                ErrorJSON(f"Unsupported barcode file format: {file_path}")
                
        except Exception as e:
            ErrorJSON(f"Failed to read barcodes file {file_path}: {str(e)}")
    
    @staticmethod
    def _read_features(file_path: str) -> tuple[list[str], list[str]]:
        """
        Read gene/feature information from features file.
        Returns: (gene_ids, gene_names)
        
        Supports:
        - features.tsv/genes.tsv: tab-separated (gene_id, gene_name, [feature_type])
        - gene_names*.csv: one gene per line, no header
        """
        
        try:
            with open(file_path, 'r') as f:
                if file_path.endswith('.tsv'):
                    lines = [line.strip().split('\t') for line in f if line.strip()]
                    gene_ids = [parts[0] for parts in lines if parts]
                    gene_names = [parts[1] if len(parts) >= 2 else parts[0] for parts in lines if parts]
                    return gene_ids, gene_names
                elif file_path.endswith('.csv'):
                    genes = [line.strip() for line in f if line.strip()]
                    return genes, genes
                else:
                    ErrorJSON(f"Unsupported features file format: {file_path}")
                    
        except Exception as e:
            ErrorJSON(f"Failed to read features file {file_path}: {str(e)}")
    
    @staticmethod
    def _parse_mtx_header(matrix_path: str) -> tuple[int, int, int, bool]:
        """
        Parse MTX header to get dimensions and format.
        Returns: (n_genes, n_cells, nnz, is_pattern)
        """
        is_pattern = False
        n_genes = n_cells = nnz = -1
        
        try:
            with open(matrix_path, 'r') as f:
                # Read first line (format specification)
                first_line = f.readline().strip()
                if not first_line.startswith('%%MatrixMarket'):
                    ErrorJSON(f"Invalid MTX file: missing MatrixMarket header in {matrix_path}")
                
                # Check if it's a pattern matrix (binary)
                if 'pattern' in first_line.lower():
                    is_pattern = True
                
                # Skip comment lines
                for line in f:
                    if line.startswith('%'):
                        continue
                    # Parse dimension line
                    parts = line.strip().split()
                    if len(parts) != 3:
                        ErrorJSON(f"Invalid MTX dimension line in {matrix_path}: expected 3 values, got {len(parts)}")
                    n_genes, n_cells, nnz = map(int, parts)
                    break
                else:
                    ErrorJSON(f"MTX file {matrix_path} has no dimension line")
        except Exception as e:
            ErrorJSON(f"Failed to parse MTX header from {matrix_path}: {str(e)}")
        
        return n_genes, n_cells, nnz, is_pattern
    
    @staticmethod
    def _create_mtx_block_reader(matrix_path: str, n_genes: int, n_cells: int, nnz: int, is_pattern: bool):
        """
        Create a block reader for MTX files.
        Returns: get_block(start, end) -> scipy.sparse.csr_matrix (cells x genes)
        
        Strategy: Read entire MTX into memory as COO, convert to CSR, then slice by cells.
        """
        # Read all coordinate data
        rows = np.zeros(nnz, dtype=np.int32)
        cols = np.zeros(nnz, dtype=np.int32)
        data = np.ones(nnz, dtype=DEFAULT_NP_DTYPE) if is_pattern else np.zeros(nnz, dtype=DEFAULT_NP_DTYPE)
        
        try:
            with open(matrix_path, 'r') as f:
                # Skip header and comments
                for line in f:
                    if not line.startswith('%'):
                        break  # We've already read dimension line, skip it
                
                # Read data lines
                idx = 0
                for line in f:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    
                    if is_pattern:
                        if len(parts) != 2:
                            continue
                        row, col = map(int, parts)
                        val = 1.0
                    else:
                        if len(parts) != 3:
                            continue
                        row, col = map(int, parts[:2])
                        val = float(parts[2])
                    
                    if idx >= nnz:
                        break
                    
                    # MTX is 1-indexed, convert to 0-indexed
                    rows[idx] = row - 1
                    cols[idx] = col - 1
                    data[idx] = val
                    idx += 1
        except Exception as e:
            ErrorJSON(f"Failed to read MTX data from {matrix_path}: {str(e)}")

        # Every declared entry must have been read: unfilled slots would silently become (gene 1, cell 1) entries
        if idx != nnz:
            ErrorJSON(f"MTX file {matrix_path} is truncated or malformed: header declares {nnz} entries but {idx} valid data lines were read.")
        if nnz > 0 and (rows.min() < 0 or rows.max() >= n_genes or cols.min() < 0 or cols.max() >= n_cells):
            ErrorJSON(f"MTX file {matrix_path} has entries outside the declared {n_genes} x {n_cells} matrix "
                      f"(rows {int(rows.min()) + 1}..{int(rows.max()) + 1}, columns {int(cols.min()) + 1}..{int(cols.max()) + 1}).")

        # Create COO matrix (genes x cells)
        coo = sp.coo_matrix((data, (rows, cols)), shape=(n_genes, n_cells), dtype=DEFAULT_NP_DTYPE)
        
        # Convert to CSC for efficient column slicing (cells are columns)
        csc = coo.tocsc()
        
        def get_block(start: int, end: int):
            """
            Extract cells from start to end.
            Returns: sparse CSR matrix of shape (cells x genes)
            """
            # Slice columns (cells) from CSC matrix -> still CSC with shape (genes, end-start)
            block_csc = csc[:, start:end]
            # Transpose to (cells x genes) and convert to CSR for efficient row operations
            block_csr = block_csc.T.tocsr()
            return block_csr
        
        return get_block
    
    @staticmethod
    def parse(args, file_path: str, out_dir: Path, gene_db: MapGene, loom: LoomFile, result):
        """
        Parse MEX format files.
        """
        # Discover the triplet files
        matrix_path, barcodes_path, features_path = MexHandler._discover_mex_files(file_path)
        
        if matrix_path is None:
            ErrorJSON("No matrix.mtx file found in input")
        
        result["input_group"] = Path(matrix_path).name
        
        # Parse MTX header
        n_genes, n_cells, nnz, is_pattern = MexHandler._parse_mtx_header(matrix_path)
        result["nber_rows"] = n_genes
        result["nber_cols"] = n_cells
        
        # Read cell barcodes
        if barcodes_path:
            cells = MexHandler._read_barcodes(barcodes_path, n_cells)
            if len(cells) != n_cells:
                ErrorJSON(f"Barcodes file has {len(cells)} entries but matrix has {n_cells} cells.")
        else:
            cells = [f"Cell_{i+1}" for i in range(n_cells)]
        
        # Read gene/feature information
        if features_path:
            gene_ids, gene_names = MexHandler._read_features(features_path)
            if len(gene_ids) != n_genes:
                ErrorJSON(f"Features file has {len(gene_ids)} entries but matrix has {n_genes} genes.")
        else:
            gene_ids = [f"Gene_{i+1}" for i in range(n_genes)]
            gene_names = [f"Gene_{i+1}" for i in range(n_genes)]
        
        # Validate uniqueness of gene IDs (gene names can legitimately be duplicated)
        if len(set(gene_ids)) != len(gene_ids):
            ErrorJSON("Gene IDs are not unique in features file")
        if len(set(cells)) != len(cells):
            ErrorJSON("Cell barcodes are not unique in barcodes file")
        
        # Write gene and cell names + Chr/Biotypes info from DB
        parsed_genes, _ = loom.write_names_and_gene_db(cell_ids=cells, original_gene_names=gene_ids, gene_db=gene_db, gene_db_queries=gene_ids, output_dir=out_dir, result=result, n_cells=n_cells, n_genes=n_genes, organism_info=getattr(loom, "organism_info", None))
        
        # Write expression matrix
        get_block = MexHandler._create_mtx_block_reader(matrix_path, n_genes, n_cells, nnz, is_pattern)
        stats = loom.write_expression_matrix(get_block=get_block, n_cells=n_cells, n_genes=n_genes, gene_metadata=parsed_genes, dest_path="/matrix")
        
        return stats
    
class TextHandler:
    @staticmethod
    def _decode_delim(delim: str) -> str:
        # Match preparse behavior: allow '\t', '\n', etc.
        d = bytes(delim, "utf-8").decode("unicode_escape")
        if len(d) != 1: ErrorJSON(f"Delimiter must be a single character after decoding. Got: {repr(d)}")
        return d

    @staticmethod
    def _normalize_gene_name(raw: str | None) -> str:
        if raw is None: return ""
        s = str(raw).strip()
        if s == "": return ""
        if "|" in s: s = s.split("|", 1)[0].strip()
        return s

    @staticmethod
    def _drop_fully_empty_rows_polars(df):
        """
        Drop rows that are completely empty (all fields are null/empty/whitespace).
        This makes text parsing robust to blank lines anywhere in the file.
        """
        as_str = [pl.col(c).cast(pl.Utf8, strict=False).fill_null("").str.strip_chars() for c in df.columns]
        empty_row = pl.all_horizontal([expr == "" for expr in as_str])
        return df.filter(~empty_row)

    @staticmethod
    def _scan_text_matrix(args, file_path: str) -> tuple[list[str], list[str], list[str], "np.ndarray"]:
        """
        Fast single-read path for RAW_TEXT
        """
        
        delim = TextHandler._decode_delim(args.delim)
        header = (args.header == "true")
        col_mode = args.col  # none|first|last

        if col_mode not in ("none", "first", "last"):
            ErrorJSON(f"Unknown --col value: {col_mode}")

        html_message = html_page_message(file_path)
        if html_message:
            ErrorJSON(html_message)

        # Read everything as strings first (fast and robust). We cast numeric block in one shot.
        header_fields = None
        if header:
            try:
                with open(file_path, "r", encoding="utf-8", errors="strict") as f:
                    first_line = f.readline()
            except UnicodeDecodeError as e:
                ErrorJSON(f"File encoding error at byte {e.start}: {e.reason}. Try saving as UTF-8.")
            except Exception as e:
                ErrorJSON(f"Failed to read header line. {str(e)}")

            if not first_line:
                ErrorJSON("Input text file appears to be empty (no data rows).")

            first_line = first_line.rstrip("\r\n")
            header_fields = first_line.split(delim)

            # Drop trailing empty fields caused by trailing delimiter(s)
            while header_fields and header_fields[-1].strip() == "":
                header_fields.pop()
            
            # Remove quotes
            header_fields = [str(c).strip().strip('"') for c in header_fields]

        try:
            df = pl.read_csv(file_path, separator=delim, has_header=False, skip_rows=1 if header else 0, infer_schema_length=0, ignore_errors=False, try_parse_dates=False, quote_char='"')
        except Exception as e:
            # A delimiter that does not match the file (e.g. the default tab on a comma-separated file with quoted names)
            ErrorJSON(delimiter_hint(file_path, delim) or f"Failed to read text file. {str(e)}")

        df = TextHandler._drop_fully_empty_rows_polars(df)

        # A trailing delimiter on data lines makes polars add a fully-empty last column, while the header's trailing
        # empty fields were dropped above: drop that column too, otherwise every cell label shifts by one and the
        # last cell is all NaN. With a header, only when the header has fewer fields than the data rows.
        while df.width > 1 and (header_fields is None or len(header_fields) < df.width):
            last = df.columns[-1]
            if not df.select(pl.col(last).cast(pl.Utf8, strict=False).fill_null("").str.strip_chars().eq("").all()).item():
                break
            df = df.drop(last)

        if df.height == 0:
            ErrorJSON("Input text file contains no data rows (after removing empty lines).")
        
        if df.width == 0:
            ErrorJSON("Input text file contains no data cols (after removing empty lines).")

        # Header row -> cells
        if header:
            if header_fields is None:
                ErrorJSON("Internal error: missing header_fields.")
            header_cols = header_fields

            if col_mode == "none":
                # Header must be exactly cell names
                cells = [c.strip() if c is not None else "" for c in header_cols]
                cells = [(c if c != "" else f"Cell_{i+1}") for i, c in enumerate(cells)]
                num_df = df
                genes_raw = ["__unknown"] * df.height
                genes_norm = [f"Gene_{i+1}" for i in range(df.height)]
            else:
                if df.width < 2:
                    ErrorJSON(delimiter_hint(file_path, delim) or "Data rows must have at least 2 columns when --col is first/last.")
                n_cells = df.width - 1

                # Accept either:
                #   - header has ONLY cells (len == n_cells), or
                #   - header includes a gene placeholder (len == n_cells+1)
                if len(header_cols) == n_cells:
                    cell_cols = header_cols
                elif len(header_cols) == n_cells + 1:
                    if col_mode == "first":
                        cell_cols = header_cols[1:]
                    else:
                        cell_cols = header_cols[:-1]
                else:
                    ErrorJSON(f"Header length mismatch: expected {n_cells} (cells only) or {n_cells+1} (with gene header), but got {len(header_cols)}. Check --delim/--col.")

                cells = [c.strip() if c is not None else "" for c in cell_cols]
                cells = [(c if c != "" else f"Cell_{i+1}") for i, c in enumerate(cells)]

                if col_mode == "first":
                    gene_series = df.select(df.columns[0]).to_series()
                    num_df = df.select(df.columns[1:])
                else:
                    gene_series = df.select(df.columns[-1]).to_series()
                    num_df = df.select(df.columns[:-1])

                g_raw = gene_series.cast(pl.Utf8).fill_null("").str.strip_chars().to_list()
                genes_raw = [(name if name != "" else f"Gene_{i+1}") for i, name in enumerate(g_raw)]
                genes_norm = []
                for i, raw in enumerate(genes_raw):
                    norm = TextHandler._normalize_gene_name(raw)
                    genes_norm.append(norm if norm != "" else f"Gene_{i+1}")
        else:
            # No header -> generate cell names
            if col_mode == "none":
                n_cells = df.width
                cells = [f"Cell_{i+1}" for i in range(n_cells)]
                num_df = df
                genes_raw = ["__unknown"] * df.height
                genes_norm = [f"Gene_{i+1}" for i in range(df.height)]
            else:
                if df.width < 2:
                    ErrorJSON(delimiter_hint(file_path, delim) or "Data rows must have at least 2 columns when --col is first/last.")
                n_cells = df.width - 1
                cells = [f"Cell_{i+1}" for i in range(n_cells)]

                if col_mode == "first":
                    gene_series = df.select(df.columns[0]).to_series()
                    num_df = df.select(df.columns[1:])
                else:
                    gene_series = df.select(df.columns[-1]).to_series()
                    num_df = df.select(df.columns[:-1])

                g_raw = gene_series.cast(pl.Utf8).fill_null("").str.strip_chars().to_list()
                genes_raw = [(name if name != "" else f"Gene_{i+1}") for i, name in enumerate(g_raw)]
                genes_norm = []
                for i, raw in enumerate(genes_raw):
                    norm = TextHandler._normalize_gene_name(raw)
                    genes_norm.append(norm if norm != "" else f"Gene_{i+1}")

        # Convert numeric block to create_dataset in one vectorized step
        try:
            num_df = num_df.with_columns([pl.all().cast(pl.Float64)])
        except Exception as e:
            ErrorJSON(f"Non-numeric value encountered in matrix values: {str(e)}. Did you set --header/--delim/--col correctly?")

        # Ensure Genes x Cells orientation (polars returns 2D rows x cols already)
        n_genes = num_df.height
        n_cells = num_df.width
        if n_genes == 0:
            ErrorJSON("Parsed numeric matrix has 0 rows (genes).")
        if n_cells == 0:
            ErrorJSON("Parsed numeric matrix has 0 columns (cells).")
        if n_genes != len(genes_raw):
            ErrorJSON(f"Parsed numeric matrix has {n_genes} rows but {len(genes_raw)} gene names.")
        if n_cells != len(cells):
            ErrorJSON(f"Parsed numeric matrix has {n_cells} columns but {len(cells)} cell names.")

        missing_message = TextHandler.missing_values_message(num_df, genes_raw, cells)
        if missing_message:
            ErrorJSON(missing_message)

        return genes_raw, genes_norm, cells, num_df

    @staticmethod
    def missing_values_message(num_df, genes: list[str], cells: list[str]) -> str | None:
        """Message for empty or NaN values in the numeric block of a text matrix, None when every value is a number.

        polars reads an empty field, and the fields missing at the end of a row shorter than the others, as null; a
        "NaN" text becomes NaN. Either reaches /matrix as NaN: the matrix is then not a count table, normalization turns
        every cell holding one into NaN, and HVG, PCA and doublet calling fail with unclear errors. When the only missing
        values are at the end of the last row, the file was cut short (interrupted upload or export).
        """
        nulls = sum(num_df.null_count().row(0))
        nans = sum(v or 0 for v in num_df.select(pl.all().is_nan().sum()).row(0))
        if nulls + nans == 0:
            return None

        def row_name(i: int) -> str:
            name = genes[i] if i < len(genes) else ""
            return name if name and name != "__unknown" else f"row {i + 1}"

        n_rows, n_cols = num_df.height, num_df.width
        last = num_df.row(n_rows - 1)
        trailing = 0
        for v in reversed(last):
            if v is not None:
                break
            trailing += 1
        if nans == 0 and 0 < trailing == nulls:
            return (f"The file looks cut short: its last row ({row_name(n_rows - 1)}) has {n_cols - trailing:,} values "
                    f"where the other rows have {n_cols:,}, and the file holds {n_rows:,} rows. The upload or the "
                    "export of the file was probably interrupted. Upload the complete file again.")

        missing = [pl.col(c).is_null() | pl.col(c).fill_null(0).is_nan() for c in num_df.columns]
        row_mask = num_df.select(pl.any_horizontal(missing)).to_series()
        first_row = int(row_mask.arg_true()[0])
        first_col = next(j for j, v in enumerate(num_df.row(first_row)) if v is None or v != v)
        return (f"The matrix has {nulls + nans:,} empty or NaN values in {int(row_mask.sum()):,} rows (first: row "
                f"{row_name(first_row)}, column {cells[first_col]}). Every value must be a number: fill the empty "
                "values (for example with 0) and upload the file again.")

    @staticmethod
    def parse(args, file_path: str, out_dir: Path, gene_db: MapGene, loom: LoomFile, result):
        result["input_group"] = "text_file"

        # Parse text into RAM
        genes_raw, genes_norm, cells, num_df = TextHandler._scan_text_matrix(args, file_path)
        n_genes = num_df.height
        n_cells = num_df.width
        result["nber_rows"] = n_genes
        result["nber_cols"] = n_cells

        # Validate identifiers (keep in handler)
        if len(set(genes_norm)) != len(genes_norm):
            ErrorJSON("Gene names (normalized) are not unique. Did you set --col correctly?")
        if len(set(cells)) != len(cells):
            ErrorJSON("Cell names are not unique (from header).")

        # Write gene and cell names + Chr/Biotypes infos from DB
        parsed_genes, _ = loom.write_names_and_gene_db(cell_ids=cells, original_gene_names=genes_raw, gene_db=gene_db, gene_db_queries=genes_norm, output_dir=out_dir, result=result, n_cells=n_cells, n_genes=n_genes, organism_info=getattr(loom, "organism_info", None))

        # Write expression using the shared core (cells x genes blocks)
        def get_block(start, end):
            # Polars slice: select columns (cells) from 'start' to 'end'. Then convert ONLY that chunk to numpy
            block = num_df.select(num_df.columns[start:end]).to_numpy()
            return block.T  # Transpose to (Cells x Genes) for LoomFile
        stats = loom.write_expression_matrix(get_block=get_block, n_cells=n_cells, n_genes=n_genes, gene_metadata=parsed_genes, dest_path="/matrix")

        return stats

## Error handling
_OUTPUT_DIR = None

def truncated_h5ad_error_message(exc, file_path=None):
    text = str(exc)
    match = re.search(r"eof = (\d+).*stored_eof = (\d+)", text, re.DOTALL)
    size_bit = ""
    if match:
        size_bit = (
            f" on-disk size is {match.group(1)} bytes, "
            f"HDF5 header expects {match.group(2)} bytes."
        )
    name = f" {file_path}" if file_path else ""
    return (
        f"The H5AD file{name} is incomplete.{size_bit} "
        "The download was interrupted or is still running. "
        "Wait until the download finishes, then reset parsing."
    )

def corrupted_h5ad_error_message(file_path=None, detail=None):
    name = f" {file_path}" if file_path else ""
    extra = f" ({detail})" if detail else ""
    return (
        f"The H5AD file{name} is corrupted{extra}. "
        "HDF5 gzip/B-tree data cannot be read. This happens when a download was "
        "interrupted or two downloads wrote the same file. "
        "Delete the upload and download the file again."
    )

def hdf5_io_error_message(exc, file_path=None):
    text = str(exc).lower()
    if "truncated file" in text:
        return truncated_h5ad_error_message(exc, file_path)
    if "inflate() failed" in text or "wrong b-tree signature" in text:
        return corrupted_h5ad_error_message(file_path, detail=str(exc).strip())
    return None

class ErrorJSON(Exception):
    def __init__(self, message: str, output: str = None):
        # still call Exception init so tracebacks, etc. work if you ever raise()
        super().__init__(message)
        payload = {"displayed_error": message}

        out_path = output
        if out_path is None and _OUTPUT_DIR:
            out_path = os.path.join(_OUTPUT_DIR, "output.json")

        if out_path:
            # write JSON to the given file
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
        else:
            # or print it to stdout
            print(json.dumps(payload, ensure_ascii=False), file=sys.stdout)

        # then immediately exit with an error code
        sys.exit(1)

## LOOM file open with retry (mirrors normalize.v8.py._open_loom_with_retry)
def _open_loom_with_retry(path: str, mode: str, max_wait: int = 14400) -> tuple:
    """Try to open a LOOM/HDF5 file, retrying every second if locked.
    Returns (h5py.File, wait_time_seconds). Mirrors normalize.v8.py._open_loom_with_retry."""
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

## Output Loom file handling
class LoomFile:
    def __init__(self, output_path: str):
        self.loomPath = Path(output_path)
        self.nonfinite_layer_warnings: list[str] = []  # imported layers holding NaN / Inf (see write_expression_matrix)
        # A leftover output.loom from a run that was killed mid-write can keep a stale
        # HDF5/NFS lock on its inode. Opening in "w" must acquire that lock before it can
        # truncate, so it fails even though "w" would overwrite. Unlinking first drops that
        # inode and gives us a fresh, unlocked one; the retry then only has to cover
        # genuinely transient contention (another run still finishing).
        try:
            self.loomPath.unlink(missing_ok=True)
        except OSError:
            pass  # if unlink fails, the retry-open below surfaces the real error
        self.handle, self.open_wait_time = _open_loom_with_retry(str(self.loomPath), "w")
        self.ribo_protein_gene_names: set[str] = set()
        self._ensure_loom_v3_layout()

    def _ensure_loom_v3_layout(self) -> None:
        self.handle.require_group("attrs")
        self.handle.require_group("col_attrs")
        self.handle.require_group("row_attrs")
        self.handle.require_group("layers")
        self.handle.require_group("row_graphs")
        self.handle.require_group("col_graphs")
        self.handle["attrs"].create_dataset("LOOM_SPEC_VERSION", data="3.0.0", dtype=h5py.string_dtype(encoding="utf-8"))

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()
            self.handle = None

    def get_dataset_size(self, path: str) -> int:
        if path in self.handle: return self.handle[path].id.get_storage_size()
        return 0

    @staticmethod
    def is_mito(chr_name: str | None) -> bool:
        if chr_name is None: return False
        s = str(chr_name).strip()
        if not s: return False
        s_up = s.upper()
        if s_up in {"MT", "M", "MITOCHONDRION_GENOME", "DMEL_MITOCHONDRION_GENOME"}: return True
        s_up = s_up.replace("CHROMOSOME", "").replace("CHR", "").replace("_", "").replace("-", "").strip()
        if s_up in {"MT", "M"}: return True
        if "MITO" in s_up: return True
        return False

    def is_ribo(self, gene_name: str | None) -> bool:
        if not self.ribo_protein_gene_names or gene_name is None: return False
        if isinstance(gene_name, (bytes, np.bytes_)): 
            gene_name = gene_name.decode(errors="ignore")
        return str(gene_name).strip().upper() in self.ribo_protein_gene_names

    @staticmethod
    def is_protein_coding(biotype: str | None) -> bool:
        if biotype is None: return False
        s = str(biotype).strip()
        if not s: return False
        s_up = s.upper()
        return (s_up == "PROTEIN_CODING") or s_up.startswith("PROTEIN_CODING")

    def _coerce_for_h5(self, data: Any) -> tuple[np.ndarray, Any]:
        """
        Returns (np_array, dtype_override_or_None).
        Preserves dtypes from source: strings stay strings, numbers stay numbers.
        """
        arr = data if isinstance(data, np.ndarray) else np.array(data)

        # scalar
        if arr.ndim == 0:
            if isinstance(arr.item(), (bytes, str, np.bytes_, np.str_)):
                return np.array(arr.item()).astype(object), h5py.string_dtype("utf-8")
            return arr, None

        # strings or objects -> treat as strings (preserves string metadata from source)
        if arr.dtype.kind in ("U", "S", "O"):
            out = arr.astype(object)
            # Decode bytes if needed
            if arr.dtype.kind in ("S", "O"):
                flat = out.ravel()
                for i, v in enumerate(flat):
                    if isinstance(v, (bytes, np.bytes_)):
                        flat[i] = v.decode(errors="ignore")
            return out, h5py.string_dtype("utf-8")

        # numeric dtypes (int, float, bool, etc.)
        return arr, None

    def write_raw(self, data: Any, path: str, *, compression: bool = True) -> None:
        arr, dtype = self._coerce_for_h5(data)
        if path in self.handle:
            del self.handle[path]
        if arr.ndim == 0:
            self.handle.create_dataset(path, data=arr, dtype=dtype)
        else:
            self.handle.create_dataset(path, data=arr, dtype=dtype, compression=(LOOM_COMPRESSION if compression else None))

    def _orientation_from_path(self, path: str) -> str:
        if path.startswith("/col_attrs/"): return "CELL"
        if path.startswith("/row_attrs/"): return "GENE"
        if path == "/matrix" or path.startswith("/layers/"): return "EXPRESSION_MATRIX"
        if path.startswith("/attrs/"): return "GLOBAL"
        if path.startswith("/row_graphs/"): return "GENE"
        if path.startswith("/col_graphs/"): return "CELL"
        return "GLOBAL"

    def _infer_meta_dims(self, arr: np.ndarray, on: str, *, n_cells: int, n_genes: int) -> tuple[int, int]:
        if arr.ndim == 0: return (1, 1)
        if on == "CELL":
            if arr.ndim == 1: return (1, n_cells)
            r, c = int(arr.shape[0]), int(arr.shape[1])
            if r == n_cells: return (c, n_cells)
            if c == n_cells: return (r, n_cells)
            return (r, n_cells)
        if on == "GENE":
            if arr.ndim == 1: return (n_genes, 1)
            r, c = int(arr.shape[0]), int(arr.shape[1])
            if r == n_genes: return (n_genes, c)
            if c == n_genes: return (n_genes, r)
            return (n_genes, c)
        if on == "EXPRESSION_MATRIX":
            return (n_genes, n_cells)
        if arr.ndim == 1:
            return (int(arr.shape[0]), 1)
        return (int(arr.shape[0]), int(arr.shape[1]))

    def write_metadata(self, data: Any, path: str, *, n_cells: int, n_genes: int, imported: int, is_categorical: bool = None) -> Metadata:
        self.write_raw(data, path)

        on = self._orientation_from_path(path)
        arr = data if isinstance(data, np.ndarray) else np.array(data)
        missing = int(count_missing(arr)) if arr.ndim <= 1 else None

        is_numeric = False
        try:
            is_numeric = np.issubdtype(np.asarray(arr).dtype, np.number)
        except Exception:
            is_numeric = False

        nber_rows, nber_cols = self._infer_meta_dims(arr, on, n_cells=n_cells, n_genes=n_genes)

        m = Metadata(name=path, on=on if on in ("CELL", "GENE", "GLOBAL") else "EXPRESSION_MATRIX", nber_rows=int(nber_rows), nber_cols=int(nber_cols), missing_values=missing, dataset_size=int(self.get_dataset_size(path)), imported=int(imported))

        if on in ("CELL", "GENE", "GLOBAL") and arr.ndim <= 1:
            vals = [v.decode(errors="ignore") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in arr.ravel()]
            counts = Counter(vals)
            m.distinct_values = len(counts)
            m.categories = dict(counts)
            m.finalize_type(is_numeric=is_numeric, is_categorical=is_categorical)
        else:
            m.type = "NUMERIC" if is_numeric else "STRING"

        return m

    @staticmethod
    def repeated_accession_warning(ens_ids: list[str], original_names: list[str], max_listed: int = 5) -> str | None:
        """
        Warning text when several rows map to one Ensembl ID, else None. Accession is not unique by design (R
        make.unique copies such as Flg.1 map to Flg, a symbol and its alias map to one gene), but users should
        know their file has such rows. "__unknown" (genes not found) is left out: the not-found warning covers it.
        """
        rows_by_id: dict[str, list[int]] = {}
        for i, eid in enumerate(ens_ids):
            if eid and eid != "__unknown":
                rows_by_id.setdefault(eid, []).append(i)
        repeated = [(eid, rows) for eid, rows in rows_by_id.items() if len(rows) > 1]
        if not repeated:
            return None
        n_rows = sum(len(rows) for _, rows in repeated)
        examples = []
        for eid, rows in repeated[:max_listed]:
            names = [str(original_names[i]) for i in rows[:3]] + (["..."] if len(rows) > 3 else [])
            examples.append(f"{eid} ({', '.join(names)})")
        more = f", and {len(repeated) - max_listed} more" if len(repeated) > max_listed else ""
        return (f"{len(repeated)} Ensembl ID(s) are each shared by several genes of the file ({n_rows} rows): "
                f"{'; '.join(examples)}{more}. This happens with copies of a gene name made unique by R (Flg.1) or "
                f"with a gene and one of its aliases. The rows are kept as separate genes; an H5AD export adds "
                f"-1, -2 to the repeated IDs.")

    def write_names_and_gene_db(self, *, cell_ids: list[str], original_gene_names: list[str], gene_db: MapGene, output_dir: Path, result: dict, n_cells: int, n_genes: int, gene_db_queries: list[str] | None = None, organism_info: dict | None = None, file_feature_cols: set | None = None, file_uns_keys: set | None = None) -> tuple[list[Gene], set[str]]:

        # Write cell + raw gene names
        result["metadata"].append(self.write_metadata(cell_ids, "/col_attrs/CellID", n_cells=n_cells, n_genes=n_genes, imported=0, is_categorical=False))
        result["metadata"].append(self.write_metadata(original_gene_names, "/row_attrs/Original_Gene", n_cells=n_cells, n_genes=n_genes, imported=0, is_categorical=False))

        # Use normalized gene identifiers for DB lookup when provided
        queries = gene_db_queries if gene_db_queries is not None else original_gene_names
        parsed_genes, not_found_queries = gene_db.parse_genes_list(queries)
        result["nber_not_found_genes"] = int(len(not_found_queries))

        # ---- Gene-detection sanity checks ----------------------------------
        # Three bands, keyed on the percentage of input genes NOT found in the DB:
        #   (a) > HIGH_MISSING_PCT missing  -> probably the wrong organism.
        #   (b) <= FEW_MISSING_PCT missing  -> probably a few mistyped/outdated IDs.
        #   (c) in between                  -> ambiguous; could be the wrong
        #       organism, or an assembly too divergent from the Ensembl one.
        n_total = int(n_genes) if n_genes else len(queries)
        n_missing = int(len(not_found_queries))
        n_detected = max(n_total - n_missing, 0)
        if n_total > 0:
            pct_detected = 100.0 * n_detected / n_total
            pct_missing = 100.0 * n_missing / n_total

            if pct_missing > HIGH_MISSING_PCT:
                # Wrong-organism case: very few genes matched.
                msg = (f"Only {n_detected} gene(s) out of {n_total} ({pct_detected:.1f}%) were found "
                       f"for this organism in our database. This is unusually low; please double-check "
                       f"that the correct organism was selected (--organism).")
                # Try to suggest a better organism from the first few gene IDs.
                # This only runs in this rare branch, and uses indexed lookups.
                db = getattr(self, "db", None)
                if db is not None:
                    try:
                        sample = list(queries)[:10]
                        suggestion = db.suggest_organism_once(
                            sample, exclude_organism_id=getattr(self, "organism_id", None))
                    except Exception:
                        suggestion = None
                    if suggestion and suggestion.get("name"):
                        tax = suggestion.get("tax_id")
                        tax_str = f", NCBITaxon:{tax}" if tax is not None else ""
                        msg += (f" Based on the first {suggestion['n_queried']} gene(s), the data may "
                                f"instead be '{suggestion['name']}' (organism_id={suggestion['organism_id']}"
                                f"{tax_str}; {suggestion['n_matched']} matched on {suggestion['matched_on']}).")
                result.setdefault("warnings", []).append(msg)
            elif n_missing > 0 and pct_missing <= FEW_MISSING_PCT:
                # A-few-stragglers case: high coverage but some misses.
                result.setdefault("warnings", []).append(
                    f"{n_missing} gene(s) out of {n_total} ({pct_missing:.1f}%) were not found in our "
                    f"database. You may want to check that their identifiers are written correctly "
                    f"(see not_found_genes.txt).")
            elif n_missing > 0:
                # Ambiguous middle band.
                result.setdefault("warnings", []).append(
                    f"{n_missing} gene(s) out of {n_total} ({pct_missing:.1f}%) were not found in our "
                    f"database. This is a substantial fraction: the selected organism may be wrong, or "
                    f"the assembly used may be too different from the Ensembl one (see not_found_genes.txt).")
        # --------------------------------------------------------------------

        # Find Original name of queried genes that are not found
        if gene_db_queries is not None:
            not_found_idx = [i for i, g in enumerate(parsed_genes) if g.biotype == "__unknown"]
            not_found_genes = []
            for i in not_found_idx: not_found_genes.append(original_gene_names[i])
        else:
            not_found_genes = list(not_found_queries)
        
        # Write not found genes to file
        nf_path = output_dir / "not_found_genes.txt"
        with open(nf_path, "w", encoding="utf-8") as f_nfg:
            for g in not_found_genes:
                f_nfg.write(f"{g}\n")

        # DB-derived vectors
        ens_ids = [g.ensembl_id for g in parsed_genes]
        gene_names = [g.name for g in parsed_genes]

        repeated_msg = self.repeated_accession_warning(ens_ids, original_gene_names)
        if repeated_msg:
            result.setdefault("warnings", []).append(repeated_msg)

        result["metadata"].append(self.write_metadata(ens_ids, "/row_attrs/Accession", n_cells=n_cells, n_genes=n_genes, imported=0, is_categorical=False))
        result["metadata"].append(self.write_metadata(gene_names, "/row_attrs/Gene", n_cells=n_cells, n_genes=n_genes, imported=0, is_categorical=False))
        result["metadata"].append(self.write_metadata(gene_names, "/row_attrs/Name", n_cells=n_cells, n_genes=n_genes, imported=0, is_categorical=False))

        # scFAIR v7.1.0 gene-level (var) fields. These are derived from the DB and
        # from spike-in detection on the original gene identifiers. Each one is
        # only written if the original file did not already provide an equivalent
        # column (file_feature_cols); otherwise we keep the file's version and warn.
        # Exception: feature_name is always computed for the guessed Ensembl
        # release (display_xref rules); upstream CellXGene feature_name must not win.
        # Note: feature_type is the scFAIR successor of the legacy _Biotypes field
        # (gene biotype, "synthetic" for spike-ins), so _Biotypes is no longer
        # written separately.
        guess = MapGene.guess_ensembl_release(parsed_genes, (organism_info or {}).get("assemblies"))
        ensembl_release = guess.get("ensembl_release")
        if not ensembl_release:
            ensembl_release = (organism_info or {}).get("latest_ensembl_release")

        self.write_scfair_gene_fields(
            parsed_genes=parsed_genes,
            original_gene_names=original_gene_names,
            result=result,
            n_cells=n_cells,
            n_genes=n_genes,
            organism_info=organism_info,
            file_feature_cols=file_feature_cols or set(),
            ensembl_release=ensembl_release,
        )

        # scFAIR v7.1.0 dataset-level (uns) fields, deferring to file values.
        self.write_scfair_global_fields(
            parsed_genes=parsed_genes,
            result=result,
            n_cells=n_cells,
            n_genes=n_genes,
            organism_info=organism_info,
            file_uns_keys=file_uns_keys or set(),
            n_missing=n_missing,
            guess=guess,
        )

        return parsed_genes, set(not_found_genes)

    @classmethod
    def _is_spikein(cls, original_id: str, gene: "Gene") -> bool:
        if original_id and ERCC_PATTERN.match(original_id.strip()):
            return True
        # Also catch the case where the DB-resolved accession is an ERCC id
        if gene and gene.ensembl_id and ERCC_PATTERN.match(str(gene.ensembl_id).strip()):
            return True
        return False

    @staticmethod
    def _normalize_biotype(biotype: str) -> str:
        """scFAIR feature_type uses space-separated lowercase, e.g. 'protein coding'."""
        if not biotype or biotype in ("__unknown",):
            return "unknown"
        return str(biotype).replace("_", " ")

    def write_scfair_gene_fields(
        self,
        *,
        parsed_genes,
        original_gene_names,
        result,
        n_cells,
        n_genes,
        organism_info,
        file_feature_cols,
        ensembl_release=None,
    ):
        """
        Write the scFAIR v7.1.0 var fields:
          /row_attrs/feature_biotype    ("gene" | "spike-in")
          /row_attrs/feature_type       (gene biotype, "synthetic" for spike-ins)
          /row_attrs/feature_reference  (NCBITaxon of the gene's organism; ERCC -> NCBITaxon:32630)
          /row_attrs/feature_chromosome (chromosome; "spike-in" for ERCC)  [renamed from _Chromosomes]
          /row_attrs/feature_length     (sum exon length)                  [renamed from _SumExonLength]
          /row_attrs/feature_name       (release display name or Accession; spike-in label)

        For each field except feature_name, if a same-named column already came from
        the original file (file_feature_cols), the file's version is preserved and a
        warning is emitted instead of overwriting it.

        feature_name is always written from the Ensembl dump for ensembl_release
        (display_xref when assigned, otherwise stable_id), matching scFAIR
        var.cross_field.feature_name.index.
        """
        organism_info = organism_info or {}
        organism_taxon = organism_info.get("organism_ontology_term_id")

        is_spikein = [self._is_spikein(orig, g) for orig, g in zip(original_gene_names, parsed_genes)]

        feature_biotype = ["spike-in" if s else "gene" for s in is_spikein]
        feature_type = [
            "synthetic" if s else self._normalize_biotype(g.biotype)
            for s, g in zip(is_spikein, parsed_genes)
        ]
        feature_reference = [
            ERCC_TAXON if s else (organism_taxon or "unknown")
            for s in is_spikein
        ]
        feature_chromosome = [
            "spike-in" if s else (g.chr if (g.chr and g.chr != "__unknown") else "unknown")
            for s, g in zip(is_spikein, parsed_genes)
        ]
        feature_length = [
            0 if s else int(g.sum_exon_length or 0)
            for s, g in zip(is_spikein, parsed_genes)
        ]

        # Release-scoped display names (not latest genes.name — that can post-date
        # the guessed release and fail scFAIR feature_name vs index checks).
        gene_ids_for_lookup = [
            normalize_ensembl_stable_id(g.ensembl_id)
            for g, spike in zip(parsed_genes, is_spikein)
            if not spike and g and g.ensembl_id not in (None, "__unknown")
        ]
        release_names: dict[str, str] = {}
        if any(not s for s in is_spikein):
            if not ensembl_release:
                ErrorJSON(
                    "Cannot resolve feature_name: ensembl_release could not be determined "
                    "from gene coverage or organism.latest_ensembl_release"
                )
            release_names, names_release = load_ensembl_release_gene_names(
                ensembl_subdomain=organism_info.get("ensembl_subdomain") or "",
                ensembl_db_name=organism_info.get("ensembl_db_name") or "",
                release=int(ensembl_release),
                ensembl_ids=[i for i in gene_ids_for_lookup if i],
            )
            fallback_note = (
                f" (fallback from release {int(ensembl_release)})"
                if int(names_release) != int(ensembl_release)
                else ""
            )
            result.setdefault("messages", []).append(
                f"Resolved feature_name from Ensembl {organism_info.get('ensembl_subdomain')}/"
                f"{int(names_release)}/{organism_info.get('ensembl_db_name')}"
                f"{fallback_note} "
                f"({len(release_names)} genes with dump rows)."
            )

        feature_name: list[str] = []
        for orig, g, spike in zip(original_gene_names, parsed_genes, is_spikein):
            if spike:
                ercc = normalize_ercc_id(orig) or normalize_ercc_id(g.ensembl_id) or str(
                    g.ensembl_id or orig or ""
                ).strip()
                feature_name.append(f"{ercc} (spike-in control)")
                continue
            stable = normalize_ensembl_stable_id(g.ensembl_id)
            if not stable:
                feature_name.append(str(orig or "").strip() or "unknown")
                continue
            # Dump miss => treat as unassigned gene_name => feature_name = index.
            feature_name.append(release_names.get(stable, stable))

        # name -> (values, is_categorical)
        targets = {
            "feature_biotype": (feature_biotype, True),
            "feature_type": (feature_type, True),
            "feature_reference": (feature_reference, True),
            "feature_chromosome": (feature_chromosome, True),
            "feature_length": (feature_length, False),
            "feature_name": (feature_name, False),
        }

        for col, (values, is_cat) in targets.items():
            # Always overwrite feature_name (upstream CellXGene values are not release-scoped).
            if col != "feature_name" and col in file_feature_cols:
                result.setdefault("warnings", []).append(
                    f"Field /row_attrs/{col} already present in the original file; "
                    f"keeping the file's values instead of the computed ones.")
                continue
            if col == "feature_name" and col in file_feature_cols:
                result.setdefault("messages", []).append(
                    "Field /row_attrs/feature_name was present in the original file; "
                    "replaced with Ensembl-release display names for scFAIR compliance."
                )
            result["metadata"].append(self.write_metadata(
                values, f"/row_attrs/{col}", n_cells=n_cells, n_genes=n_genes,
                imported=0, is_categorical=is_cat))

    # scFAIR schema constants
    def write_scfair_global_fields(self, *, parsed_genes, result, n_cells, n_genes, organism_info, file_uns_keys, n_missing=0, guess=None):
        """
        Write the scFAIR v7.1.0 dataset-level (uns -> /attrs) fields:
          /attrs/organism                   (organism human-readable name)
          /attrs/organism_ontology_term_id  (NCBITaxon:<tax_id>)
          /attrs/ensembl_database           (Ensembl / Ensembl Metazoa / ...)
          /attrs/ensembl_release            (int, guessed from gene coverage)
          /attrs/ensembl_assembly           (assembly name for the guessed release)
          /attrs/schema_version             ("7.1.0")
          /attrs/schema_reference           (URL to the schema)

        For each, if the original file already provided the corresponding uns key
        (file_uns_keys), the file's value is preserved and a warning is emitted.
        n_missing: number of input genes not found in the DB; used to conditionally
        add an assembly-provenance hint to the release/assembly estimate warning.
        """
        organism_info = organism_info or {}
        file_uns_keys = file_uns_keys or set()

        # Guess Ensembl release + assembly from the matched genes (reuse caller guess
        # when feature_name was resolved against the same release).
        # Selection rule: maximize direct (ensembl_id/name) support first,
        # then all-source support, then prefer the oldest assembly.
        if guess is None:
            guess = MapGene.guess_ensembl_release(parsed_genes, organism_info.get("assemblies"))
        ensembl_release = guess.get("ensembl_release")
        ensembl_assembly = guess.get("ensembl_assembly")
        # Organism-level fallback for release if the gene vote produced nothing
        if not ensembl_release:
            ensembl_release = organism_info.get("latest_ensembl_release")

        if guess.get("n_genes_considered"):
            msg = (
                f"Estimated Ensembl release {ensembl_release} (earliest release consistent with the most "
                f"gene IDs: {guess['n_genes_supporting']}/{guess['n_genes_considered']} genes co-exist there)"
                + (f", assembly '{ensembl_assembly}'." if ensembl_assembly else ".")
                + " This is an estimate from gene-ID coverage, not a recorded provenance."
            )
            result.setdefault("messages", []).append(msg)
            if n_missing > 0:
                result.setdefault("warnings", []).append(
                    "Some gene IDs were not found, which may indicate that the data was built "
                    "against an NCBI or UCSC assembly rather than an official Ensembl release. "
                    "In that case, consider mapping your identifiers to an official Ensembl release "
                    "for better gene matching."
                )

        # name -> (value, scfair uns key)
        targets = [
            ("organism", organism_info.get("name"), "organism"),
            ("organism_ontology_term_id", organism_info.get("organism_ontology_term_id"), "organism_ontology_term_id"),
            ("ensembl_database", organism_info.get("ensembl_database"), "ensembl_database"),
            ("ensembl_release", ensembl_release, "ensembl_release"),
            ("ensembl_assembly", ensembl_assembly, "ensembl_assembly"),
            ("schema_version", SCFAIR_SCHEMA_VERSION, "schema_version"),
            ("schema_reference", SCFAIR_SCHEMA_REFERENCE, "schema_reference"),
        ]

        # Always overwrite schema_version / schema_reference (CellXGene carries CZI URLs).
        force_overwrite = {"schema_version", "schema_reference"}

        for attr_name, value, uns_key in targets:
            if uns_key in file_uns_keys and uns_key not in force_overwrite:
                result.setdefault("warnings", []).append(
                    f"Field /attrs/{attr_name} already present in the original file (uns/{uns_key}); "
                    f"keeping the file's value instead of the computed one.")
                continue
            if uns_key in file_uns_keys and uns_key in force_overwrite:
                result.setdefault("messages", []).append(
                    f"Field /attrs/{attr_name} was present in the original file; "
                    f"replaced with the scFAIR value.")
            if value is None:
                # Nothing to write (e.g. could not determine release). Skip quietly
                # except for the ensembl_* trio, where it is worth noting.
                if attr_name in ("ensembl_release", "ensembl_assembly", "ensembl_database"):
                    result.setdefault("warnings", []).append(
                        f"Could not determine {attr_name}; /attrs/{attr_name} not written.")
                continue
            result["metadata"].append(self.write_metadata(
                value, f"/attrs/{attr_name}", n_cells=n_cells, n_genes=n_genes,
                imported=0, is_categorical=False))

    def write_stable_ids(self, *, n_cells: int, n_genes: int, result: dict) -> None:
        result["metadata"].append(self.write_metadata(list(range(n_genes)), "/row_attrs/_StableID", n_cells=n_cells, n_genes=n_genes, imported=0, is_categorical=False))
        result["metadata"].append(self.write_metadata(list(range(n_cells)), "/col_attrs/_StableID", n_cells=n_cells, n_genes=n_genes, imported=0, is_categorical=False))

    def write_qc_vectors(self, *, stats: dict, n_cells: int, n_genes: int, result: dict) -> None:
        result["metadata"].append(self.write_metadata(stats["cell_depth"], "/col_attrs/_Depth", n_cells=n_cells, n_genes=n_genes, imported=0, is_categorical=False))
        result["metadata"].append(self.write_metadata(stats["cell_detected"], "/col_attrs/_Detected_Genes", n_cells=n_cells, n_genes=n_genes, imported=0, is_categorical=False))
        result["metadata"].append(self.write_metadata(stats["cell_mt"], "/col_attrs/_Mitochondrial_Content", n_cells=n_cells, n_genes=n_genes, imported=0, is_categorical=False))
        result["metadata"].append(self.write_metadata(stats["cell_rrna"], "/col_attrs/_Ribosomal_Content", n_cells=n_cells, n_genes=n_genes, imported=0, is_categorical=False))
        result["metadata"].append(self.write_metadata(stats["cell_prot"], "/col_attrs/_Protein_Coding_Content", n_cells=n_cells, n_genes=n_genes, imported=0, is_categorical=False))
        result["metadata"].append(self.write_metadata(stats["gene_sum"], "/row_attrs/_Sum", n_cells=n_cells, n_genes=n_genes, imported=0, is_categorical=False))
    
    def write_expression_matrix(self, *, get_block: callable, n_cells: int, n_genes: int, gene_metadata: list[Gene] | None, dest_path: str = "/matrix") -> dict:
        """
        Optimized writer: Handles both DENSE (numpy) and SPARSE (scipy) blocks.
        Calculates stats on sparse data (CSR) to avoid overhead, densifies only for the final write.
        """
        chunk_shape = (min(n_genes, LOOM_CHUNK_GENES), min(n_cells, LOOM_CHUNK_CELLS))       
        dset = self.handle.create_dataset(dest_path, shape=(n_genes, n_cells), dtype=LOOM_DTYPE, chunks=chunk_shape, compression=LOOM_COMPRESSION, compression_opts=LOOM_COMPRESSION_LEVEL)

        total_zeros = 0
        is_integer = True
        # NaN / Inf values: an uploaded file can hold them (H5AD, Loom, MTX...); they break normalization, HVG, PCA
        n_nonfinite = 0
        cells_nonfinite = np.zeros(n_cells, dtype=bool)
        first_nonfinite = None  # (cell index, gene index)

        compute = gene_metadata is not None
        cell_depth = np.zeros(n_cells, dtype=np.float64) if compute else None
        cell_detected = np.zeros(n_cells, dtype=np.float64) if compute else None
        cell_mt = np.zeros(n_cells, dtype=np.float64) if compute else None
        cell_rrna = np.zeros(n_cells, dtype=np.float64) if compute else None
        cell_prot = np.zeros(n_cells, dtype=np.float64) if compute else None
        gene_sum = np.zeros(n_genes, dtype=np.float64) if compute else None

        if compute:
            mt_mask = np.array([self.is_mito(g.chr) for g in gene_metadata], dtype=bool)
            ribo_mask = np.array([self.is_ribo(g.name) for g in gene_metadata], dtype=bool)
            prot_mask = np.array([self.is_protein_coding(g.biotype) for g in gene_metadata], dtype=bool)

        for start in range(0, n_cells, DEFAULT_BLOCK_CELLS):
            end = min(start + DEFAULT_BLOCK_CELLS, n_cells)
            
            # 1. Get Block (Can be Dense or Sparse)
            block = get_block(start, end) 
            
            # 2. Fast Stats Calculation
            if sp.issparse(block):
                # SPARSE PATH (Faster)
                # Calculate stats on .data only (ignore zeros)
                total_zeros += (block.shape[0] * block.shape[1]) - block.nnz
                bad = ~np.isfinite(block.data)
                if bad.any():
                    coo = block.tocoo()
                    bad_coo = ~np.isfinite(coo.data)
                    n_nonfinite += int(bad_coo.sum())
                    cells_nonfinite[start + coo.row[bad_coo]] = True
                    if first_nonfinite is None:
                        first_nonfinite = (start + int(coo.row[bad_coo][0]), int(coo.col[bad_coo][0]))
                # Check integers only on non-zero elements
                if is_integer:
                    # Check if any non-zero element is not an integer. We assume structural zeros are integers (0), so we only check .data
                    if not np.all(np.floor(block.data) == block.data):
                        is_integer = False
                if compute:
                    # Sums on sparse matrices are much faster
                    cell_depth[start:end] = np.ravel(block.sum(axis=1))

                    # Number of detected genes per cell = non-zero stored values per CSR row.
                    # Use a cumulative sum rather than np.add.reduceat: reduceat returns the
                    # *next* row's first element for an empty row, so empty cells would count 1.
                    nz_cumsum = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(block.data != 0, dtype=np.int64)])
                    cell_detected[start:end] = nz_cumsum[block.indptr[1:]] - nz_cumsum[block.indptr[:-1]]

                    gene_sum += np.ravel(block.sum(axis=0))

                    if mt_mask.any(): cell_mt[start:end] = np.ravel(block[:, mt_mask].sum(axis=1))
                    if ribo_mask.any(): cell_rrna[start:end] = np.ravel(block[:, ribo_mask].sum(axis=1))
                    if prot_mask.any(): cell_prot[start:end] = np.ravel(block[:, prot_mask].sum(axis=1))

                # 3. Densify ONLY for writing
                dset[:, start:end] = block.T.toarray().astype(DEFAULT_NP_DTYPE, copy=False)

            else:
                # DENSE PATH
                chunk_cxg = np.asarray(block, dtype=DEFAULT_NP_DTYPE)
                total_zeros += int(chunk_cxg.size - np.count_nonzero(chunk_cxg))
                bad = ~np.isfinite(chunk_cxg)
                if bad.any():
                    n_nonfinite += int(bad.sum())
                    cells_nonfinite[start:end] |= bad.any(axis=1)
                    if first_nonfinite is None:
                        r, c = np.argwhere(bad)[0]
                        first_nonfinite = (start + int(r), int(c))
                
                if is_integer and not np.all(np.floor(chunk_cxg) == chunk_cxg):
                    is_integer = False

                if compute:
                    cell_depth[start:end] = chunk_cxg.sum(axis=1)
                    cell_detected[start:end] = np.count_nonzero(chunk_cxg, axis=1)
                    gene_sum += chunk_cxg.sum(axis=0)

                    if mt_mask.any(): cell_mt[start:end] = chunk_cxg[:, mt_mask].sum(axis=1)
                    if ribo_mask.any(): cell_rrna[start:end] = chunk_cxg[:, ribo_mask].sum(axis=1)
                    if prot_mask.any(): cell_prot[start:end] = chunk_cxg[:, prot_mask].sum(axis=1)

                dset[:, start:end] = chunk_cxg.T

        if n_nonfinite:
            message = self.nonfinite_message(dest_path, n_nonfinite, int(cells_nonfinite.sum()), n_cells, first_nonfinite)
            if dest_path == "/matrix":
                ErrorJSON(message)
            self.nonfinite_layer_warnings.append(message)

        def to_percentage(subset_sum, total_sum):
            if subset_sum is None or total_sum is None: return None
            return np.divide(subset_sum, total_sum, out=np.zeros_like(subset_sum), where=total_sum != 0) * 100

        stats = {
            "cell_depth": cell_depth.astype(DEFAULT_NP_DTYPE) if cell_depth is not None else None,
            "cell_detected": cell_detected.astype(DEFAULT_NP_DTYPE) if cell_detected is not None else None,
            "cell_mt": to_percentage(cell_mt, cell_depth).astype(DEFAULT_NP_DTYPE) if cell_mt is not None else None,
            "cell_rrna": to_percentage(cell_rrna, cell_depth).astype(DEFAULT_NP_DTYPE) if cell_rrna is not None else None,
            "cell_prot": to_percentage(cell_prot, cell_depth).astype(DEFAULT_NP_DTYPE) if cell_prot is not None else None,
            "gene_sum": gene_sum.astype(DEFAULT_NP_DTYPE) if gene_sum is not None else None,
            "total_zeros": int(total_zeros),
            "is_count_table": int(is_integer),
            "empty_cells": int(np.sum(cell_depth == 0)) if cell_depth is not None else None,
            "empty_genes": int(np.sum(gene_sum == 0)) if gene_sum is not None else None,
        }
        return stats

    def nonfinite_message(self, dest_path: str, n_values: int, n_bad_cells: int, n_cells: int, first: tuple[int, int]) -> str:
        """Message for NaN / Inf values written to dest_path: an error for /matrix, a warning for another layer."""
        def name_at(path: str, i: int, fallback: str) -> str:
            try:
                if path in self.handle and i < self.handle[path].shape[0]:
                    v = self.handle[path][i]
                    v = v.decode() if isinstance(v, bytes) else str(v)
                    if v and v != "__unknown":
                        return v
            except Exception:
                pass
            return fallback
        cell = name_at("/col_attrs/CellID", first[0], f"#{first[0] + 1}")
        gene = name_at("/row_attrs/Original_Gene", first[1], name_at("/row_attrs/Gene", first[1], f"#{first[1] + 1}"))
        where = (f"{n_values:,} NaN or infinite values in {n_bad_cells:,} of {n_cells:,} cells "
                 f"(first: cell {cell}, gene {gene})")
        if dest_path == "/matrix":
            return (f"The matrix has {where}. Every value must be a number: replace them (for example with 0) in your "
                    "file and upload it again.")
        return f"The imported matrix {dest_path} has {where}. Steps run on it may fail."

    @staticmethod
    def _reserved_paths() -> set[str]:
        # Everything that LoomFile.finalize() will write (computed metadata)
        return {"/attrs/LOOM_SPEC_VERSION", "/col_attrs/_Depth", "/col_attrs/_Detected_Genes", "/col_attrs/_Mitochondrial_Content", "/col_attrs/_Ribosomal_Content", "/col_attrs/_Protein_Coding_Content", "/row_attrs/_Sum", "/row_attrs/_StableID", "/col_attrs/_StableID"}

    def finalize(self, result, stats, n_cells, n_genes):
        self.write_qc_vectors(stats=stats, n_cells=n_cells, n_genes=n_genes, result=result)
        self.write_stable_ids(n_cells=n_cells, n_genes=n_genes, result=result)
        
        result["dataset_size"] = int(self.get_dataset_size("/matrix"))
        result["nber_zeros"] = int(stats["total_zeros"])
        result["empty_cols"] = int(stats["empty_cells"])
        result["empty_rows"] = int(stats["empty_genes"])
        result["is_count_table"] = int(stats["is_count_table"])
        return result

## DB Stuff
def count_missing(obj):
    if isinstance(obj, np.ndarray):
        flat = obj.ravel()
    else:
        flat = obj

    missing = 0
    for o in flat:
        if o is None:
            missing += 1
            continue
        if isinstance(o, (bytes, np.bytes_)):
            o = o.decode(errors="ignore")
        s = str(o)
        if s == "" or s.lower() in ("nan", "null"):
            missing += 1
    return missing

def dataclass_to_json(obj):
    if dataclasses.is_dataclass(obj):
        d = dataclasses.asdict(obj)
        return {
            k: dataclass_to_json(v) for k, v in d.items() 
            if v is not None and not (isinstance(v, (set, list, dict)) and len(v) == 0)
        }
    if isinstance(obj, dict):
        # Clean keys: Convert numpy/bool keys to strings
        return {str(k): dataclass_to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        # Recursively clean lists/sets
        return [dataclass_to_json(x) for x in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    if isinstance(obj, (np.str_, np.bytes_)):
        return str(obj)
    return obj

class DBManager:
    def __init__(self, *, dbname: str, user: str, password: str, host: str, port:int, connect_timeout: int = DEFAULT_CONNECT_TIMEOUT, sslmode: Optional[str] = None) -> None:
        self._base_conn_kwargs: Dict[str, Any] = {
            "dbname": dbname,
            "user": user,
            "password": password,
            "port": port,
            "connect_timeout": connect_timeout,
            "host": host
        }
        if sslmode is not None:
            self._base_conn_kwargs["sslmode"] = sslmode
        self._conn: Optional[PGConnection] = None
        self.map_gene = MapGene()
    
    def connect(self) -> None:
        if self._conn is not None:
            try:
                # Test if connection is alive
                self._conn.cursor().execute('SELECT 1')
                return
            except (psycopg2.OperationalError, psycopg2.InterfaceError):
                self._conn = None
        
        try:
            self._conn = psycopg2.connect(**self._base_conn_kwargs)
        except Exception as e:
            ErrorJSON(f"Failed to connect to PostgreSQL: {e}")

    def disconnect(self) -> None:
        if self._conn is None:
            return
        try:
            self._conn.close()
        finally:
            self._conn = None

    @contextmanager
    def _cursor(self):
        if self._conn is None or self._conn.closed:
            ErrorJSON("Not connected. Call connect() first (or use get_genes_in_db_once).")
        cur = self._conn.cursor(cursor_factory=RealDictCursor)
        try:
            yield cur
        finally:
            cur.close()

    def get_genes_in_db(self, organism_id: int) -> MapGene:
        self.map_gene.init()

        sql = """
            SELECT ensembl_id, name, biotype, chr, gene_length, sum_exon_length, latest_ensembl_release, first_ensembl_release, alt_names, obsolete_alt_names
            FROM genes
            WHERE organism_id = %s
        """

        try:
            with self._cursor() as cur:
                cur.execute(sql, (organism_id,))
                rows = cur.fetchall()
        except psycopg2.Error as e:
            # Surface DB problems (missing table, bad credentials, ...) as a clean
            # JSON error rather than a Python traceback.
            msg = str(e).strip() or e.__class__.__name__
            ErrorJSON(f"Database error while reading genes: {msg}")

        for r in rows:
            g = Gene(
                ensembl_id=r.get("ensembl_id"),
                name=r.get("name"),
                biotype=r.get("biotype"),
                chr=r.get("chr"),
                gene_length=int(r.get("gene_length") or 0),
                sum_exon_length=int(r.get("sum_exon_length") or 0),
                latest_ensembl_release=int(r.get("latest_ensembl_release") or 0),
                first_ensembl_release=int(r.get("first_ensembl_release") or 0),
            )

            # By ensembl_id
            if g.ensembl_id:
                for key in MapGene._identifier_variants(g.ensembl_id):
                    self.map_gene._add_index_hit(self.map_gene.ensembl_db, key, g)

            # By gene name (exact symbol/name lookup; do not add numeric/prefixed variants here)
            if g.name:
                key = str(g.name).strip().upper()
                self.map_gene._add_index_hit(self.map_gene.gene_db, key, g)

            # alt_names can contain symbols, RefSeq accessions, NCBI Gene/Entrez IDs, etc.
            alt_names_raw = r.get("alt_names")
            for token in MapGene._iter_alias_tokens(alt_names_raw):
                token_up = token.upper()
                g.alt_names.add(token_up)
                for key in MapGene._identifier_variants(token):
                    self.map_gene._add_index_hit(self.map_gene.alt_db, key, g)

            # obsolete_alt_names are equally useful for old matrices/publication-era IDs.
            obsolete_raw = r.get("obsolete_alt_names")
            for token in MapGene._iter_alias_tokens(obsolete_raw):
                token_up = token.upper()
                g.obsolete_alt_names.add(token_up)
                for key in MapGene._identifier_variants(token):
                    self.map_gene._add_index_hit(self.map_gene.obsolete_db, key, g)

        return self.map_gene

    def get_genes_in_db_once(self, organism_id: int) -> MapGene:
        self.connect()
        try:
            return self.get_genes_in_db(organism_id)
        finally:
            self.disconnect()

    def get_organism_info(self, organism_id: int) -> dict:
        """
        Return organism-level metadata used to fill scFAIR schema fields:
          - name              -> /attrs/organism
          - tax_id            -> /attrs/organism_ontology_term_id (NCBITaxon:<tax_id>)
          - ensembl_database  -> /attrs/ensembl_database (mapped from the subdomain)
          - latest_ensembl_release (organism-level fallback)
        Missing pieces come back as None so the caller can decide what to do.
        """
        sql = """
            SELECT o.name AS name,
                   o.tax_id AS tax_id,
                   o.ensembl_db_name AS ensembl_db_name,
                   o.latest_ensembl_release AS latest_ensembl_release,
                   s.name AS subdomain_name
            FROM organisms o
            LEFT JOIN ensembl_subdomains s ON s.id = o.ensembl_subdomain_id
            WHERE o.id = %s
        """
        try:
            with self._cursor() as cur:
                cur.execute(sql, (organism_id,))
                row = cur.fetchone() or {}
        except psycopg2.Error as e:
            msg = str(e).strip() or e.__class__.__name__
            ErrorJSON(f"Database error while reading organism info: {msg}")

        subdomain = (row.get("subdomain_name") or "").strip().lower()
        ensembl_database = ENSEMBL_DB_LABELS.get(subdomain)
        tax_id = row.get("tax_id")

        return {
            "name": row.get("name"),
            "tax_id": int(tax_id) if tax_id is not None else None,
            "organism_ontology_term_id": f"NCBITaxon:{int(tax_id)}" if tax_id is not None else None,
            "ensembl_database": ensembl_database,
            "ensembl_subdomain": subdomain or None,
            "ensembl_db_name": row.get("ensembl_db_name"),
            "latest_ensembl_release": int(row.get("latest_ensembl_release") or 0) or None,
        }

    def get_organism_info_once(self, organism_id: int) -> dict:
        self.connect()
        try:
            return self.get_organism_info(organism_id)
        finally:
            self.disconnect()

    def get_assemblies(self, organism_id: int) -> list:
        """
        Return the list of assemblies for an organism as dicts with keys
        name / first_ensembl_release / latest_ensembl_release, ordered by
        ascending first_ensembl_release. Used to map a guessed Ensembl release
        to a concrete assembly name (e.g. release 112 -> 'GRCh38.p14').
        """
        sql = """
            SELECT name, first_ensembl_release, latest_ensembl_release
            FROM assemblies
            WHERE organism_id = %s
            ORDER BY first_ensembl_release ASC NULLS LAST
        """
        try:
            with self._cursor() as cur:
                cur.execute(sql, (organism_id,))
                rows = cur.fetchall()
        except psycopg2.Error as e:
            msg = str(e).strip() or e.__class__.__name__
            ErrorJSON(f"Database error while reading assemblies: {msg}")

        out = []
        for r in rows:
            out.append({
                "name": r.get("name"),
                "first_ensembl_release": int(r.get("first_ensembl_release") or 0) or None,
                "latest_ensembl_release": int(r.get("latest_ensembl_release") or 0) or None,
            })
        return out

    def get_assemblies_once(self, organism_id: int) -> list:
        self.connect()
        try:
            return self.get_assemblies(organism_id)
        finally:
            self.disconnect()

    def suggest_organism(self, gene_ids: list, exclude_organism_id: int = None) -> dict:
        """
        Given a small sample of gene identifiers, find the organism in the DB that
        accounts for the most of them. Intended as a hint when the user likely
        picked the wrong organism. Matches on genes.ensembl_id first (indexed,
        unambiguous); only if that yields nothing does it fall back to genes.name.

        Returns {"organism_id", "name", "tax_id", "n_matched", "n_queried",
                 "matched_on"} for the best organism, or None if nothing matched.
        exclude_organism_id (the organism the user already chose) is dropped from
        the ranking so we only ever suggest a *different* one.
        """
        ids = [str(g).strip() for g in (gene_ids or []) if g and str(g).strip()]
        if not ids:
            return None

        # Strip Ensembl version suffixes (e.g. ENSG000001.5 -> ENSG000001) so the
        # match behaves like the main gene lookup.
        ids_nover = [MapGene._VERSION_PATTERN.sub("", x) for x in ids]
        # De-duplicate (case-insensitively) while preserving order
        seen = set()
        candidates = []
        for x in (ids + ids_nover):
            xl = x.upper()
            if xl not in seen:
                seen.add(xl)
                candidates.append(x)

        def _rank(column: str):
            # Count, per organism, how many of the candidate IDs match. We match
            # the raw column (not UPPER(col)) so a plain B-tree index on the
            # column stays usable; we instead pass both the original and the
            # upper-cased candidates in the parameter list. The candidate list is
            # tiny (~10-40 values), so the ANY() scan is cheap.
            sql = f"""
                SELECT g.organism_id AS organism_id,
                       o.name AS name,
                       o.tax_id AS tax_id,
                       COUNT(DISTINCT g.{column}) AS n_matched
                FROM genes g
                JOIN organisms o ON o.id = g.organism_id
                WHERE g.{column} = ANY(%s)
                {"AND g.organism_id <> %s" if exclude_organism_id is not None else ""}
                GROUP BY g.organism_id, o.name, o.tax_id
                ORDER BY n_matched DESC
                LIMIT 1
            """
            # Pass original, upper- and lower-cased forms to be robust to the
            # DB's stored casing without wrapping the column in a function.
            variants = set()
            for c in candidates:
                variants.add(c)
                variants.add(c.upper())
                variants.add(c.lower())
            params = [list(variants)]
            if exclude_organism_id is not None:
                params.append(exclude_organism_id)
            try:
                with self._cursor() as cur:
                    cur.execute(sql, tuple(params))
                    return cur.fetchone()
            except psycopg2.Error as e:
                # A failed suggestion is non-fatal: it is only a hint. Swallow the
                # DB error rather than aborting the whole parse with ErrorJSON.
                return None

        for column, label in (("ensembl_id", "ensembl_id"), ("name", "name")):
            row = _rank(column)
            if row and int(row.get("n_matched") or 0) > 0:
                tax = row.get("tax_id")
                return {
                    "organism_id": int(row["organism_id"]),
                    "name": row.get("name"),
                    "tax_id": int(tax) if tax is not None else None,
                    "n_matched": int(row["n_matched"]),
                    "n_queried": len(ids),
                    "matched_on": label,
                }
        return None

    def suggest_organism_once(self, gene_ids: list, exclude_organism_id: int = None) -> dict:
        self.connect()
        try:
            return self.suggest_organism(gene_ids, exclude_organism_id=exclude_organism_id)
        finally:
            self.disconnect()

    def get_ribo_protein_gene_names(self, organism_id: int, go_term: str = DEFAULT_RIBO_GO_TERM) -> set[str]:
        """
        Returns a set of gene symbols (genes.name) for the GO term.
        Uses gene_set_items.identifier (NOT gene_sets.identifier).
        """
        sql = """
        WITH target_set AS (
          SELECT
            gs.organism_id,
            gsi.gene_set_id,
            gsi.content
          FROM gene_set_items gsi
          JOIN gene_sets gs ON gs.id = gsi.gene_set_id
          WHERE gsi.identifier = %s
            AND gs.organism_id = %s
        )
        SELECT
          string_agg(DISTINCT g.name, ',' ORDER BY g.name) AS gene_names
        FROM target_set ts
        CROSS JOIN LATERAL unnest(string_to_array(ts.content, ',')) AS gene_id_text
        JOIN genes g ON g.id = (gene_id_text)::integer;
        """
    
        try:
            with self._cursor() as cur:
                cur.execute(sql, (go_term, organism_id))
                row = cur.fetchone() or {}
        except psycopg2.Error as e:
            msg = str(e).strip() or e.__class__.__name__
            ErrorJSON(f"Database error while reading ribosomal gene set: {msg}")
    
        names_csv = row.get("gene_names") or ""
        names = {n.strip() for n in names_csv.split(",") if n and n.strip()}
        
        return {n.upper() for n in names}

    def get_ribo_protein_gene_names_once(self, organism_id: int, go_term: str = DEFAULT_RIBO_GO_TERM) -> set[str]:
        self.connect()
        try:
            return self.get_ribo_protein_gene_names(organism_id, go_term=go_term)
        finally:
            self.disconnect()

## Data class
@dataclass
class Metadata:
    name: str = None
    on: str = None
    type: str = None
    nber_cols: int = 0
    nber_rows: int = 0
    dataset_size: int = 0
    distinct_values: int = None
    missing_values: int = None
    nber_zeros: int = None
    is_count_table: int = None
    imported: int = 0
    categories: Dict[str, int] = field(default_factory=dict) # Changed from Set to Dict
    
    def is_categorical(self) -> bool:
        # single value: 1x1 (or 1 element total) -> never categorical
        if self.nber_rows * self.nber_cols <= 1:
            return False
        
        n_unique = len(self.categories)
        if n_unique == 0: return False
        if n_unique > CATEGORICAL_NMAX: return False
        if n_unique < CATEGORICAL_NMIN: return True
            
        # Determine the denominator based on the orientation
        if self.on == "CELL":
            denominator = self.nber_cols
        elif self.on == "GENE":
            denominator = self.nber_rows
        else: 
            return n_unique < CATEGORICAL_NMIN

        if denominator == 0: return False
        
        # Threshold: unique values < xx% of the relevant dimension
        return n_unique <= (denominator * CATEGORICAL_PC_UNIQUE)

    def finalize_type(self, is_numeric: bool, is_categorical: bool = None):
        """Sets the final type and clears categories if not categorical."""
        if is_categorical is None: # If not, then I take it as is
            is_categorical = self.is_categorical() # Assess if categorical (a bit arbitrary)
        if is_categorical: 
            self.type = "DISCRETE"
        else:
            self.categories = {} # Clear counts if it's just a long list of unique strings
            self.type = "NUMERIC" if is_numeric else "STRING"

@dataclass
class Gene:
    ensembl_id: Optional[str] = None
    name: Optional[str] = None
    biotype: Optional[str] = None
    chr: Optional[str] = None
    gene_length: int = 0
    sum_exon_length: int = 0
    latest_ensembl_release: int = 0
    first_ensembl_release: int = 0
    alt_names: Set[str] = field(default_factory=set)
    obsolete_alt_names: Set[str] = field(default_factory=set)
    # How this input identifier matched the DB: ensembl_id, name, alt_name,
    # obsolete_alt_name, or None for DB source records. Useful for debugging.
    match_source: Optional[str] = None
    # All release intervals that were compatible with the input identifier.
    # For ambiguous symbols/aliases this preserves alternatives for release
    # guessing, instead of only using the latest DB hit selected for metadata.
    release_intervals: List[Tuple[int, int]] = field(default_factory=list)

@dataclass
class MapGene:
    ensembl_db: Dict[str, List[Gene]] = field(default_factory=dict)
    gene_db: Dict[str, List[Gene]] = field(default_factory=dict)
    alt_db: Dict[str, List[Gene]] = field(default_factory=dict)
    obsolete_db: Dict[str, List[Gene]] = field(default_factory=dict)
    
    # Pre-compile regex pattern for version stripping (used in gene lookups)
    _VERSION_PATTERN = re.compile(r"\.\d+$")

    @staticmethod
    def _iter_alias_tokens(raw) -> list[str]:
        """Return alias tokens from DB values stored as text, text[], JSON, or CSV."""
        if raw is None:
            return []
        if isinstance(raw, (list, tuple, set, np.ndarray)):
            out = []
            for x in raw:
                out.extend(MapGene._iter_alias_tokens(x))
            return out
        if isinstance(raw, (bytes, np.bytes_)):
            raw = raw.decode(errors="ignore")

        s = str(raw).strip()
        if not s:
            return []

        # JSON arrays are common when aliases are exported from ETL steps.
        if s.startswith("[") and s.endswith("]"):
            try:
                loaded = json.loads(s)
                if isinstance(loaded, (list, tuple)):
                    return MapGene._iter_alias_tokens(loaded)
            except Exception:
                pass

        # PostgreSQL text[] values can arrive as '{a,b,c}' if cast to text.
        if s.startswith("{") and s.endswith("}"):
            s = s[1:-1]

        out = []
        for token in re.split(r"[,;|]", s):
            token = token.strip().strip('"').strip("'")
            if token:
                out.append(token)
        return out

    @staticmethod
    def _identifier_variants(value: str, strip_version: bool = True) -> list[str]:
        """Generate robust lookup keys for Ensembl/RefSeq/NCBI/Entrez aliases.

        strip_version=False keeps a trailing ".N" (parse_gene tries the exact identifier before its base)."""
        if value is None:
            return []
        raw = str(value).strip()
        if not raw:
            return []

        variants: list[str] = []

        def add(x):
            if x is None:
                return
            x = str(x).strip().strip('"').strip("'")
            if not x:
                return
            x_up = x.upper()
            compact = re.sub(r"\s+", "", x_up)
            forms = (x_up, compact)
            if strip_version:
                forms += (MapGene._VERSION_PATTERN.sub("", x_up), MapGene._VERSION_PATTERN.sub("", compact))
            for y in forms:
                if y and y not in variants:
                    variants.append(y)

        add(raw)
        compact = re.sub(r"\s+", "", raw.upper())

        # Accept both prefixed and bare numeric forms, e.g. NCBIGene:12345,
        # GeneID:12345, EntrezGene:12345, and 12345.
        tails = []
        if ":" in compact:
            tails.append(compact.rsplit(":", 1)[1])
        if compact.startswith("NCBIGENE") and compact[len("NCBIGENE"):].isdigit():
            tails.append(compact[len("NCBIGENE"):])
        if compact.startswith("GENEID") and compact[len("GENEID"):].isdigit():
            tails.append(compact[len("GENEID"):])
        if compact.startswith("ENTREZGENE") and compact[len("ENTREZGENE"):].isdigit():
            tails.append(compact[len("ENTREZGENE"):])
        if compact.isdigit():
            tails.append(compact)

        for tail in tails:
            if strip_version:
                tail = MapGene._VERSION_PATTERN.sub("", tail)
            add(tail)
            if tail.isdigit():
                for prefix in ("NCBIGENE", "NCBIGENE:", "GENEID", "GENEID:", "ENTREZGENE", "ENTREZGENE:", "ENTREZ", "ENTREZ:"):
                    add(prefix + tail)

        return variants

    @staticmethod
    def _add_index_hit(index: Dict[str, List[Gene]], key: str, gene: Gene) -> None:
        if not key:
            return
        bucket = index.setdefault(key, [])
        if all(existing is not gene for existing in bucket):
            bucket.append(gene)

    @staticmethod
    def _gene_interval(g: "Gene") -> tuple[int, int] | None:
        lo = g.first_ensembl_release or g.latest_ensembl_release or 0
        hi = g.latest_ensembl_release or g.first_ensembl_release or 0
        if hi <= 0:
            return None
        if lo <= 0:
            lo = hi
        if lo > hi:
            lo, hi = hi, lo
        return int(lo), int(hi)

    @staticmethod
    def _release_intervals_from_hits(db_hits: List["Gene"]) -> list[tuple[int, int]]:
        seen = set()
        intervals = []
        for hit in db_hits or []:
            iv = MapGene._gene_interval(hit)
            if iv and iv not in seen:
                seen.add(iv)
                intervals.append(iv)
        return intervals

    @staticmethod
    def _lookup_index(index: Dict[str, List[Gene]], variants: list[str]) -> list[Gene] | None:
        for key in variants:
            hits = index.get(key)
            if hits:
                return hits
        return None
    
    def init(self) -> None:
        self.ensembl_db.clear()
        self.gene_db.clear()
        self.alt_db.clear()
        self.obsolete_db.clear()

    @staticmethod
    def retrieve_latest(db_hits: List[Gene]) -> Gene:
        """ Finds the gene with the highest Ensembl release version. """
        if not db_hits:
            return None
        # Sorts by latest_ensembl_release descending and takes the first
        return sorted(db_hits, key=lambda g: g.latest_ensembl_release, reverse=True)[0]

    @staticmethod
    def guess_ensembl_release(parsed_genes: List["Gene"], assemblies: list = None) -> dict:
        """
        Estimate the Ensembl release from gene release intervals.

        Scoring rule:
          1. maximize n_noobs_hits: direct ensembl_id/name matches only
          2. if tied, maximize n_hits: all matches, including alt/obsolete aliases
          3. if still tied, prefer the oldest assembly
          4. if still tied, prefer the earliest release within that assembly

        Returns:
          {
            "ensembl_release": int | None,
            "ensembl_assembly": str | None,
            "n_genes_supporting": int,              # direct-match support for chosen release
            "n_genes_considered": int,
            "n_genes_supporting_all_matches": int,  # all-source support for chosen release
          }
        """
        assemblies = assemblies or []

        gene_options: list[list[tuple[int, int]]] = []
        # Same intervals, but only for identifiers that matched directly by
        # Ensembl ID or current gene name. This intentionally excludes
        # alt_names and obsolete_alt_names so debug output can show how much
        # release support comes from direct/non-alias matches.
        noobs_gene_options: list[list[tuple[int, int]]] = []
        direct_match_sources = {"ensembl_id", "name"}
        for g in parsed_genes:
            if not g or g.ensembl_id in (None, "__unknown"):
                continue
            # Spike-ins use ERCC Accessions; they are not Ensembl genes and must
            # not influence ensembl_release / ensembl_assembly guessing.
            if g.biotype == "spike-in" or (getattr(g, "match_source", None) == "ercc_spike_in"):
                continue
            if ERCC_PATTERN.match(str(g.ensembl_id).strip()):
                continue

            opts = list(getattr(g, "release_intervals", None) or [])
            if not opts:
                iv = MapGene._gene_interval(g)
                if iv:
                    opts = [iv]

            # Deduplicate and normalize intervals per input gene. One input gene
            # should contribute at most one hit to any release, even if several
            # aliases point to records present in the same release.
            normalized = []
            seen = set()
            for lo, hi in opts:
                if hi <= 0:
                    continue
                if lo <= 0:
                    lo = hi
                if lo > hi:
                    lo, hi = hi, lo
                iv = (int(lo), int(hi))
                if iv not in seen:
                    seen.add(iv)
                    normalized.append(iv)
            if not normalized:
                continue
            gene_options.append(normalized)
            match_source = getattr(g, "match_source", None) or "unknown"
            if match_source in direct_match_sources:
                noobs_gene_options.append(normalized)

        n_considered = len(gene_options)
        if n_considered == 0:
            return {"ensembl_release": None, "ensembl_assembly": None,
                    "n_genes_supporting": 0, "n_genes_considered": 0,
                    "n_genes_supporting_all_matches": 0}

        min_release = min(lo for opts in gene_options for lo, _ in opts)
        max_release = max(hi for opts in gene_options for _, hi in opts)

        def coverage(r: int, options: list[list[tuple[int, int]]]) -> int:
            return sum(1 for opts in options if any(lo <= r <= hi for lo, hi in opts))

        def assembly_for_release(r: int) -> str | None:
            containing = [a for a in assemblies
                          if a.get("first_ensembl_release") and a.get("latest_ensembl_release")
                          and a["first_ensembl_release"] <= r <= a["latest_ensembl_release"]]
            if containing:
                return sorted(containing, key=lambda a: a["first_ensembl_release"])[0].get("name")
            return None

        # Lower rank means older assembly. Unknown assemblies are sorted after known assemblies.
        assembly_rank_by_name = {}
        for a in sorted(assemblies, key=lambda x: (x.get("first_ensembl_release") or 10**9,
                                                   x.get("latest_ensembl_release") or 10**9,
                                                   x.get("name") or "")):
            name = a.get("name")
            if name is not None and name not in assembly_rank_by_name:
                assembly_rank_by_name[name] = len(assembly_rank_by_name)

        release_counts = []
        for r in range(int(min_release), int(max_release) + 1):
            assembly = assembly_for_release(r)
            release_counts.append({
                "release": int(r),
                "n_hits": int(coverage(r, gene_options)),
                "n_noobs_hits": int(coverage(r, noobs_gene_options)),
                "assembly": assembly,
                "assembly_rank": assembly_rank_by_name.get(assembly, 10**9),
            })

        # Primary score is direct/non-alias coverage. All-source coverage is only
        # a tie-breaker, followed by oldest assembly and then earliest release.
        best = max(
            release_counts,
            key=lambda x: (x["n_noobs_hits"], x["n_hits"], -x["assembly_rank"], -x["release"])
        )
        best_release = int(best["release"])
        best_direct_cov = int(best["n_noobs_hits"])
        best_all_cov = int(best["n_hits"])

        # Map the chosen release to an assembly whose range contains it. If the
        # DB has assembly ranges with gaps, keep the previous fallback behavior.
        assembly_name = best.get("assembly")
        if assemblies and best_release is not None and assembly_name is None:
            below = [a for a in assemblies if a.get("latest_ensembl_release") and a["latest_ensembl_release"] <= best_release]
            if below:
                assembly_name = sorted(below, key=lambda a: a["latest_ensembl_release"], reverse=True)[0].get("name")
            elif assemblies:
                newest = sorted(assemblies, key=lambda a: (a.get("latest_ensembl_release") or 0), reverse=True)[0]
                assembly_name = newest.get("name")

        return {"ensembl_release": best_release,
                "ensembl_assembly": assembly_name,
                "n_genes_supporting": best_direct_cov,
                "n_genes_considered": int(n_considered),
                "n_genes_supporting_all_matches": best_all_cov}

    def parse_gene(self, query: str, index: int) -> Gene:
        """Translates a query string into a Gene object using the MapGene DB."""
        # 1. Clean the input
        if not query or str(query).strip() == "":
            query = None

        # ERCC spike-ins are valid scFAIR var-index identifiers (not Ensembl genes).
        # Keep Accession = ERCC-<digits> so uniqueness / release checks stay schema-aligned.
        if query:
            ercc_id = normalize_ercc_id(query)
            if ercc_id:
                return Gene(
                    ensembl_id=ercc_id,
                    name=ercc_id,
                    biotype="spike-in",
                    chr="spike-in",
                    sum_exon_length=0,
                    match_source="ercc_spike_in",
                )

        db_hit = None
        match_source = None

        if query:
            q_up = str(query).strip().upper()
            q_nover = self._VERSION_PATTERN.sub("", q_up)
            identifier_variants = self._identifier_variants(q_up, strip_version=False)

            lookup_plan = [
                # Ensembl IDs first, including version-stripped forms.
                ("ensembl_id", self.ensembl_db, [q_up, q_nover] if q_nover != q_up else [q_up]),
                # Gene symbols/names keep exact symbol semantics.
                ("name", self.gene_db, [q_up]),
                # Alternative/obsolete names get robust NCBI/RefSeq/Entrez variants.
                ("alt_name", self.alt_db, identifier_variants),
                ("obsolete_alt_name", self.obsolete_db, identifier_variants),
            ]
            if q_nover != q_up:
                # Nothing matched the identifier as written: a trailing ".N" is a version (NM_010306.4) or R's
                # make.unique copy of a symbol (Flg.1, Flg.2 = more "Flg" rows). Resolve it like its base, name first:
                # stripping it only in the alias lookups mapped Flg.1 to Fgfr1 (FLG is an old alias of Fgfr1) and
                # Rp1.1 to Stk19, while the "Flg" and "Rp1" rows matched their own genes.
                base_variants = self._identifier_variants(q_nover)
                lookup_plan += [
                    ("name", self.gene_db, [q_nover]),
                    ("alt_name", self.alt_db, base_variants),
                    ("obsolete_alt_name", self.obsolete_db, base_variants),
                ]

            for source, index_db, variants in lookup_plan:
                db_hit = self._lookup_index(index_db, variants)
                if db_hit:
                    match_source = source
                    break

        # If found in DB
        if db_hit:
            g_src = self.retrieve_latest(db_hit)
            if g_src is None:
                db_hit = None
            else:
                # Do not mutate the shared DB Gene instance: copy it and attach
                # input-specific debugging/release-guess metadata.
                g_hit = dataclasses.replace(
                    g_src,
                    name=(g_src.name or g_src.ensembl_id),
                    alt_names=set(g_src.alt_names),
                    obsolete_alt_names=set(g_src.obsolete_alt_names),
                    match_source=match_source,
                    release_intervals=self._release_intervals_from_hits(db_hit),
                )
                return g_hit

        # If NOT found (Create fallback)
        fallback_name = query if query else f"Gene_{index + 1}"
        return Gene(ensembl_id="__unknown", name=fallback_name, biotype="__unknown", chr="__unknown", sum_exon_length=0)

    def parse_genes_list(self, queries: List[str]):
        """ Process a list of gene identifiers (e.g. var_genes)  and returns a list of Gene objects. """
        results = []
        not_found_genes = []
        for i, q in enumerate(queries):
            gene_obj = self.parse_gene(q, i)
            if gene_obj.biotype == "__unknown":
                not_found_genes.append(q)
            results.append(gene_obj)
        return results, not_found_genes

## MAIN functions

# Dispatch table to run appropriate parsing function depending on filetype
dispatch = {
    'H5_10x': H510xHandler.parse,
    'H5AD': H5ADHandler.parse,
    'ZARR': ZarrHandler.parse,
    'H5MU': H5MUHandler.parse,
    'LOOM': LoomHandler.parse,
    'RDS': RdsHandler.parse,
    'MEX': MexHandler.parse,
    'RAW_TEXT': TextHandler.parse,
}

def get_env(name: str, required: bool = False, default: str | None = None) -> str | None:
    value = os.getenv(name, default)
    if required and not value:
        ErrorJSON(f"Missing required environment variable: {name}")
    return value

def parse_host_string(s: str):
    if "://" not in s: s = "postgresql://" + s
    u = urlparse(s)
    # host
    if not u.hostname:
        ErrorJSON("Missing host")
    host = u.hostname

    # port
    port = None
    if u.netloc:
        parts = u.netloc.split(":")
        if len(parts) == 2:
            if parts[1].isdigit():
                port = int(parts[1])
            else:
               ErrorJSON(f"Invalid port: {parts[1]!r}")
    if port is None:
        #ErrorJSON("Missing port in --dburl (expected HOST:PORT/DB)")
        port = DEFAULT_DB_PORT # default
    
    # dbname
    dbname = u.path.lstrip("/")
    if not dbname:
        ErrorJSON("Missing dbname")

    return host, port, dbname

# Main parsing method, called by "Main" and redispatching to correct format parsing method
def parse(args):
    # Find user/password from environment variables
    user_env = get_env("POSTGRES_USER", required=True)
    pass_env = get_env("POSTGRES_PASSWORD", required=True)
   
    # Extract informations from args.dburl
    host, port, dbname = parse_host_string(args.dburl)
    
    # Connect to DB
    db = DBManager(host=host, dbname=dbname, port=port, user=user_env, password=pass_env)
    
    # Extract genes from species
    gene_db = db.get_genes_in_db_once(args.organism)

    # Organism-level scFAIR metadata (organism name, NCBITaxon, ensembl_database)
    # and the list of assemblies (used to map a guessed release to an assembly).
    organism_info = db.get_organism_info_once(args.organism)
    organism_info["assemblies"] = db.get_assemblies_once(args.organism)

    # Fetch ribosomal protein gene symbols via GO and attach to gene_db object
    ribo_set = db.get_ribo_protein_gene_names_once(args.organism, go_term=DEFAULT_RIBO_GO_TERM)

    # Create result dict
    result = {"detected_format": args.filetype, "input_path": args.f, "input_group": "", "output_path": args.output_path, "nber_rows": -1, "nber_cols": -1, "nber_not_found_genes": -1, "nber_zeros": -1, "is_count_table": -1, "is_spatial": 0, "empty_cols": -1, "empty_rows": -1, "dataset_size": -1, "metadata": [], "wait_time": 0, "messages": [], "warnings": []}

    # Create Loom file
    loom = None
    completed = False
    try:
        loom = LoomFile(args.output_path)
        result["wait_time"] = loom.open_wait_time
        
        # Attach ribo set
        loom.ribo_protein_gene_names = ribo_set
        # Attach organism-level scFAIR metadata (used by handlers + finalize)
        loom.organism_info = organism_info
        # Attach the DB handle + chosen organism so write_names_and_gene_db can
        # suggest a better organism if the wrong-organism warning triggers.
        loom.db = db
        loom.organism_id = args.organism
        if not ribo_set:
            result["warnings"].append(f"No ribosomal protein genes found for {DEFAULT_RIBO_GO_TERM} (organism_id={args.organism}). Ribosomal protein content will be reported as 0 for all cells.")
         
        # Output directory
        out_dir = Path(args.output_path).parent

        # Call the appropriate parsing function to write loom and generate stats
        handler = dispatch.get(args.filetype)
        if handler:
            stats = handler(args, args.f, out_dir, gene_db, loom, result)
        else:
            ErrorJSON(f"Unknown file type: {args.filetype}")
        
        result["warnings"].extend(loom.nonfinite_layer_warnings)

        # Finalize by writing stats
        loom.finalize(result, stats, result["nber_cols"], result["nber_rows"])
        completed = True
    finally:
        if loom is not None:
            loom.close()
            # Never leave a partially written output.loom behind (ErrorJSON exit or unexpected exception)
            if not completed:
                Path(args.output_path).unlink(missing_ok=True)
    
    # Data checks shown on asap_web's parsing page: "errors" (danger box, parsing still succeeded) and "messages" (notes).
    # "parsing_checks" tells asap_web they are here; for output.json files without it, asap_web computes them itself.
    check_errors, check_messages = parsing_check_messages(result, (organism_info or {}).get("name"))
    if check_errors:
        result["errors"] = check_errors
    result["messages"].extend(check_messages)
    result["parsing_checks"] = 1

    # Clean empty warnings
    if "warnings" in result and not result["warnings"]:
        del result["warnings"]
    # Clean empty messages
    if "messages" in result and not result["messages"]:
        del result["messages"]
    
    # Build JSON and write to output
    json_str = json.dumps(result, default=dataclass_to_json, ensure_ascii=False)
    if args.o:
        with open(os.path.join(args.o, "output.json"), "w", encoding="utf-8") as out:
            out.write(json_str)
    else:
        print(json_str)

def parsing_check_messages(result: dict, organism_name: str | None) -> tuple[list[str], list[str]]:
    """Checks of the parsed matrix shown on the parsing page: (errors, notes).

    Errors do not fail the parsing; they say which parts of the pipeline will not work. Counts left at -1 were not
    computed and are not checked. Rows are genes for every project type; columns are cells (single-cell) or samples
    (bulk), which parse does not know, hence "cells or samples".
    """
    errors: list[str] = []
    notes: list[str] = []
    n_rows = int(result.get("nber_rows", -1))
    n_cols = int(result.get("nber_cols", -1))

    if 0 <= n_rows < 3:
        errors.append("The dataset has fewer than 3 genes (rows). Many steps of the pipeline need at least 3 genes.")
    if n_cols == 0:
        errors.append("No cells or samples (columns) were read. The parsing parameters are probably wrong, in "
                      "particular the delimiter.")
    elif 0 < n_cols < 3:
        errors.append("The dataset has fewer than 3 cells or samples (columns). Many steps of the pipeline need at "
                      "least 3.")

    if int(result.get("is_count_table", -1)) == 0:
        errors.append("The original matrix contains non-integer values (floats). Many methods will NOT be available "
                      "if your original file is not a count matrix.")

    n_not_found = int(result.get("nber_not_found_genes", -1))
    if n_not_found > 0 and n_rows > 0:
        pct = round(n_not_found * 100 / n_rows, 2)
        message = f"{n_not_found} ({pct}%) genes were not found in Ensembl"
        if pct >= 5:
            errors.append(f"{message}. Did you select the right species (now {organism_name or 'unknown'})? If not, "
                          "reset the project.")
        else:
            notes.append(message)

    n_zeros = int(result.get("nber_zeros", -1))
    if n_zeros >= 0 and n_rows > 0 and n_cols > 0:
        notes.append(f"{round(n_zeros * 100 / (n_rows * n_cols), 2)}% of values are zeros")

    return errors, notes

# Validation method for organism argument
def positive_int(value):
    try:
        ivalue = int(value)
    except ValueError:
        ErrorJSON(f"--organism must be a positive integer and {value!r} is not an integer")
    if ivalue < 0:
        ErrorJSON("--organism must be a positive integer")
    return ivalue

## Helping text for default calling
custom_help = """
Parsing Mode

Options:
  -f %s             File to parse.
  -o %s             Output folder.
  --filetype %s     File type [RAW_TEXT, LOOM, H5_10x, H5AD, ZARR, H5MU, RDS, MEX]
  --header %s       The file has a header [true, false] (default: true).
  --col %s          Name Column [none, first, last] (default: first).
  --sel %s          Name of entry to load from archive or HDF5 (if multiple groups).
  --delim %s        Delimiter (default: tab).
  --organism %i     ID of the organism.
  --dburl %s        DB URL (format HOST:PORT/DB)
  --help            Show this help message and exit.
"""

def main():
    global _OUTPUT_DIR
    if '--help' in sys.argv:
        print(custom_help)
        sys.exit(0)

    parser = argparse.ArgumentParser(description='Parsing Mode Script', add_help=False)
    parser.add_argument('-f', metavar='File to parse', required=True)
    parser.add_argument('-o', metavar='Output folder', required=False)
    parser.add_argument('--filetype', metavar='File type', choices=['H5_10x', 'H5AD', 'ZARR', 'H5MU', 'LOOM', 'RDS', 'MEX', 'RAW_TEXT'], required=True)
    parser.add_argument('--header', metavar='[RAW_TEXT] Is there a header', choices=['true', 'false'], default='true', required=False)
    parser.add_argument('--col', metavar='[RAW_TEXT] Which column contains row names', choices=['none', 'first', 'last'], default='first', required=False)
    parser.add_argument('--sel', metavar='In case of multiple matrices, which one to use', default=None, required=False)
    parser.add_argument('--delim', metavar='[RAW_TEXT] Delimiter to parse columns', default=DEFAULT_TEXT_DELIM, required=False)
    parser.add_argument('--organism', metavar='Organism', type=positive_int, required=True)
    parser.add_argument('--dburl', metavar='Host URL for DB (format HOST:PORT/DB)', default=None, required=True)

    args = parser.parse_args()

    input_path = Path(args.f).resolve()
    if not input_path.is_file():
        ErrorJSON(f"Input file not found: {args.f}")
    # Determine the output directory
    output_dir = Path(args.o).resolve() if args.o else input_path.parent
    # Ensure the directory exists (handles both cases)
    output_dir.mkdir(parents=True, exist_ok=True)
    _OUTPUT_DIR = str(output_dir)
    # Set the final file path
    args.output_path = str(output_dir / LOOM_FILENAME)

    try:
        parse(args)
    except Exception as e:
        # Catch-all: unexpected errors still produce a displayed_error (the traceback goes to stderr for debugging)
        import traceback
        traceback.print_exc(file=sys.stderr)
        ErrorJSON(f"Unexpected error while parsing the file ({type(e).__name__}: {e})")

if __name__ == '__main__':
    main()