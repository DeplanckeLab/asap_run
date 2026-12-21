#!/usr/bin/env python3
"""Apply Loom /attrs/anndata_mapping when building AnnData / H5AD.

The mapping is the single source of truth for matrix roles (X / raw / layers),
index keys, obsm/varm paths, uns JSON strings (uns_json_keys), and uns HDF5
groups (uns_groups, e.g. spatial -> /attrs/spatial copied into uns/spatial).
Writers: ASAP AnndataMappingPersistService.
Spec: docs/loom-creation-spec-for-h5ad-roundtrip.md
"""

from __future__ import annotations

import html
import json
import time
from typing import Any

import h5py
import numpy as np


ATTR_NAME = "anndata_mapping"
ATTR_PATH = f"/attrs/{ATTR_NAME}"
LOOM_LOCK_MAX_WAIT = 14400  # s: as the pipeline scripts, wait up to 4 h for a job writing the project Loom


def open_loom_read(loom_file: str, max_wait: int = LOOM_LOCK_MAX_WAIT) -> h5py.File:
    """Open a Loom for reading; while a job writes it (HDF5 exclusive lock, errno 11), retry every second, up to
    max_wait seconds. Each read keeps HDF5's shared lock, so no job writes the file while it is open: unlike the
    pipeline steps, the export reopens the Loom several times and reads groups that writers change."""
    waited = 0
    while True:
        try:
            return h5py.File(loom_file, "r")
        except OSError as e:
            text = str(e).lower()
            if not ("errno = 11" in text or "temporarily unavailable" in text) or waited >= max_wait:
                if waited:
                    raise OSError(f"Could not open {loom_file!r} after {waited}s (locked by another job): {e}") from e
                raise
            if waited % 60 == 0:
                print(f"Waiting for the lock of {loom_file} (a job writes it)...", flush=True)
            time.sleep(1)
            waited += 1


def _decode_scalar(raw: Any) -> Any:
    if isinstance(raw, (bytes, bytearray, np.bytes_)):
        return bytes(raw).decode("utf-8")
    if isinstance(raw, np.ndarray):
        if raw.shape == ():
            return _decode_scalar(raw.item())
        if raw.ndim == 1 and raw.size == 1:
            return _decode_scalar(raw[0])
        return [_decode_scalar(v) for v in raw.tolist()]
    if isinstance(raw, np.generic):
        return raw.item()
    return raw


def _decode_attr_values(raw):
    a = np.asanyarray(raw)
    scalar = a.ndim == 0
    if scalar:
        a = np.reshape(a, (1,))
    if a.size and (np.issubdtype(a.dtype, np.number) or np.issubdtype(a.dtype, np.bool_)):
        return raw
    out = []
    for x in a.ravel():
        if x is None:
            out.append("")
        elif isinstance(x, (bytes, bytearray, np.bytes_)):
            out.append(html.unescape(bytes(x).decode("utf-8")))
        else:
            out.append(html.unescape(str(x)))
    result = np.array(out, dtype=object).reshape(a.shape)
    return result[0] if scalar else result


def load_anndata_mapping(loom_file: str) -> dict[str, Any]:
    """Load /attrs/anndata_mapping JSON from a Loom file. Raises if missing/invalid."""
    with open_loom_read(loom_file) as hf:
        raw = None
        if "attrs" in hf and ATTR_NAME in hf["attrs"]:
            raw = hf["attrs"][ATTR_NAME][()]
        elif ATTR_NAME in hf.attrs:
            raw = hf.attrs[ATTR_NAME]
        if raw is None:
            raise ValueError(
                f"Loom is missing {ATTR_PATH}. Refresh anndata_mapping before export."
            )
        text = _decode_scalar(raw)
        if not isinstance(text, str):
            text = str(text)
        try:
            mapping = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{ATTR_PATH} is not valid JSON: {exc}") from exc
        if not isinstance(mapping, dict):
            raise ValueError(f"{ATTR_PATH} must be a JSON object")
        if not mapping.get("x_path"):
            raise ValueError(f"{ATTR_PATH} is missing required key x_path")
        return mapping


def resolve_dataset(hf: h5py.File, path: str):
    p = path if path.startswith("/") else f"/{path}"
    if p not in hf:
        raise ValueError(f"Mapped loom path not found: {path}")
    node = hf[p]
    if not isinstance(node, h5py.Dataset):
        raise ValueError(f"Mapped loom path is not a dataset: {path}")
    return node


def read_matrix_csr_cells_by_genes(dataset, start: int | None = None, end: int | None = None):
    """Read loom genes x cells (slice) as cells x genes float32 CSR."""
    from scipy import sparse

    if start is None and end is None:
        block = dataset[:, :]
    else:
        block = dataset[:, start:end]
    if hasattr(block, "toarray"):
        block = block.toarray()
    block = np.asarray(block, dtype=np.float32, order="C")
    # Same arrays as csr_matrix(block.T), which reads the block column-wise: 2-4x slower, worst for 1024 or 2048 cells.
    return sparse.csc_matrix(block).T


def _as_1d_strings(values) -> list[str]:
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D names, got shape {arr.shape}")
    out: list[str] = []
    for v in arr:
        if isinstance(v, (bytes, bytearray)):
            out.append(html.unescape(v.decode("utf-8", errors="replace")))
        else:
            out.append(html.unescape(str(v)))
    return out


def _pandas_index_name_for_h5ad(h5ad_index_key: str | None) -> str | None:
    """Map anndata_mapping h5ad_*_index_key to pandas Index.name for AnnData write.

    AnnData stores an unnamed index as the dataset ``_index`` (CellXGene default).
    A non-``_index`` name becomes that dataset name and must then appear in
    column-order for ASAP scFAIR checks.
    """
    key = (h5ad_index_key or "_index").strip() or "_index"
    if key == "_index":
        return None
    return key


def unique_var_index(values: list[str]) -> tuple[list[str], int]:
    """Var index made unique the way AnnData's var_names_make_unique does (later repeats get -1, -2, ...).

    A loom's Accession is not unique when several genes map to one Ensembl ID or when several genes are not found
    (all "__unknown"); AnnData needs a unique var index. Returns the unique values and how many were renamed.
    """
    import pandas as pd
    from anndata.utils import make_index_unique

    index = pd.Index(values)
    if index.is_unique:
        return list(values), 0
    unique = make_index_unique(index)
    return list(unique), int((unique != index).sum())


# Columns the scFAIR / CELLxGENE schema types as bool (schema.md: numpy bool). A Loom stores them as "True" / "False"
# strings, which the export would otherwise write as categorical strings.
SCHEMA_BOOL_COLUMNS = {"obs": ("is_primary_data",), "var": ("feature_is_filtered",)}
_TRUE_STRINGS = {"true", "1", "t", "yes"}
_FALSE_STRINGS = {"false", "0", "f", "no"}


def schema_bools_to_numpy(frame, columns) -> list[str]:
    """Write the schema's bool columns of frame (obs or var) as numpy bool. A column is converted only when every
    value reads as true or false; otherwise it is left as it is, and the scFAIR check reports its values.
    Returns the converted column names."""
    converted = []
    for column in columns:
        if column not in frame.columns or frame[column].dtype == bool:
            continue
        text = frame[column].astype(str).str.strip().str.lower()
        if not text.isin(_TRUE_STRINGS | _FALSE_STRINGS).all():
            continue
        frame[column] = text.isin(_TRUE_STRINGS).to_numpy(dtype=bool)
        converted.append(column)
    return converted


def build_obs_var_obsm_varm(hf: h5py.File, mapping: dict[str, Any], n_genes: int, n_cells: int,
                            warnings: list[str] | None = None):
    """Build obs/var/obsm/varm from mapping (+ 1D attrs under obs_path/var_path).

    A repeated var index (Accession) is made unique, the loom's own values kept in var[var_index_key], and a
    warning appended to `warnings` when given.
    """
    import pandas as pd

    obs_path = mapping.get("obs_path") or "/col_attrs"
    var_path = mapping.get("var_path") or "/row_attrs"
    obs_index_key = mapping.get("obs_index_key") or "CellID"
    var_index_key = mapping.get("var_index_key") or "Accession"
    h5ad_obs_index_key = mapping.get("h5ad_obs_index_key") or "_index"
    h5ad_var_index_key = mapping.get("h5ad_var_index_key") or "_index"
    obsm_map = mapping.get("obsm") if isinstance(mapping.get("obsm"), dict) else {}
    varm_map = mapping.get("varm") if isinstance(mapping.get("varm"), dict) else {}
    categoricals = mapping.get("categoricals") if isinstance(mapping.get("categoricals"), dict) else {}

    obs_group = hf[obs_path] if obs_path in hf else None
    var_group = hf[var_path] if var_path in hf else None
    if obs_group is None:
        raise ValueError(f"Mapped obs_path not found: {obs_path}")
    if var_group is None:
        raise ValueError(f"Mapped var_path not found: {var_path}")

    if obs_index_key not in obs_group:
        raise ValueError(f"Loom is missing {obs_path}/{obs_index_key} (obs index)")
    if var_index_key not in var_group:
        raise ValueError(f"Loom is missing {var_path}/{var_index_key} (var index)")

    obs_index = _as_1d_strings(_decode_attr_values(obs_group[obs_index_key][()]))
    var_index = _as_1d_strings(_decode_attr_values(var_group[var_index_key][()]))
    if len(obs_index) != n_cells:
        raise ValueError(f"{obs_index_key} length {len(obs_index)} != n_cells {n_cells}")
    if len(var_index) != n_genes:
        raise ValueError(f"{var_index_key} length {len(var_index)} != n_genes {n_genes}")
    loom_var_index = var_index
    var_index, n_renamed = unique_var_index(var_index)

    # _index is AnnData-reserved (H5AD index dataset name); loom often has a redundant copy.
    reserved_obs = {obs_index_key, "obs_names", "cell_names", "CellName", "_index"}
    # gene_ids is kept (unless it is the index itself): it is not always a copy of the var index.
    reserved_var = {var_index_key, "var_names", "_index"}
    mapped_obsm_paths = {str(p) for p in obsm_map.values()}
    mapped_varm_paths = {str(p) for p in varm_map.values()}

    obs_data: dict[str, Any] = {}
    for key in obs_group.keys():
        path = f"{obs_path}/{key}"
        if key in reserved_obs or path in mapped_obsm_paths:
            continue
        vals = np.asarray(_decode_attr_values(obs_group[key][()]))
        if vals.ndim == 2:
            # Unmapped 2D col attr: only include if listed in obsm map.
            continue
        if vals.ndim != 1:
            raise ValueError(f"Unsupported {path} ndim={vals.ndim}")
        obs_data[key] = vals

    var_data: dict[str, Any] = {}
    for key in var_group.keys():
        path = f"{var_path}/{key}"
        if key in reserved_var or path in mapped_varm_paths:
            continue
        vals = np.asarray(_decode_attr_values(var_group[key][()]))
        if vals.ndim != 1:
            continue
        var_data[key] = vals

    if n_renamed:
        # The index no longer equals the loom's IDs: keep those as a column (e.g. var["Accession"]).
        var_data[var_index_key] = np.asarray(loom_var_index, dtype=object)
        repeated = sorted({v for v, u in zip(loom_var_index, var_index) if v != u})
        message = (
            f"{n_renamed} of {n_genes} genes repeat a {var_index_key} value of another gene (e.g. "
            f"{', '.join(repeated[:3])}): the H5AD gene index (var_names) was made unique by adding -1, -2, ... "
            f"to the repeats, as AnnData's var_names_make_unique does; the loom's values are kept in "
            f"var['{var_index_key}']."
        )
        print(f"WARNING: {message}", flush=True)
        if warnings is not None:
            warnings.append(message)

    # Loom supplies values via obs_index_key/var_index_key; H5AD index dataset
    # names come from h5ad_*_index_key (default _index, matching CellXGene).
    obs = pd.DataFrame(
        obs_data,
        index=pd.Index(obs_index, name=_pandas_index_name_for_h5ad(h5ad_obs_index_key)),
    )
    var = pd.DataFrame(
        var_data,
        index=pd.Index(var_index, name=_pandas_index_name_for_h5ad(h5ad_var_index_key)),
    )

    for key, cat_meta in categoricals.items():
        if key not in obs.columns and key not in var.columns:
            continue
        cats = cat_meta.get("categories") if isinstance(cat_meta, dict) else None
        ordered = bool(cat_meta.get("ordered")) if isinstance(cat_meta, dict) else False
        if not cats:
            continue
        target = obs if key in obs.columns else var
        target[key] = pd.Categorical(target[key].astype(str), categories=[str(c) for c in cats], ordered=ordered)

    # After the categoricals: a bool column the mapping lists as categorical is still written as bool.
    schema_bools_to_numpy(obs, SCHEMA_BOOL_COLUMNS["obs"])
    schema_bools_to_numpy(var, SCHEMA_BOOL_COLUMNS["var"])

    obsm: dict[str, np.ndarray] = {}
    for key, path in obsm_map.items():
        ds = resolve_dataset(hf, str(path))
        arr = np.asarray(ds[()])
        if arr.ndim != 2:
            raise ValueError(f"obsm[{key}] at {path} must be 2D, got ndim={arr.ndim}")
        if arr.shape[0] == n_cells:
            obsm[str(key)] = arr
        elif arr.shape[1] == n_cells:
            obsm[str(key)] = arr.T
        else:
            raise ValueError(
                f"obsm[{key}] at {path} shape {arr.shape} does not match n_cells={n_cells}"
            )

    varm: dict[str, np.ndarray] = {}
    for key, path in varm_map.items():
        ds = resolve_dataset(hf, str(path))
        arr = np.asarray(ds[()])
        if arr.ndim != 2:
            raise ValueError(f"varm[{key}] at {path} must be 2D, got ndim={arr.ndim}")
        if arr.shape[0] == n_genes:
            varm[str(key)] = arr
        elif arr.shape[1] == n_genes:
            varm[str(key)] = arr.T
        else:
            raise ValueError(
                f"varm[{key}] at {path} shape {arr.shape} does not match n_genes={n_genes}"
            )

    return obs, var, obsm, varm


def matrix_shape(hf: h5py.File, path: str) -> tuple[int, int]:
    ds = resolve_dataset(hf, path)
    if ds.ndim != 2:
        raise ValueError(f"Matrix at {path} must be 2D, got shape {ds.shape}")
    return int(ds.shape[0]), int(ds.shape[1])


def mapping_uns_groups(mapping: dict[str, Any] | None) -> dict[str, str]:
    """uns key -> loom path from mapping['uns_groups'] (e.g. spatial -> /attrs/spatial)."""
    if not isinstance(mapping, dict):
        return {}
    raw = mapping.get("uns_groups")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("anndata_mapping['uns_groups'] must be an object of uns_key -> loom path")
    out: dict[str, str] = {}
    for uns_key, loom_path in raw.items():
        key = str(uns_key).strip()
        path = str(loom_path).strip()
        if not key or not path:
            raise ValueError(
                f"anndata_mapping['uns_groups'] has an empty entry {uns_key!r} -> {loom_path!r}"
            )
        if not path.startswith("/"):
            path = f"/attrs/{path}"
        out[key] = path
    return out


def copy_loom_attrs_to_uns(loom_file: str, adata, mapping: dict[str, Any] | None = None) -> int:
    """Copy loom /attrs datasets into adata.uns as decoded scalars / JSON text.

    Keys listed in mapping['uns_json_keys'] (e.g. analysis_pipeline) stay as JSON
    strings. Expanding them to nested dicts breaks anndata write_elem on typical
    pipeline payloads (list-of-dicts with nulls / mixed parameter value types:
    "Can't implicitly convert non-string objects to strings"). Consumers that
    need structure should json.loads the string.

    HDF5 groups under /attrs must be listed in mapping['uns_groups'] and are
    copied later by copy_loom_attr_groups_to_h5ad_uns (scFAIR uns/spatial).
    """
    group_keys = set(mapping_uns_groups(mapping))
    n = 0
    with open_loom_read(loom_file) as hf:
        if "attrs" not in hf:
            return 0
        for key in hf["attrs"].keys():
            if key in group_keys:
                continue
            node = hf["attrs"][key]
            if isinstance(node, h5py.Group):
                raise ValueError(
                    f"Loom /attrs/{key} is an HDF5 group but is not listed in "
                    "anndata_mapping['uns_groups']. Declare it there "
                    "(e.g. spatial -> /attrs/spatial) so it is copied into uns "
                    "as a group, not read as a scalar."
                )
            raw = node[()]
            adata.uns[key] = _decode_scalar(raw)
            n += 1
    if n:
        print(f"Copied {n} loom /attrs keys into uns", flush=True)
    return n


def _add_anndata_encoding_attrs(node) -> None:
    """Tag a copied loom group tree with anndata encoding attrs (else read_h5ad warns OldFormatWarning)."""

    def _tag(obj) -> None:
        if "encoding-type" in obj.attrs:
            return
        if isinstance(obj, h5py.Group):
            enc, ver = "dict", "0.1.0"
        elif obj.dtype.kind in ("S", "O", "U"):
            enc, ver = ("string", "0.2.0") if obj.shape == () else ("string-array", "0.2.0")
        else:
            enc, ver = ("numeric-scalar", "0.2.0") if obj.shape == () else ("array", "0.2.0")
        obj.attrs["encoding-type"] = enc
        obj.attrs["encoding-version"] = ver

    _tag(node)
    if isinstance(node, h5py.Group):
        node.visititems(lambda _name, obj: _tag(obj))


def copy_loom_attr_groups_to_h5ad_uns(
    loom_file: str,
    h5ad,
    mapping: dict[str, Any] | None = None,
) -> int:
    """Copy mapping['uns_groups'] loom HDF5 groups into h5ad uns.

    scFAIR v7.1.0 stores Visium metadata as uns/spatial (is_single, library
    images, scalefactors). That tree lives at /attrs/spatial on Loom and must
    stay a group, not a JSON string.
    """
    groups = mapping_uns_groups(mapping)
    if not groups:
        return 0

    close_dst = not isinstance(h5ad, h5py.File)
    dst = h5ad if isinstance(h5ad, h5py.File) else h5py.File(h5ad, "a")
    n = 0
    try:
        with open_loom_read(loom_file) as src:
            if "uns" not in dst:
                uns = dst.create_group("uns")
                uns.attrs["encoding-type"] = "dict"
                uns.attrs["encoding-version"] = "0.1.0"
            else:
                uns = dst["uns"]
            for uns_key, loom_path in groups.items():
                if loom_path not in src:
                    raise ValueError(
                        f"anndata_mapping['uns_groups'][{uns_key!r}]={loom_path!r} "
                        "is missing in the loom"
                    )
                node = src[loom_path]
                if not isinstance(node, h5py.Group):
                    raise ValueError(
                        f"anndata_mapping['uns_groups'][{uns_key!r}]={loom_path!r} "
                        f"must be an HDF5 group (scFAIR uns/{uns_key}), not a dataset"
                    )
                if uns_key in uns:
                    del uns[uns_key]
                src.copy(node, uns, name=uns_key)
                _add_anndata_encoding_attrs(uns[uns_key])
                n += 1
                print(
                    f"Copied loom {loom_path} group into uns/{uns_key} "
                    f"(anndata_mapping uns_groups)",
                    flush=True,
                )
        return n
    finally:
        if close_dst:
            dst.close()



def _is_nullable_string_dtype(dtype) -> bool:
    import pandas as pd

    return isinstance(dtype, pd.StringDtype)


def use_legacy_string_encoding(frame) -> None:
    """Cast a DataFrame's string index/columns/categories to object dtype, in place.

    pandas 3 infers the nullable ``str`` dtype for text, which anndata writes as
    ``nullable-string-array`` groups (unreadable by anndata < 0.11 and most non-Python
    readers). object dtype keeps the legacy ``string-array`` encoding. Columns holding
    missing values stay nullable: an object column with NaN cannot be written as strings.
    """
    import pandas as pd

    if frame is None:
        return
    if _is_nullable_string_dtype(frame.index.dtype) and not frame.index.hasnans:
        frame.index = pd.Index(frame.index, dtype=object, name=frame.index.name)
    for col in list(frame.columns):
        s = frame[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            cats = s.cat.categories
            if _is_nullable_string_dtype(cats.dtype):
                frame[col] = s.cat.rename_categories(pd.Index(cats, dtype=object))
        elif _is_nullable_string_dtype(s.dtype) and not s.isna().any():
            frame[col] = s.astype(object)


def use_legacy_string_encoding_adata(adata) -> None:
    """Apply use_legacy_string_encoding to obs, var and raw.var before writing an h5ad."""
    use_legacy_string_encoding(adata.obs)
    use_legacy_string_encoding(adata.var)
    if adata.raw is not None:
        use_legacy_string_encoding(adata.raw.var)


# schema.md raw.var: feature_is_filtered MUST NOT be in raw.var; the other feature_* columns of var are required there.
RAW_VAR_EXCLUDED_COLUMNS = ("feature_is_filtered",)


def raw_var_frame(var_df):
    """raw.var for a raw.X holding the same genes as X: the var index and var's feature_* columns (feature_biotype,
    feature_length, feature_name, feature_reference, feature_type, feature_chromosome, ...), with the same values,
    but feature_is_filtered, which the schema forbids there. Other var columns stay on var only."""
    columns = [c for c in var_df.columns if str(c).startswith("feature_") and c not in RAW_VAR_EXCLUDED_COLUMNS]
    return var_df[columns].copy()


def index_only_var_frame(var_df):
    """Kept for older callers: raw.var is now raw_var_frame (the scFAIR check requires the feature_* columns)."""
    return raw_var_frame(var_df)


def apply_mapping_matrices_to_adata(adata, loom_file: str, mapping: dict[str, Any]) -> None:
    """Replace adata.X / raw / layers according to anndata_mapping (after a naive read_loom)."""
    import anndata as ad

    x_path = str(mapping["x_path"])
    raw_x_path = mapping.get("raw_x_path")
    raw_x_path = str(raw_x_path) if raw_x_path else None
    layers_map = mapping.get("layers") if isinstance(mapping.get("layers"), dict) else {}

    with open_loom_read(loom_file) as hf:
        n_genes, n_cells = matrix_shape(hf, x_path)
        if adata.n_obs != n_cells or adata.n_vars != n_genes:
            # read_loom used /matrix shape; remap if x_path differs but dims match loom.
            n_genes_m, n_cells_m = matrix_shape(hf, "/matrix") if "/matrix" in hf else (n_genes, n_cells)
            if adata.n_obs != n_cells_m or adata.n_vars != n_genes_m:
                raise ValueError(
                    f"AnnData shape {adata.shape} does not match loom matrices "
                    f"(x_path={x_path} -> cells={n_cells}, genes={n_genes})"
                )
            n_genes, n_cells = n_genes_m, n_cells_m

        X = read_matrix_csr_cells_by_genes(resolve_dataset(hf, x_path))
        if X.shape != (n_cells, n_genes) and X.shape == (adata.n_obs, adata.n_vars):
            pass
        elif X.shape != (adata.n_obs, adata.n_vars):
            # Prefer mapped X even when naive read_loom used /matrix of same dims.
            if X.shape[0] != adata.n_obs or X.shape[1] != adata.n_vars:
                raise ValueError(
                    f"Mapped X from {x_path} has shape {X.shape}, expected {adata.shape}"
                )

        adata.X = X

        new_layers: dict[str, Any] = {}
        used = {x_path}
        if raw_x_path:
            used.add(raw_x_path)
            raw_X = read_matrix_csr_cells_by_genes(resolve_dataset(hf, raw_x_path))
            if raw_X.shape != adata.X.shape:
                raise ValueError(
                    f"raw_x_path {raw_x_path} shape {raw_X.shape} != X shape {adata.X.shape}"
                )
            # raw.var: the var index and its feature_* columns but feature_is_filtered (schema.md).
            adata.raw = ad.AnnData(X=raw_X, var=raw_var_frame(adata.var))

        for layer_name, layer_path in layers_map.items():
            layer_path = str(layer_path)
            if layer_path in used:
                continue
            layer_X = read_matrix_csr_cells_by_genes(resolve_dataset(hf, layer_path))
            if layer_X.shape != adata.X.shape:
                raise ValueError(
                    f"layers[{layer_name}] at {layer_path} shape {layer_X.shape} "
                    f"!= X shape {adata.X.shape}"
                )
            new_layers[str(layer_name)] = layer_X

        adata.layers.clear()
        for k, v in new_layers.items():
            adata.layers[k] = v

    print(
        f"Applied anndata_mapping matrices: X={x_path}"
        + (f" raw={raw_x_path}" if raw_x_path else "")
        + f" layers={list(new_layers.keys())}",
        flush=True,
    )


def apply_mapping_embeddings_to_adata(adata, loom_file: str, mapping: dict[str, Any]) -> None:
    """Set obsm/varm from mapping paths (overrides naive read_loom placement)."""
    with open_loom_read(loom_file) as hf:
        n_genes = int(adata.n_vars)
        n_cells = int(adata.n_obs)
        _obs, _var, obsm, varm = build_obs_var_obsm_varm(hf, mapping, n_genes, n_cells)

    # Keep obs/var from read_loom (already UTF-8 recovered); only refresh embeddings.
    adata.obsm.clear()
    for k, v in obsm.items():
        adata.obsm[k] = v
    if hasattr(adata, "varm"):
        adata.varm.clear()
        for k, v in varm.items():
            adata.varm[k] = v

    # Apply categoricals onto existing columns when declared.
    categoricals = mapping.get("categoricals") if isinstance(mapping.get("categoricals"), dict) else {}
    if categoricals:
        import pandas as pd

        for key, cat_meta in categoricals.items():
            cats = cat_meta.get("categories") if isinstance(cat_meta, dict) else None
            ordered = bool(cat_meta.get("ordered")) if isinstance(cat_meta, dict) else False
            if not cats:
                continue
            if key in adata.obs.columns:
                adata.obs[key] = pd.Categorical(
                    adata.obs[key].astype(str),
                    categories=[str(c) for c in cats],
                    ordered=ordered,
                )
            elif key in adata.var.columns:
                adata.var[key] = pd.Categorical(
                    adata.var[key].astype(str),
                    categories=[str(c) for c in cats],
                    ordered=ordered,
                )
    schema_bools_to_numpy(adata.obs, SCHEMA_BOOL_COLUMNS["obs"])
    schema_bools_to_numpy(adata.var, SCHEMA_BOOL_COLUMNS["var"])

    print(
        f"Applied anndata_mapping embeddings: obsm={list(obsm.keys())} varm={list(varm.keys())}",
        flush=True,
    )


def reindex_from_mapping(adata, loom_file: str, mapping: dict[str, Any]) -> None:
    """Ensure obs/var index values match the loom mapping; H5AD names use h5ad_* keys."""
    import pandas as pd

    obs_index_key = mapping.get("obs_index_key") or "CellID"
    var_index_key = mapping.get("var_index_key") or "Accession"
    h5ad_obs_index_key = mapping.get("h5ad_obs_index_key") or "_index"
    h5ad_var_index_key = mapping.get("h5ad_var_index_key") or "_index"
    obs_path = mapping.get("obs_path") or "/col_attrs"
    var_path = mapping.get("var_path") or "/row_attrs"

    with open_loom_read(loom_file) as hf:
        obs_ds = resolve_dataset(hf, f"{obs_path}/{obs_index_key}")
        var_ds = resolve_dataset(hf, f"{var_path}/{var_index_key}")
        obs_index = _as_1d_strings(_decode_attr_values(obs_ds[()]))
        var_index = _as_1d_strings(_decode_attr_values(var_ds[()]))

    if len(obs_index) != adata.n_obs:
        raise ValueError(f"{obs_index_key} length {len(obs_index)} != n_obs {adata.n_obs}")
    if len(var_index) != adata.n_vars:
        raise ValueError(f"{var_index_key} length {len(var_index)} != n_vars {adata.n_vars}")

    adata.obs_names = pd.Index(
        obs_index, name=_pandas_index_name_for_h5ad(h5ad_obs_index_key)
    )
    adata.var_names = pd.Index(
        var_index, name=_pandas_index_name_for_h5ad(h5ad_var_index_key)
    )
    if obs_index_key in adata.obs.columns:
        adata.obs.drop(columns=[obs_index_key], inplace=True)
    if var_index_key in adata.var.columns:
        adata.var.drop(columns=[var_index_key], inplace=True)


def apply_anndata_mapping(adata, loom_file: str, mapping: dict[str, Any] | None = None) -> dict[str, Any]:
    """Full post-read_loom application of anndata_mapping. Returns the mapping used."""
    mapping = mapping or load_anndata_mapping(loom_file)
    reindex_from_mapping(adata, loom_file, mapping)
    apply_mapping_matrices_to_adata(adata, loom_file, mapping)
    apply_mapping_embeddings_to_adata(adata, loom_file, mapping)
    copy_loom_attrs_to_uns(loom_file, adata, mapping)
    return mapping
