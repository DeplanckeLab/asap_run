"""AnnData stores that are not .h5ad files, read through the h5py interface of the .h5ad readers.

preparse.v8.py and parse.v8.py read an .h5ad file with h5py: groups (keys, "a/b" and "/a/b" paths, attrs) and
datasets (shape, dtype, slicing). This module gives the same interface for two other containers, so that their
H5AD code reads them unchanged:

- an AnnData-Zarr store archived as one .zarr.zip file (Zarr format 2 or 3), read with zarr-python;
- the RNA modality of a MuData .h5mu file (MuDataRnaView): X, var, varm, varp, layers, raw and obsp of mod['rna'],
  with the global obs columns plus the mod['rna'].obs columns as cell metadata, the global obsm plus the
  mod['rna'].obsm embeddings and the global uns plus mod['rna'].uns (the global element wins on a name clash).
  ASAP projects hold one expression matrix: the other modalities (ATAC) are not imported.

Code that tests node types uses is_group / is_dataset, which accept h5py nodes and the nodes of this module.
"""

from __future__ import annotations

import os
import sys
import warnings
import zipfile
from typing import Any, Iterator

import h5py
import numpy as np

# zarr-python 3 sits outside site-packages in the asap_run image: anndata 0.11 imports zarr whenever it can find it
# and expects the zarr 2 API, so a zarr 3 in site-packages would break "import anndata" (and scanpy).
ZARR_PATH_ENV = "ASAP_ZARR_PATH"
DEFAULT_ZARR_PATH = "/opt/zarr3"
ZARR_V2_ROOT_FILE = ".zgroup"
ZARR_V3_ROOT_FILE = "zarr.json"
RNA_MODALITY = "rna"

_ZARR: Any = None


class StoreError(Exception):
    """The file cannot be read as an AnnData store; the message is shown to the user."""


class Group:
    """Base class of the h5py.Group-like nodes of this module. Subclasses implement keys() and _child(name)."""

    name = "/"
    attrs: dict = {}

    def keys(self) -> list[str]:
        raise NotImplementedError

    def _child(self, key: str) -> Any:
        """The direct child `key`, or None."""
        raise NotImplementedError

    def _root(self) -> "Group":
        return self

    def _resolve(self, path: str) -> Any:
        node: Any = self._root() if str(path).startswith("/") else self
        parts = [p for p in str(path).split("/") if p and p != "."]
        for i, part in enumerate(parts):
            if isinstance(node, h5py.Group):
                rest = "/".join(parts[i:])
                return node[rest] if rest in node else None
            if not isinstance(node, Group):
                return None
            node = node._child(part)
            if node is None:
                return None
        return node

    def __contains__(self, path: str) -> bool:
        return self._resolve(path) is not None

    def __getitem__(self, path: str) -> Any:
        node = self._resolve(path)
        if node is None:
            raise KeyError(f"{path!r} not found in {self.name}")
        return node

    def get(self, path: str, default: Any = None) -> Any:
        node = self._resolve(path)
        return default if node is None else node

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def __len__(self) -> int:
        return len(self.keys())

    def items(self) -> list[tuple[str, Any]]:
        return [(k, self[k]) for k in self.keys()]

    def values(self) -> list[Any]:
        return [self[k] for k in self.keys()]

    def __bool__(self) -> bool:
        return True

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name}>"


class Dataset:
    """Base class of the h5py.Dataset-like nodes of this module."""

    name = ""
    attrs: dict = {}
    shape: tuple = ()
    dtype: np.dtype = np.dtype(float)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape)) if self.shape else 1

    def __len__(self) -> int:
        if not self.shape:
            raise TypeError("len() of a scalar dataset")
        return int(self.shape[0])

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        arr = np.asarray(self[()])
        return arr.astype(dtype) if dtype is not None else arr

    def __bool__(self) -> bool:
        return True

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name} shape={self.shape} dtype={self.dtype}>"


def is_group(node: Any) -> bool:
    return isinstance(node, (h5py.Group, Group))


def is_dataset(node: Any) -> bool:
    return isinstance(node, (h5py.Dataset, Dataset))


def _like_h5py(value: Any) -> Any:
    """Values as h5py returns them: strings as an object array (numpy StringDType from zarr 3), a scalar for a
    0-d read."""
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "T":
            value = value.astype(object)
        if value.ndim == 0:
            return value[()]
    return value


def _decode(value: Any) -> Any:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", "replace")
    return value


def _str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (str, bytes)):
        value = [value]
    return [str(_decode(v)) for v in value]


# ---------------------------------------------------------------------------------------------------------------------
# AnnData-Zarr (.zarr.zip)


def zarr_module() -> Any:
    """zarr-python, imported on first use (from site-packages, else from $ASAP_ZARR_PATH / /opt/zarr3)."""
    global _ZARR
    if _ZARR is None:
        try:
            import zarr  # noqa: PLC0415
        except ImportError:
            extra = os.environ.get(ZARR_PATH_ENV, DEFAULT_ZARR_PATH)
            if extra and os.path.isdir(extra) and extra not in sys.path:
                sys.path.append(extra)
            try:
                import zarr  # noqa: PLC0415
            except ImportError as exc:
                raise StoreError("Reading an AnnData-Zarr store needs the zarr Python package, which is not "
                                 "installed in this ASAP release.") from exc
        # zarr reports format and codec notes as Python warnings; they would reach the upload page through stderr.
        warnings.filterwarnings("ignore", module=r"zarr(\.|$)")
        warnings.filterwarnings("ignore", module=r"numcodecs(\.|$)")
        _ZARR = zarr
    return _ZARR


def zarr_zip_layout(path: str) -> dict | None:
    """Where the Zarr store sits in a ZIP archive: {"prefix": "" (archive root) or "<folder>" (the only top-level
    folder), "zarr_format": 2 or 3}. None when the file is not a ZIP archive holding a Zarr store."""
    try:
        if not zipfile.is_zipfile(path):
            return None
        with zipfile.ZipFile(path) as archive:
            names = {n.rstrip("/") for n in archive.namelist()}
    except (OSError, zipfile.BadZipFile):
        return None

    def fmt(prefix: str) -> int | None:
        base = f"{prefix}/" if prefix else ""
        if base + ZARR_V3_ROOT_FILE in names:
            return 3
        if base + ZARR_V2_ROOT_FILE in names:
            return 2
        return None

    if fmt("") is not None:
        return {"prefix": "", "zarr_format": fmt("")}
    tops = {n.split("/", 1)[0] for n in names if n}
    if len(tops) == 1:
        top = next(iter(tops))
        if fmt(top) is not None:
            return {"prefix": top, "zarr_format": fmt(top)}
    return None


class ZarrGroup(Group):
    def __init__(self, zgroup: Any, name: str, root: "ZarrGroup | None" = None) -> None:
        self._z = zgroup
        self.name = name
        self._root_group = root if root is not None else self
        self.attrs = {k: v for k, v in dict(zgroup.attrs).items()}
        self._children: dict[str, Any] = {}

    def _root(self) -> Group:
        return self._root_group

    def keys(self) -> list[str]:
        return sorted(self._z.keys())  # h5py lists children by name

    def _child(self, key: str) -> Any:
        if key in self._children:
            return self._children[key]
        zarr = zarr_module()
        if key not in self._z:
            return None
        node = self._z[key]
        path = f"{self.name.rstrip('/')}/{key}"
        if isinstance(node, zarr.Group):
            child: Any = ZarrGroup(node, path, self._root_group)
        else:
            child = ZarrDataset(node, path)
        self._children[key] = child
        return child


class ZarrDataset(Dataset):
    def __init__(self, zarray: Any, name: str) -> None:
        self._z = zarray
        self.name = name
        self.attrs = {k: v for k, v in dict(zarray.attrs).items()}
        self.shape = tuple(int(s) for s in zarray.shape)
        dtype = np.dtype(zarray.dtype) if not isinstance(zarray.dtype, np.dtype) else zarray.dtype
        self.dtype = np.dtype(object) if dtype.kind == "T" else dtype

    def __getitem__(self, sel: Any) -> Any:
        if isinstance(sel, tuple) and len(sel) == 0 and self.shape:
            sel = Ellipsis
        return _like_h5py(self._z[sel])


class ZarrAnnData(ZarrGroup):
    """Root group of an AnnData-Zarr store in a ZIP archive; a context manager that closes the archive."""

    def __init__(self, path: str) -> None:
        layout = zarr_zip_layout(path)
        if layout is None:
            raise StoreError("This ZIP archive holds no Zarr store: no .zgroup (Zarr format 2) or zarr.json (Zarr "
                             "format 3) at its root. Zip the content of the .zarr folder, not the folder.")
        zarr = zarr_module()
        major = int(str(zarr.__version__).split(".")[0])
        if layout["zarr_format"] == 3 and major < 3:
            raise StoreError(f"This store is in Zarr format 3, which needs zarr-python 3 (installed: zarr "
                             f"{zarr.__version__}). Write it in Zarr format 2, or upload an .h5ad file.")
        self.layout = layout
        self.notes: list[str] = []
        if layout["prefix"]:
            self.notes.append(f"The Zarr store is in the folder {layout['prefix']}/ of the ZIP archive, not at its "
                              "root; it was read from there.")
        store = zarr.storage.ZipStore(path, mode="r")
        try:
            kwargs = {"path": layout["prefix"]} if layout["prefix"] else {}
            zroot = zarr.open_group(store=store, mode="r", **kwargs)
        except Exception:
            store.close()
            raise
        self._store = store
        super().__init__(zroot, "/")
        encoding = _decode(self.attrs.get("encoding-type"))
        missing = [k for k in ("X", "obs", "var") if k not in self._z]
        if encoding not in (None, "anndata") or missing:
            found = ", ".join(self.keys()) or "nothing"
            self.close()
            raise StoreError(f"This Zarr store is not an AnnData store (encoding-type {encoding!r}; missing "
                             f"{', '.join(missing) or 'nothing'}; found {found}). ASAP reads one AnnData written by "
                             "anndata.write_zarr, e.g. not a SpatialData store.")

    def close(self) -> None:
        if getattr(self, "_store", None) is not None:
            self._store.close()
            self._store = None

    def __enter__(self) -> "ZarrAnnData":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def open_zarr_anndata(path: str) -> ZarrAnnData:
    return ZarrAnnData(path)


# ---------------------------------------------------------------------------------------------------------------------
# MuData (.h5mu): the RNA modality as one AnnData


def is_mudata_file(f: h5py.File) -> bool:
    """A MuData .h5mu file: a /mod group and no /X (or the root encoding-type "MuData")."""
    if "mod" not in f or not isinstance(f["mod"], h5py.Group):
        return False
    encoding = _decode(f.attrs.get("encoding-type", ""))
    return encoding == "MuData" or "X" not in f


def _dataframe_columns(grp: Any) -> list[str]:
    if grp is None:
        return []
    cols = grp.attrs.get("column-order", None)
    if cols is None:
        index_name = _decode(grp.attrs.get("_index", "_index"))
        return [k for k in grp.keys() if k not in (index_name, "__categories")]
    return _str_list(cols)


def _index_name(grp: Any) -> str:
    return str(_decode(grp.attrs.get("_index", "_index")))


def _read_index(grp: h5py.Group) -> list[str]:
    """obs_names of an AnnData dataframe group (string, nullable-string or categorical index)."""
    item = grp[_index_name(grp)]
    if isinstance(item, h5py.Group) and "values" in item:
        values = item["values"][()]
    elif isinstance(item, h5py.Group) and "categories" in item and "codes" in item:
        cats = [str(_decode(v)) for v in item["categories"][()]]
        return [cats[c] if 0 <= c < len(cats) else "nan" for c in item["codes"][()]]
    else:
        values = item[()]
    return [str(_decode(v)) for v in np.asarray(values).ravel()]


class TakeDataset(Dataset):
    """Rows `rows` (along the first axis) of a global obs column or obsm array: the cells of mod['rna']."""

    def __init__(self, ds: Any, rows: np.ndarray) -> None:
        self._ds = ds
        self._rows = rows
        self._taken: np.ndarray | None = None
        self.name = ds.name
        self.attrs = ds.attrs
        self.dtype = ds.dtype
        self.shape = (len(rows),) + tuple(ds.shape[1:])

    def __getitem__(self, sel: Any) -> Any:
        if self._taken is None:
            self._taken = np.asarray(self._ds[()])[self._rows]
        if isinstance(sel, tuple) and len(sel) == 0:
            return self._taken
        return self._taken[sel]


class TakeGroup(Group):
    """A categorical {categories, codes} or nullable {values, mask} global obs column restricted to `rows`."""

    def __init__(self, grp: h5py.Group, rows: np.ndarray, per_cell: set[str]) -> None:
        self._g = grp
        self._rows = rows
        self._per_cell = per_cell
        self.name = grp.name
        self.attrs = grp.attrs

    def keys(self) -> list[str]:
        return list(self._g.keys())

    def _child(self, key: str) -> Any:
        if key not in self._g:
            return None
        node = self._g[key]
        if key in self._per_cell and isinstance(node, h5py.Dataset):
            return TakeDataset(node, self._rows)
        return node


def _take(node: Any, rows: np.ndarray | None) -> Any:
    if rows is None:
        return node
    if isinstance(node, h5py.Dataset):
        return TakeDataset(node, rows) if node.shape else node
    if isinstance(node, h5py.Group):
        if "categories" in node and "codes" in node:
            return TakeGroup(node, rows, {"codes"})
        if "values" in node and "mask" in node:
            return TakeGroup(node, rows, {"values", "mask"})
    return node


class MergedObs(Group):
    """The global obs columns, then the mod['rna'].obs columns the global obs does not have; indexed by the
    mod['rna'] cells."""

    def __init__(self, global_obs: h5py.Group | None, rna_obs: h5py.Group, rows: np.ndarray | None) -> None:
        self._g = global_obs
        self._r = rna_obs
        self._rows = rows
        self.name = "/obs"
        self.index_name = _index_name(rna_obs)
        g_cols = _dataframe_columns(global_obs)
        r_cols = _dataframe_columns(rna_obs)
        self._g_cols = set(g_cols)
        self.clashes = [c for c in r_cols if c in self._g_cols]
        self.columns = g_cols + [c for c in r_cols if c not in self._g_cols]
        self.attrs = {
            "_index": self.index_name,
            "column-order": list(self.columns),
            "encoding-type": "dataframe",
            "encoding-version": str(_decode(rna_obs.attrs.get("encoding-version", "0.2.0"))),
        }

    def keys(self) -> list[str]:
        return [self.index_name] + self.columns

    def _child(self, key: str) -> Any:
        if key == self.index_name:
            return self._r[key] if key in self._r else None
        if self._g is not None and key in self._g_cols and key in self._g:
            return _take(self._g[key], self._rows)
        if key in self._r:
            return self._r[key]
        if self._g is not None and key in self._g:
            return _take(self._g[key], self._rows)
        return None


class MergedMapping(Group):
    """The keys of the global group, then those of the mod['rna'] group the global one does not have (obsm, uns)."""

    def __init__(self, name: str, global_grp: h5py.Group | None, rna_grp: h5py.Group | None,
                 rows: np.ndarray | None = None, exclude: set[str] | None = None) -> None:
        self.name = name
        self._g = global_grp if isinstance(global_grp, h5py.Group) else None
        self._r = rna_grp if isinstance(rna_grp, h5py.Group) else None
        self._rows = rows
        self._exclude = exclude or set()
        g_keys = [k for k in (self._g.keys() if self._g is not None else []) if k not in self._exclude]
        r_keys = list(self._r.keys()) if self._r is not None else []
        self._g_keys = set(g_keys)
        self.clashes = [k for k in r_keys if k in self._g_keys]
        self._keys = sorted(set(g_keys) | set(r_keys))
        source = self._g if self._g is not None else self._r
        self.attrs = dict(source.attrs) if source is not None else {"encoding-type": "dict"}

    def keys(self) -> list[str]:
        return list(self._keys)

    def _child(self, key: str) -> Any:
        if key in self._g_keys:
            return _take(self._g[key], self._rows)
        if self._r is not None and key in self._r:
            return self._r[key]
        return None


class MuDataRnaView(Group):
    """An .h5mu file seen as the AnnData of its RNA modality (see the module docstring)."""

    RNA_ELEMENTS = ("X", "var", "varm", "varp", "layers", "raw", "obsp")

    def __init__(self, f: h5py.File) -> None:
        if not is_mudata_file(f):
            raise StoreError("This HDF5 file is not a MuData (.h5mu) file: it has no /mod group of modalities.")
        self._f = f
        self.modalities = sorted(f["mod"].keys())
        if RNA_MODALITY not in self.modalities:
            raise StoreError(
                f"This MuData file has no '{RNA_MODALITY}' modality (modalities: {', '.join(self.modalities) or 'none'}"
                f"). ASAP creates the project from the gene expression modality, which must be named "
                f"'{RNA_MODALITY}' (mod['{RNA_MODALITY}']).")
        self.other_modalities = [m for m in self.modalities if m != RNA_MODALITY]
        self._rna = f["mod"][RNA_MODALITY]
        if not isinstance(self._rna, h5py.Group) or "obs" not in self._rna:
            raise StoreError(f"mod['{RNA_MODALITY}'] of this MuData file is not an AnnData (no obs).")
        self.name = "/"
        self.attrs = {"encoding-type": "anndata", "encoding-version": "0.1.0"}
        global_obs = f["obs"] if "obs" in f and isinstance(f["obs"], h5py.Group) else None
        self.rna_cell_names = _read_index(self._rna["obs"])
        self.n_global_cells: int | None = None
        self.rows = self._align_cells(global_obs)
        self._obs = MergedObs(global_obs, self._rna["obs"], self.rows)
        self._obsm = MergedMapping("/obsm", f.get("obsm"), self._rna.get("obsm"), self.rows, set(self.modalities))
        self._uns = MergedMapping("/uns", f.get("uns"), self._rna.get("uns"))

    def _align_cells(self, global_obs: h5py.Group | None) -> np.ndarray | None:
        """Global obs rows of the mod['rna'] cells; None when both list the same cells in the same order."""
        if global_obs is None:
            return None
        global_names = _read_index(global_obs)
        self.n_global_cells = len(global_names)
        if global_names == self.rna_cell_names:
            return None
        position = {name: i for i, name in enumerate(global_names)}
        missing = [name for name in self.rna_cell_names if name not in position]
        if missing:
            raise StoreError(
                f"{len(missing)} cells of mod['{RNA_MODALITY}'] are not in the global obs of this MuData file (first: "
                f"{missing[0]}), so their cell metadata cannot be matched. Write the file with MuData (mdata.update() "
                "before mdata.write()).")
        return np.array([position[name] for name in self.rna_cell_names], dtype=np.int64)

    def keys(self) -> list[str]:
        own = [k for k in self.RNA_ELEMENTS if k in self._rna]
        return sorted(set(own) | {"obs", "obsm", "uns"})

    def _child(self, key: str) -> Any:
        if key == "obs":
            return self._obs
        if key == "obsm":
            return self._obsm
        if key == "uns":
            return self._uns
        if key in self.RNA_ELEMENTS and key in self._rna:
            return self._rna[key]
        return None

    def modality_note(self) -> str | None:
        """Which modalities are not imported (for the upload page and the parsing log)."""
        if not self.other_modalities:
            return None
        names = ", ".join(f"mod['{m}']" for m in self.other_modalities)
        return (f"Only the RNA modality (mod['{RNA_MODALITY}']) is imported: an ASAP project holds one expression "
                f"matrix. {names} is not imported.")

    def warnings(self) -> list[str]:
        """Cells left out and global / mod['rna'] name clashes (the global element is imported)."""
        out = []
        if self.rows is not None:
            out.append(f"mod['{RNA_MODALITY}'] holds {len(self.rows)} of the {self.n_global_cells} cells of the file: "
                       "the project has these cells, with their global obs values matched by cell name.")
        for what, element in (("Cell metadata (obs)", self._obs), ("Embeddings (obsm)", self._obsm),
                              ("Unstructured metadata (uns)", self._uns)):
            if element.clashes:
                out.append(f"{what} present both in the global object and in mod['{RNA_MODALITY}']: "
                           f"{', '.join(element.clashes)}. The global ones were imported.")
        return out
