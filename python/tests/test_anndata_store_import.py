#!/usr/bin/env python3
"""Projects from .zarr.zip (AnnData-Zarr) and .h5mu (MuData) files, read through anndata_store.

An AnnData-Zarr store (Zarr format 2 or 3, zipped with the store at the archive root) gives the same Loom as the same
data in an .h5ad file. A MuData file gives the Loom of its RNA modality, with the global obs columns plus the
mod['rna'].obs columns as cell metadata and the global plus mod['rna'] embeddings; the global element wins on a name
clash (reported), and the ATAC modality is not imported (said in the notes).

The Zarr tests need zarr-python (in the asap_run image at /opt/zarr3, from the v8.11 build of 11 Dec 2026 on); they are skipped without it.
The fixtures are built here: anndata writes the .h5ad files and the modalities of the .h5mu files, and the Zarr stores
are copies of the .h5ad file made with zarr.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import anndata as ad  # before anndata_store.zarr_module(): anndata 0.11 must not see zarr 3
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.io import write_elem

PYTHON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PYTHON_DIR)  # python/ (scripts live there)

import anndata_store  # noqa: E402

N_CELLS, N_GENES = 12, 6
GENES = [f"ENSMUSG{i:011d}" for i in range(1, N_GENES + 1)]
CELLS = [f"cell{i:02d}" for i in range(N_CELLS)]


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(PYTHON_DIR, filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _zarr_available() -> bool:
    try:
        anndata_store.zarr_module()
        return True
    except anndata_store.StoreError:
        return False


# ---------------------------------------------------------------------------------------------------------------------
# Fixtures


def _rna(cells: list[str], seed: int) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    counts = rng.poisson(1.5, size=(len(cells), N_GENES)).astype(np.float32)
    var = pd.DataFrame({"gene_symbols": [f"Gene{i}" for i in range(1, N_GENES + 1)]}, index=GENES)
    obs = pd.DataFrame({"n_genes": (counts > 0).sum(1).astype(np.int64),
                        "leiden": pd.Categorical(rng.choice(["0", "1"], len(cells))),
                        "cell_type": pd.Categorical(["rna-level"] * len(cells))}, index=cells)
    a = ad.AnnData(X=sp.csr_matrix(counts), obs=obs, var=var)
    a.layers["counts"] = sp.csr_matrix(counts)
    a.obsm["X_pca"] = rng.normal(size=(len(cells), 3)).astype(np.float32)
    a.obsm["X_umap"] = rng.normal(size=(len(cells), 2))  # also in the global obsm of the .h5mu
    a.uns["leiden_colors"] = np.array(["#000000", "#E69F00"])
    a.uns["neighbors"] = {"params": {"n_neighbors": 15}}  # also in the global uns of the .h5mu
    return a


def _global_obs(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"cell_type": pd.Categorical(rng.choice(["B cell", "T cell"], N_CELLS)),
                         "is_doublet": rng.random(N_CELLS) > 0.7,
                         "donor": rng.choice(["d1", "d2"], N_CELLS)}, index=CELLS)


def write_h5mu(path: Path, rna: ad.AnnData, global_obs: pd.DataFrame, x_umap: np.ndarray,
               modalities: tuple[str, ...] = ("atac", "rna")) -> None:
    """A MuData file as mudata writes it: 512-byte user block, root encoding-type MuData, /mod/<modality>."""
    with h5py.File(path, "w", userblock_size=512) as f:
        f.attrs["encoding-type"] = "MuData"
        f.attrs["encoding-version"] = "0.1.0"
        mod = f.create_group("mod")
        for name in modalities:
            if name == "rna":
                write_elem(mod, "rna", rna)
            else:
                peaks = ad.AnnData(X=sp.csr_matrix(np.ones((N_CELLS, 4), dtype=np.float32)),
                                   obs=pd.DataFrame(index=CELLS),
                                   var=pd.DataFrame(index=[f"1:{i * 100}-{i * 100 + 50}" for i in range(4)]))
                write_elem(mod, name, peaks)
        write_elem(f, "obs", global_obs)
        write_elem(f, "var", pd.DataFrame(index=GENES))
        rna_mask = np.isin(np.asarray(CELLS), np.asarray(rna.obs_names))
        write_elem(f, "obsm", {"X_umap": x_umap, "X_wnn": x_umap * 2, "rna": rna_mask,
                               "atac": np.ones(N_CELLS, dtype=bool)})
        write_elem(f, "uns", {"title": "Multiome fixture", "neighbors": {"params": {"n_neighbors": 30}}})


def expected_rna(rna: ad.AnnData, global_obs: pd.DataFrame, x_umap: np.ndarray) -> ad.AnnData:
    """The AnnData the project should hold: mod['rna'] with the global obs/obsm/uns merged in (global wins)."""
    rows = global_obs.index.get_indexer(rna.obs_names)
    a = rna.copy()
    obs = global_obs.iloc[rows].copy()
    for c in rna.obs.columns:
        if c not in obs.columns:
            obs[c] = rna.obs[c].values
    a.obs = obs
    a.obsm = {"X_umap": x_umap[rows], "X_wnn": (x_umap * 2)[rows], "X_pca": rna.obsm["X_pca"]}
    a.uns = {"title": "Multiome fixture", "neighbors": {"params": {"n_neighbors": 30}},
             "leiden_colors": rna.uns["leiden_colors"]}
    return a


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.generic):
        return value.item()
    return value


def h5ad_to_zarr_zip(h5ad: Path, zip_path: Path, zarr_format: int, folder: str | None = None) -> None:
    """Copy an .h5ad file into a Zarr store of the given format and zip it (stored, store at the root or in
    `folder`)."""
    zarr = anndata_store.zarr_module()
    store_dir = zip_path.with_suffix(".d")
    root = zarr.open_group(store=str(store_dir), mode="w", zarr_format=zarr_format)

    def copy(src: h5py.Group, dst) -> None:
        dst.attrs.update({k: _jsonable(v) for k, v in src.attrs.items()})
        for key, node in src.items():
            if isinstance(node, h5py.Group):
                copy(node, dst.create_group(key))
                continue
            data = node[()]
            if node.dtype.kind in "OS":
                data = np.asarray(data, dtype=object)
                data = np.vectorize(lambda x: x.decode() if isinstance(x, bytes) else x, otypes=[object])(data) \
                    if data.size else data
                arr = dst.create_array(key, shape=data.shape, dtype=str)
            else:
                arr = dst.create_array(key, shape=node.shape, dtype=node.dtype)
            if data.size:
                arr[...] = data
            arr.attrs.update({k: _jsonable(v) for k, v in node.attrs.items()})

    with h5py.File(h5ad, "r") as f:
        copy(f, root)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for dirpath, _dirs, files in os.walk(store_dir):
            for name in sorted(files):
                p = Path(dirpath) / name
                rel = p.relative_to(store_dir).as_posix()
                zf.write(p, f"{folder}/{rel}" if folder else rel)


class Fixtures:
    """Built once for the module (the .h5 files first: anndata must not import zarr 3)."""

    tmp: tempfile.TemporaryDirectory | None = None
    dir: Path


def setUpModule() -> None:  # noqa: N802
    Fixtures.tmp = tempfile.TemporaryDirectory()
    Fixtures.dir = Path(Fixtures.tmp.name)
    # pandas 3 makes str columns and indexes nullable strings, which anndata 0.11 does not write by default; files
    # written with pandas 2 hold plain string arrays.
    with pd.option_context("future.infer_string", False):
        _build_fixtures(Fixtures.dir)


def _build_fixtures(d: Path) -> None:
    a = _rna(CELLS, seed=1)
    a.obs["donor"] = pd.Categorical(np.where(np.arange(N_CELLS) % 3 == 0, "d1", "d2"))
    a.uns["title"] = "AnnData fixture"
    a.write_h5ad(d / "anndata.h5ad")

    gobs, x_umap = _global_obs(2), np.random.default_rng(3).normal(size=(N_CELLS, 2))
    rna = _rna(CELLS, seed=4)
    write_h5mu(d / "multiome.h5mu", rna, gobs, x_umap)
    expected_rna(rna, gobs, x_umap).write_h5ad(d / "multiome_expected.h5ad")

    sub = list(reversed(CELLS[3:]))  # mod['rna'] holds 9 of the 12 cells, in another order
    rna_sub = _rna(sub, seed=5)
    rna_sub.obs = rna_sub.obs.drop(columns=["cell_type"])
    write_h5mu(d / "multiome_subset.h5mu", rna_sub, gobs, x_umap)
    expected_rna(rna_sub, gobs, x_umap).write_h5ad(d / "multiome_subset_expected.h5ad")

    write_h5mu(d / "atac_only.h5mu", rna, gobs, x_umap, modalities=("atac", "prot"))

    stray = _rna(["intruder"] + CELLS[1:], seed=6)  # a cell of mod['rna'] missing from the global obs
    write_h5mu(d / "stray_cell.h5mu", stray, gobs, x_umap)

    if _zarr_available():
        for fmt in (2, 3):
            h5ad_to_zarr_zip(d / "anndata.h5ad", d / f"anndata_v{fmt}.zarr.zip", fmt)
        h5ad_to_zarr_zip(d / "anndata.h5ad", d / "in_folder.zarr.zip", 3, folder="anndata.zarr")
        zarr = anndata_store.zarr_module()
        other = zarr.open_group(store=str(d / "other.d"), mode="w", zarr_format=3)
        other.attrs["encoding-type"] = "spatialdata"
        other.create_group("images")
        with zipfile.ZipFile(d / "other.zarr.zip", "w", compression=zipfile.ZIP_STORED) as zf:
            for dirpath, _dirs, files in os.walk(d / "other.d"):
                for name in files:
                    p = Path(dirpath) / name
                    zf.write(p, p.relative_to(d / "other.d").as_posix())
    with zipfile.ZipFile(d / "plain.zip", "w") as zf:
        zf.writestr("matrix.tsv", "gene\tc1\nA\t1\n")


def tearDownModule() -> None:  # noqa: N802
    if Fixtures.tmp is not None:
        Fixtures.tmp.cleanup()


# ---------------------------------------------------------------------------------------------------------------------
# parse.v8.py: run a handler, compare Loom files


class LoomRunner:
    m = None

    @classmethod
    def module(cls):
        if cls.m is None:
            cls.m = _load("parse_v8", "parse.v8.py")
        return cls.m

    @classmethod
    def gene_db(cls):
        m = cls.module()
        mg = m.MapGene.__new__(m.MapGene)
        mg.ensembl_db, mg.gene_db, mg.alt_db, mg.obsolete_db = {}, {}, {}, {}
        for i, gid in enumerate(GENES, start=1):
            g = m.Gene(ensembl_id=gid, name=f"Gene{i}", biotype="protein_coding", chr="1",
                       latest_ensembl_release=110, first_ensembl_release=50)
            mg.ensembl_db.setdefault(gid, []).append(g)
            mg.gene_db.setdefault(g.name.upper(), []).append(g)
        return mg

    @classmethod
    def run(cls, filetype: str, path: Path, out_dir: Path) -> dict:
        m = cls.module()
        out_dir.mkdir(parents=True, exist_ok=True)
        loom_path = out_dir / "output.loom"
        args = argparse.Namespace(f=str(path), filetype=filetype, sel="/X", output_path=str(loom_path),
                                  o=str(out_dir))
        result = {"detected_format": filetype, "input_group": "", "nber_rows": -1, "nber_cols": -1,
                  "metadata": [], "messages": [], "warnings": []}
        loom = m.LoomFile(str(loom_path))
        loom.ribo_protein_gene_names = set()
        loom.organism_info = None
        loom.db = None
        loom.organism_id = 2
        # The scFAIR field writers query Ensembl over the network
        loom.write_scfair_gene_fields = lambda **kwargs: None
        loom.write_scfair_global_fields = lambda **kwargs: None
        try:
            with contextlib.redirect_stderr(io.StringIO()):  # the H5MU notes are also printed to the parsing log
                stats = m.dispatch[filetype](args, str(path), out_dir, cls.gene_db(), loom, result)
            loom.finalize(result, stats, result["nber_cols"], result["nber_rows"])
        finally:
            loom.close()
        result["metadata"] = json.loads(json.dumps(result["metadata"], default=m.dataclass_to_json))
        return result

    @staticmethod
    def tree(path: Path) -> dict:
        items = {}
        with h5py.File(path, "r") as f:
            def visit(name, node):
                attrs = {k: _jsonable(v) for k, v in node.attrs.items()}
                items[name] = (node[()], attrs) if isinstance(node, h5py.Dataset) else (None, attrs)
            f.visititems(visit)
        return items


class LoomComparison:
    def assert_same_loom(self, ref_dir: Path, new_dir: Path, ref: dict, new: dict) -> None:
        a, b = LoomRunner.tree(ref_dir / "output.loom"), LoomRunner.tree(new_dir / "output.loom")
        self.assertEqual(sorted(a), sorted(b))
        for key in a:
            (va, aa), (vb, ab) = a[key], b[key]
            self.assertEqual(aa, ab, key)
            if va is None:
                continue
            if isinstance(va, np.ndarray):
                self.assertEqual(va.dtype, vb.dtype, key)
                if va.dtype.kind == "f":
                    np.testing.assert_array_equal(va, vb, err_msg=key)
                else:
                    self.assertTrue(np.array_equal(va, vb), key)
            else:
                self.assertEqual(va, vb, key)
        for key in ("nber_rows", "nber_cols", "input_group", "metadata", "is_count_table", "nber_zeros"):
            self.assertEqual(ref.get(key), new.get(key), key)


# ---------------------------------------------------------------------------------------------------------------------
# MuData


class MuDataViewTest(unittest.TestCase):
    def open(self, name: str):
        f = h5py.File(Fixtures.dir / name, "r")
        self.addCleanup(f.close)
        return f

    def test_user_block_file_is_detected_as_h5mu(self) -> None:
        m = _load("preparse_v8", "preparse.v8.py")
        with open(Fixtures.dir / "multiome.h5mu", "rb") as f:
            self.assertNotEqual(f.read(8), b"\x89HDF\r\n\x1a\n")  # the signature follows the 512-byte user block
        self.assertEqual(m.check_file_type(str(Fixtures.dir / "multiome.h5mu")), "H5MU")
        self.assertEqual(m.check_file_type(str(Fixtures.dir / "anndata.h5ad")), "H5AD")

    def test_global_obs_columns_win_and_rna_columns_are_added(self) -> None:
        f = self.open("multiome.h5mu")
        view = anndata_store.MuDataRnaView(f)
        obs = view["obs"]
        self.assertEqual(list(obs.attrs["column-order"]), ["cell_type", "is_doublet", "donor", "n_genes", "leiden"])
        expected = ad.read_h5ad(Fixtures.dir / "multiome_expected.h5ad")
        codes = obs["cell_type/codes"][()]
        cats = [c.decode() if isinstance(c, bytes) else c for c in obs["cell_type/categories"][()]]
        self.assertEqual([cats[c] for c in codes], list(expected.obs["cell_type"]))
        self.assertNotIn("rna-level", cats)
        self.assertEqual(sorted(view["obsm"].keys()), ["X_pca", "X_umap", "X_wnn"])  # no modality masks
        np.testing.assert_array_equal(view["obsm/X_umap"][()], expected.obsm["X_umap"])
        self.assertEqual(view["uns/neighbors/params/n_neighbors"][()], 30)
        self.assertEqual(view["X"].name, "/mod/rna/X")
        self.assertEqual(view.modalities, ["atac", "rna"])
        self.assertIn("mod['atac'] is not imported", view.modality_note())
        self.assertEqual(view.warnings(), [
            "Cell metadata (obs) present both in the global object and in mod['rna']: cell_type. The global ones were "
            "imported.",
            "Embeddings (obsm) present both in the global object and in mod['rna']: X_umap. The global ones were "
            "imported.",
            "Unstructured metadata (uns) present both in the global object and in mod['rna']: neighbors. The global "
            "ones were imported."])

    def test_rna_subset_takes_global_values_by_cell_name(self) -> None:
        view = anndata_store.MuDataRnaView(self.open("multiome_subset.h5mu"))
        expected = ad.read_h5ad(Fixtures.dir / "multiome_subset_expected.h5ad")
        self.assertEqual([c.decode() if isinstance(c, bytes) else c for c in view["obs/_index"][()]],
                         list(expected.obs_names))
        np.testing.assert_array_equal(view["obs/is_doublet"][()], expected.obs["is_doublet"].to_numpy())
        np.testing.assert_array_equal(view["obsm/X_wnn"][()], expected.obsm["X_wnn"])
        self.assertIn("mod['rna'] holds 9 of the 12 cells of the file", view.warnings()[0])

    def test_file_without_rna_modality_is_refused(self) -> None:
        with self.assertRaises(anndata_store.StoreError) as ctx:
            anndata_store.MuDataRnaView(self.open("atac_only.h5mu"))
        self.assertIn("atac, prot", str(ctx.exception))

    def test_rna_cell_missing_from_global_obs_is_refused(self) -> None:
        with self.assertRaises(anndata_store.StoreError) as ctx:
            anndata_store.MuDataRnaView(self.open("stray_cell.h5mu"))
        self.assertIn("intruder", str(ctx.exception))


class MuDataParseTest(LoomComparison, unittest.TestCase):
    def test_h5mu_gives_the_loom_of_the_merged_rna_anndata(self) -> None:
        for name in ("multiome", "multiome_subset"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                ref = LoomRunner.run("H5AD", Fixtures.dir / f"{name}_expected.h5ad", Path(tmp) / "ref")
                new = LoomRunner.run("H5MU", Fixtures.dir / f"{name}.h5mu", Path(tmp) / "new")
                self.assert_same_loom(Path(tmp) / "ref", Path(tmp) / "new", ref, new)
                self.assertEqual(new["modalities"], ["atac", "rna"])
                self.assertEqual(len(new["messages"]), 1)
                self.assertIn("mod['atac'] is not imported", new["messages"][0])
                self.assertTrue(any("X_umap" in w for w in new["warnings"]))


# ---------------------------------------------------------------------------------------------------------------------
# AnnData-Zarr


class ZarrLayoutTest(unittest.TestCase):
    def test_plain_zip_and_h5_files_are_not_zarr(self) -> None:
        self.assertIsNone(anndata_store.zarr_zip_layout(str(Fixtures.dir / "plain.zip")))
        self.assertIsNone(anndata_store.zarr_zip_layout(str(Fixtures.dir / "anndata.h5ad")))


@unittest.skipUnless(_zarr_available(), "zarr-python not installed (asap_run images built before 11 Dec 2026)")
class ZarrStoreTest(LoomComparison, unittest.TestCase):
    def test_layout_root_and_folder(self) -> None:
        self.assertEqual(anndata_store.zarr_zip_layout(str(Fixtures.dir / "anndata_v2.zarr.zip")),
                         {"prefix": "", "zarr_format": 2})
        self.assertEqual(anndata_store.zarr_zip_layout(str(Fixtures.dir / "anndata_v3.zarr.zip")),
                         {"prefix": "", "zarr_format": 3})
        self.assertEqual(anndata_store.zarr_zip_layout(str(Fixtures.dir / "in_folder.zarr.zip")),
                         {"prefix": "anndata.zarr", "zarr_format": 3})

    def test_store_reads_like_the_h5ad_file(self) -> None:
        for fmt in (2, 3):
            with self.subTest(zarr_format=fmt), \
                    anndata_store.open_zarr_anndata(str(Fixtures.dir / f"anndata_v{fmt}.zarr.zip")) as z, \
                    h5py.File(Fixtures.dir / "anndata.h5ad", "r") as h:
                self.assertEqual(z.keys(), sorted(h.keys()))
                for path in ("/X/data", "/X/indptr", "obs/_index", "/obs/leiden/codes", "obsm/X_pca",
                             "/uns/title", "/var/gene_symbols"):
                    zv, hv = z[path][()], h[path][()]
                    if isinstance(hv, np.ndarray) and hv.dtype.kind in "OS":
                        hv = np.array([x.decode() if isinstance(x, bytes) else x for x in hv], dtype=object)
                    if isinstance(hv, bytes):
                        hv = hv.decode()
                    np.testing.assert_array_equal(zv, hv, err_msg=path)
                self.assertTrue(anndata_store.is_group(z["obs"]))
                self.assertTrue(anndata_store.is_dataset(z["obsm/X_umap"]))
                self.assertEqual(z["obs"].attrs["encoding-type"], "dataframe")
                self.assertEqual(z["/X"].attrs["shape"], [N_CELLS, N_GENES])
                self.assertEqual(z["obs/n_genes"].dtype, h["obs/n_genes"].dtype)
                self.assertNotIn("missing", z)
                with self.assertRaises(KeyError):
                    z["obs/missing"]

    def test_zarr_store_gives_the_loom_of_the_h5ad_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ref = LoomRunner.run("H5AD", Fixtures.dir / "anndata.h5ad", Path(tmp) / "h5ad")
            for fmt in (2, 3):
                with self.subTest(zarr_format=fmt):
                    out = Path(tmp) / f"zarr_v{fmt}"
                    new = LoomRunner.run("ZARR", Fixtures.dir / f"anndata_v{fmt}.zarr.zip", out)
                    self.assert_same_loom(Path(tmp) / "h5ad", out, ref, new)
                    self.assertEqual(new["warnings"], [])

    def test_store_in_a_folder_is_read_with_a_note(self) -> None:
        with anndata_store.open_zarr_anndata(str(Fixtures.dir / "in_folder.zarr.zip")) as z:
            self.assertEqual(z["obs/_index"].shape, (N_CELLS,))
            self.assertIn("folder anndata.zarr/", z.notes[0])

    def test_non_anndata_store_is_refused(self) -> None:
        with self.assertRaises(anndata_store.StoreError) as ctx:
            anndata_store.open_zarr_anndata(str(Fixtures.dir / "other.zarr.zip"))
        self.assertIn("not an AnnData store", str(ctx.exception))

    def test_preparse_matches_the_h5ad_file(self) -> None:
        m = _load("preparse_v8", "preparse.v8.py")
        out = {}
        for name in ("anndata.h5ad", "anndata_v2.zarr.zip", "anndata_v3.zarr.zip"):
            with tempfile.TemporaryDirectory() as tmp:
                m._OUTPUT_DIR = tmp
                m.preparse(argparse.Namespace(f=str(Fixtures.dir / name), o=tmp, sel=None, header="true",
                                              col="first", delim="\\t"))
                with open(os.path.join(tmp, "output.json"), encoding="utf-8") as f:
                    out[name] = json.load(f)
        m._OUTPUT_DIR = None
        self.assertEqual(out["anndata_v3.zarr.zip"]["detected_format"], "ZARR")
        self.assertEqual(out["anndata_v3.zarr.zip"]["title"], "AnnData fixture")
        for name in ("anndata_v2.zarr.zip", "anndata_v3.zarr.zip"):
            self.assertEqual(out[name]["list_groups"], out["anndata.h5ad"]["list_groups"], name)


if __name__ == "__main__":
    unittest.main()
