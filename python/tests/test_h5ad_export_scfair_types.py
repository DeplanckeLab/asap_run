#!/usr/bin/env python3
"""H5AD export (loom_to_h5ad_chunked.v8.py): the column types and raw.var the scFAIR schema requires.

- obs is_primary_data and var feature_is_filtered are numpy bool (schema.md), while a Loom stores them as "True" /
  "False" strings and the anndata_mapping may list them as categoricals.
- raw.var holds the var index and var's feature_* columns, with the same values, but not feature_is_filtered.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np

PYTHON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PYTHON_DIR)  # python/ (scripts live there)

ACCESSIONS = ["ENSG00000000003", "ENSG00000000005", "ENSG00000000419"]
COUNTS = np.array([[1, 0, 2, 0], [0, 0, 0, 0], [3, 4, 0, 5]], dtype=np.float32)  # genes x cells


def _strings(values) -> np.ndarray:
    return np.array(values, dtype=object)


def _write_loom(path: str, is_primary=("False", "False", "True", "False"), filtered=("False", "True", "False"),
                with_raw: bool = True) -> None:
    s = h5py.string_dtype()
    with h5py.File(path, "w") as hf:
        hf.create_dataset("matrix", data=COUNTS)
        hf.create_dataset("layers/X", data=np.log1p(COUNTS))
        rows = {
            "Accession": ACCESSIONS,
            "feature_is_filtered": list(filtered),
            "feature_biotype": ["gene"] * 3,
            "feature_name": ["TSPAN6", "TNMD", "DPM1"],
            "feature_reference": ["NCBITaxon:9606"] * 3,
            "feature_type": ["protein_coding"] * 3,
            "feature_chromosome": ["X", "X", "20"],
            "Original_Gene": ["TSPAN6", "TNMD", "DPM1"],
        }
        for key, values in rows.items():
            hf.create_dataset(f"row_attrs/{key}", data=_strings(values), dtype=s)
        hf.create_dataset("row_attrs/feature_length", data=np.array([4536, 1476, 9276], dtype=np.int64))
        hf.create_dataset("col_attrs/CellID", data=_strings([f"c{i}" for i in range(4)]), dtype=s)
        hf.create_dataset("col_attrs/is_primary_data", data=_strings(list(is_primary)), dtype=s)
        mapping = {"x_path": "/layers/X", "obs_index_key": "CellID", "var_index_key": "Accession",
                   # As AnndataMappingBuilder writes them: the bool columns listed as categoricals.
                   "categoricals": {"is_primary_data": {"categories": sorted(set(is_primary)), "ordered": False},
                                    "feature_is_filtered": {"categories": sorted(set(filtered)), "ordered": False}}}
        if with_raw:
            mapping["raw_x_path"] = "/matrix"
        hf.create_dataset("attrs/anndata_mapping", data=json.dumps(mapping), dtype=s)


def _export(tmp: str, **loom_kwargs) -> str:
    loom, h5ad = os.path.join(tmp, "in.loom"), os.path.join(tmp, "out.h5ad")
    _write_loom(loom, **loom_kwargs)
    cmd = [sys.executable, os.path.join(PYTHON_DIR, "loom_to_h5ad_chunked.v8.py"), "-i", loom, "-o", h5ad, "-d", tmp,
           "--chunk-cells", "2"]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        raise AssertionError(f"export failed:\n{done.stdout}\n{done.stderr}")
    return h5ad


class SchemaTypesTest(unittest.TestCase):
    def test_bool_columns_are_numpy_bool(self) -> None:
        import anndata as ad

        with tempfile.TemporaryDirectory() as tmp:
            adata = ad.read_h5ad(_export(tmp))
        self.assertEqual(adata.obs["is_primary_data"].dtype, bool)
        self.assertEqual(adata.var["feature_is_filtered"].dtype, bool)
        self.assertEqual(list(adata.obs["is_primary_data"]), [False, False, True, False])
        self.assertEqual(list(adata.var["feature_is_filtered"]), [False, True, False])

    def test_bool_columns_are_stored_as_hdf5_bool_arrays(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h5ad = _export(tmp)
            with h5py.File(h5ad, "r") as hf:
                for path in ("obs/is_primary_data", "var/feature_is_filtered"):
                    node = hf[path]
                    self.assertIsInstance(node, h5py.Dataset, f"{path} is not a categorical group")
                    self.assertEqual(node.dtype, np.dtype(bool), path)

    def test_a_column_with_other_values_is_left_as_it_is(self) -> None:
        import anndata as ad

        with tempfile.TemporaryDirectory() as tmp:
            adata = ad.read_h5ad(_export(tmp, is_primary=("False", "maybe", "True", "False")))
        self.assertNotEqual(adata.obs["is_primary_data"].dtype, bool)
        self.assertIn("maybe", list(adata.obs["is_primary_data"].astype(str)))

    def test_raw_var_has_the_feature_columns_but_feature_is_filtered(self) -> None:
        import anndata as ad

        with tempfile.TemporaryDirectory() as tmp:
            adata = ad.read_h5ad(_export(tmp))
        raw_var = adata.raw.var
        self.assertEqual(list(raw_var.index), list(adata.var.index))
        self.assertEqual(sorted(raw_var.columns), sorted(["feature_biotype", "feature_chromosome", "feature_length",
                                                         "feature_name", "feature_reference", "feature_type"]))
        self.assertNotIn("Original_Gene", raw_var.columns, "non-schema columns stay on var")
        for column in raw_var.columns:
            self.assertEqual(list(raw_var[column].astype(str)), list(adata.var[column].astype(str)), column)

    def test_without_raw_there_is_no_raw_var(self) -> None:
        import anndata as ad

        with tempfile.TemporaryDirectory() as tmp:
            adata = ad.read_h5ad(_export(tmp, filtered=("False", "False", "False"), with_raw=False))
        self.assertIsNone(adata.raw)
        self.assertEqual(adata.var["feature_is_filtered"].dtype, bool)


if __name__ == "__main__":
    unittest.main()
