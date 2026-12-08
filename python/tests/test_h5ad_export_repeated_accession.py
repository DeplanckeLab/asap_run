#!/usr/bin/env python3
"""H5AD export of a loom whose Accession repeats (several genes on one Ensembl ID, several "__unknown").

The export failed with "Accession values are not unique" (project tnd7w3, runs #838270-838272): the gene index is now
made unique like AnnData's var_names_make_unique, the loom's Accession kept in var["Accession"], and output.json warns.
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

ACCESSIONS = ["ENSMUSG00000025900", "ENSMUSG00000061207", "ENSMUSG00000061207", "__unknown", "ENSMUSG00000031565",
              "__unknown", "ENSMUSG00000031565", "ENSMUSG00000031565"]
GENES = ["Rp1", "Stk19", "Stk19", "MyNovelGene", "Fgfr1", "OtherUnknown", "Fgfr1", "Fgfr1"]


def _write_loom(path: str, matrix: np.ndarray) -> None:
    s = h5py.string_dtype()
    with h5py.File(path, "w") as hf:
        hf.create_dataset("matrix", data=matrix)
        hf.create_dataset("row_attrs/Accession", data=np.array(ACCESSIONS, dtype=object), dtype=s)
        hf.create_dataset("row_attrs/Gene", data=np.array(GENES, dtype=object), dtype=s)
        hf.create_dataset("row_attrs/feature_name", data=np.array(GENES, dtype=object), dtype=s)
        hf.create_dataset("col_attrs/CellID", data=np.array([f"c{i}" for i in range(matrix.shape[1])], dtype=object),
                          dtype=s)
        hf.create_dataset("attrs/anndata_mapping", data=json.dumps({"x_path": "/matrix"}), dtype=s)


class RepeatedAccessionExportTest(unittest.TestCase):
    def test_unique_var_index_matches_anndata(self) -> None:
        from anndata_mapping_loom_export import unique_var_index

        unique, n_renamed = unique_var_index(ACCESSIONS)
        self.assertEqual(n_renamed, 4)
        self.assertEqual(len(set(unique)), len(ACCESSIONS))
        self.assertEqual(unique[:3], ["ENSMUSG00000025900", "ENSMUSG00000061207", "ENSMUSG00000061207-1"])
        self.assertEqual(unique[3], "__unknown")
        self.assertEqual(unique[5], "__unknown-1")
        self.assertEqual(unique_var_index(["a", "b"]), (["a", "b"], 0))

    def test_export_succeeds_and_keeps_the_loom_ids(self) -> None:
        import anndata

        with tempfile.TemporaryDirectory() as tmp:
            loom, h5ad = os.path.join(tmp, "in.loom"), os.path.join(tmp, "out.h5ad")
            matrix = np.arange(len(ACCESSIONS) * 5, dtype=np.float32).reshape(len(ACCESSIONS), 5)
            _write_loom(loom, matrix)
            done = subprocess.run(
                [sys.executable, os.path.join(PYTHON_DIR, "loom_to_h5ad_chunked.v8.py"), "-i", loom, "-o", h5ad,
                 "-d", tmp], capture_output=True, text=True)
            with open(os.path.join(tmp, "output.json"), encoding="utf-8") as fh:
                out = json.load(fh)
            self.assertEqual(done.returncode, 0, out)
            self.assertEqual(out["status"], "success")
            self.assertEqual(len(out["warnings"]), 1)
            self.assertIn("4 of 8 genes repeat a Accession value", out["warnings"][0])

            adata = anndata.read_h5ad(h5ad)
            self.assertTrue(adata.var_names.is_unique)
            self.assertEqual(list(adata.var["Accession"]), ACCESSIONS)
            self.assertEqual(list(adata.var["Gene"]), GENES)
            np.testing.assert_array_equal(np.asarray(adata.X.todense()), matrix.T)


if __name__ == "__main__":
    unittest.main()
