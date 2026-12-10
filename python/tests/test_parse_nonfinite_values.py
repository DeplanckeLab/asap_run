#!/usr/bin/env python3
"""parse.v8.py refuses NaN / Inf in /matrix for every input format (H5AD, Loom, MTX, ...), and warns for a layer.

All formats write through LoomFile.write_expression_matrix, with dense or sparse cell blocks. NaN in /matrix makes
normalization turn its cells into NaN, then HVG, PCA and doublet calling fail with unclear errors.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.sparse as sp

PYTHON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PYTHON_DIR)  # python/ (scripts live there)


def _load_parse_module():
    spec = importlib.util.spec_from_file_location("parse_v8", os.path.join(PYTHON_DIR, "parse.v8.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules["parse_v8"] = module
    spec.loader.exec_module(module)
    return module


class NonFiniteValuesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.m = _load_parse_module()

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.m._OUTPUT_DIR = self.tmp.name
        self.loom = self.m.LoomFile(str(Path(self.tmp.name) / "output.loom"))
        h = self.loom.handle
        h.create_dataset("col_attrs/CellID", data=np.array([b"c1", b"c2", b"c3", b"c4"]))
        h.create_dataset("row_attrs/Original_Gene", data=np.array([b"GeneA", b"GeneB", b"GeneC"]))

    def tearDown(self) -> None:
        self.loom.handle.close()
        self.m._OUTPUT_DIR = None
        self.tmp.cleanup()

    def write(self, cells_x_genes, dest_path="/matrix", sparse=False):
        block = sp.csr_matrix(cells_x_genes) if sparse else cells_x_genes
        return self.loom.write_expression_matrix(get_block=lambda s, e: block[s:e], n_cells=4, n_genes=3,
                                                 gene_metadata=None, dest_path=dest_path)

    def error(self, cells_x_genes, sparse=False) -> str:
        with self.assertRaises(SystemExit):
            self.write(cells_x_genes, sparse=sparse)
        with open(os.path.join(self.tmp.name, "output.json"), encoding="utf-8") as f:
            return json.load(f)["displayed_error"]

    def matrix(self):
        return np.array([[1, 0, 2], [0, 3, 0], [4, 0, 0], [0, 0, 5]], dtype=float)  # 4 cells x 3 genes

    def test_nan_in_dense_matrix_stops_parsing(self) -> None:
        m = self.matrix(); m[1, 2] = np.nan; m[3, 0] = np.inf
        message = self.error(m)
        self.assertIn("2 NaN or infinite values in 2 of 4 cells (first: cell c2, gene GeneC)", message)
        self.assertIn("upload it again", message)

    def test_nan_in_sparse_matrix_stops_parsing(self) -> None:
        m = self.matrix(); m[2, 1] = np.nan
        message = self.error(m, sparse=True)
        self.assertIn("1 NaN or infinite values in 1 of 4 cells (first: cell c3, gene GeneB)", message)

    def test_nan_in_a_layer_is_a_warning(self) -> None:
        m = self.matrix(); m[0, 0] = np.nan
        self.write(m, dest_path="/layers/scaled")
        self.assertEqual(len(self.loom.nonfinite_layer_warnings), 1)
        self.assertIn("The imported matrix /layers/scaled has 1 NaN or infinite values", self.loom.nonfinite_layer_warnings[0])

    def test_finite_matrix_is_written(self) -> None:
        for sparse in (False, True):
            with self.subTest(sparse=sparse):
                path = "/matrix" if not sparse else "/layers/counts"
                stats = self.write(self.matrix(), dest_path=path, sparse=sparse)
                self.assertEqual(stats["is_count_table"], 1)
        self.assertEqual(self.loom.nonfinite_layer_warnings, [])


if __name__ == "__main__":
    unittest.main()
