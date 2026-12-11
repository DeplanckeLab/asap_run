#!/usr/bin/env python3
"""parse.v8.py, Loom input: a dataset of the uploaded file that parse has already written (CellID, Accession,
Original_Gene, LOOM_SPEC_VERSION, ...) is not copied. A warning is shown only when the uploaded values differ.

A Loom made by ASAP's integration holds these datasets with the same values parse writes, and the parsing page used to
show four "Skipping ... transfer: already exists." warnings for every integrated project.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

PYTHON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PYTHON_DIR)  # python/ (scripts live there)


def _load_parse_module():
    spec = importlib.util.spec_from_file_location("parse_v8", os.path.join(PYTHON_DIR, "parse.v8.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules["parse_v8"] = module
    spec.loader.exec_module(module)
    return module


class LoomExistingPathsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.m = _load_parse_module()

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.m._OUTPUT_DIR = self.tmp.name
        self.loom = self.m.LoomFile(str(Path(self.tmp.name) / "output.loom"))
        h = self.loom.handle
        # What parse has written before transferring the other datasets
        h.create_dataset("col_attrs/CellID", data=np.array(["c1", "c2", "c3", "c4"], dtype=h5py.string_dtype()))
        h.create_dataset("row_attrs/Accession", data=np.array(["ENSG1", "ENSG2", "__unknown"], dtype=h5py.string_dtype()))
        h.create_dataset("col_attrs/_Depth", data=np.array([1.1, 2.2, 3.3, 4.4], dtype=np.float32))
        self.existing = {"/col_attrs/CellID", "/row_attrs/Accession", "/col_attrs/_Depth"}
        self.src_path = Path(self.tmp.name) / "input.loom"

    def tearDown(self) -> None:
        self.loom.handle.close()
        self.m._OUTPUT_DIR = None
        self.tmp.cleanup()

    def transfer(self, accession: list[bytes]) -> dict:
        with h5py.File(self.src_path, "w") as f:
            f.create_dataset("matrix", data=np.zeros((3, 4), dtype=np.float32))
            f.create_dataset("col_attrs/CellID", data=np.array([b"c1", b"c2", b"c3", b"c4"]))  # same values, fixed-length bytes
            f.create_dataset("row_attrs/Accession", data=np.array(accession))
            f.create_dataset("col_attrs/_Depth", data=np.array([1.1, 2.2, 3.3, 4.4], dtype=np.float64))  # float64 copy
            f.create_dataset("col_attrs/celltype", data=np.array([b"A", b"B", b"A", b"B"]))
        result = {"metadata": [], "warnings": []}
        with h5py.File(self.src_path, "r") as f:
            self.m.LoomHandler._transfer_other_datasets(f, self.loom, result, n_cells=4, n_genes=3, existing_paths=self.existing)
        return result

    def test_same_values_are_skipped_silently(self) -> None:
        result = self.transfer([b"ENSG1", b"ENSG2", b"__unknown"])
        self.assertEqual(result["warnings"], [])
        self.assertEqual([m.name for m in result["metadata"]], ["/col_attrs/celltype"])

    def test_different_values_are_reported(self) -> None:
        result = self.transfer([b"ENSG1", b"ENSG9", b"ENSG3"])
        self.assertEqual(result["warnings"], [
            "Kept the /row_attrs/Accession computed by ASAP; the uploaded file's /row_attrs/Accession has different "
            "values and was not copied."
        ])
        self.assertEqual([m.name for m in result["metadata"]], ["/col_attrs/celltype"])
        # The value parse wrote is kept
        self.assertEqual([v.decode() for v in self.loom.handle["row_attrs/Accession"][:]], ["ENSG1", "ENSG2", "__unknown"])


if __name__ == "__main__":
    unittest.main()
