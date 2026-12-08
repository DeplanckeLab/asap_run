#!/usr/bin/env python3
"""Heatmap gene selection on a loom whose Accession repeats.

A project loom can hold several rows per Ensembl ID (R copies Flg, Flg.1, Flg.2 all parsed to Flg; a symbol and its
alias) and every gene missing from the DB has Accession "__unknown". heatmap.v8.py kept the first row per Accession and
sent every "__unknown" gene set member to the first unknown row, which was then plotted under the wrong label.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np

PYTHON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SCRIPT = os.path.join(PYTHON_DIR, "heatmap.v8.py")

_spec = importlib.util.spec_from_file_location("heatmap_v8", SCRIPT)
heatmap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(heatmap)

# Row:           0          1              2              3              4             5          6
ACCESSIONS = ["ENSG_A", "ENSMUSG_FLG", "ENSMUSG_FLG", "ENSMUSG_FLG", "__unknown", "__unknown", "ENSG_B"]
GENES = ["Abc", "Flg", "Flg", "Flg", "MyNovel", "Other", "Bcd"]
ORIGINAL = ["Abc", "Flg", "Flg.1", "Flg.2", "MyNovel", "Other", "BcdAlias"]
STABLE_IDS = [10, 11, 12, 13, 14, 15, 16]


def _write_loom(path: str, matrix: np.ndarray) -> None:
    s = h5py.string_dtype()
    with h5py.File(path, "w") as hf:
        hf.create_dataset("matrix", data=matrix)
        hf.create_dataset("row_attrs/Accession", data=np.array(ACCESSIONS, dtype=object), dtype=s)
        hf.create_dataset("row_attrs/Gene", data=np.array(GENES, dtype=object), dtype=s)
        hf.create_dataset("row_attrs/Original_Gene", data=np.array(ORIGINAL, dtype=object), dtype=s)
        hf.create_dataset("row_attrs/_StableID", data=np.array(STABLE_IDS, dtype=np.int64))
        hf.create_dataset("col_attrs/CellID", data=np.array([f"c{i}" for i in range(matrix.shape[1])], dtype=object),
                          dtype=s)


def _rows(genes):
    rows, missing = heatmap._matched_gene_rows(genes, GENES, ACCESSIONS, ORIGINAL, [str(v) for v in STABLE_IDS])
    return sorted(rows), missing


class MatchedGeneRowsTest(unittest.TestCase):
    def test_ensembl_id_picks_every_row_with_that_accession(self) -> None:
        self.assertEqual(_rows([{"symbol": "", "ensembl_id": "ensmusg_flg"}]), ([1, 2, 3], 0))

    def test_unknown_or_blank_accession_never_matches(self) -> None:
        # Before: both members went to row 4 (the first "__unknown" row), plotted as "MyNovel", none counted missing.
        self.assertEqual(_rows([{"symbol": "", "ensembl_id": "__unknown"}, {"symbol": "", "ensembl_id": ""}]), ([], 2))
        # With a symbol, an "__unknown" member falls back to it and finds its own row.
        self.assertEqual(_rows([{"symbol": "other", "ensembl_id": "__unknown"}]), ([5], 0))

    def test_symbol_matches_gene_or_original_gene(self) -> None:
        self.assertEqual(_rows([{"symbol": "flg", "ensembl_id": ""}]), ([1, 2, 3], 0))
        self.assertEqual(_rows([{"symbol": "Flg.1", "ensembl_id": ""}]), ([2], 0))
        self.assertEqual(_rows([{"symbol": "BCDALIAS", "ensembl_id": ""}]), ([6], 0))

    def test_stable_id_picks_one_row_first(self) -> None:
        self.assertEqual(_rows([{"symbol": "Flg", "ensembl_id": "ENSMUSG_FLG", "stable_id": "13"}]), ([3], 0))
        self.assertEqual(_rows([{"symbol": "Flg", "ensembl_id": "", "stable_id": 12.0}]), ([2], 0))
        # A stable_id absent from this loom falls back to the Ensembl ID.
        self.assertEqual(_rows([{"symbol": "", "ensembl_id": "ENSG_A", "stable_id": "999"}]), ([0], 0))

    def test_rows_are_deduplicated_by_index(self) -> None:
        genes = [{"symbol": "Flg", "ensembl_id": ""}, {"symbol": "Flg.2", "ensembl_id": "ENSMUSG_FLG"},
                 {"symbol": "nope", "ensembl_id": "ENSG_NONE"}]
        self.assertEqual(_rows(genes), ([1, 2, 3], 1))

    def test_labels_stay_distinct_for_copies(self) -> None:
        gene_ids = [str(v) for v in STABLE_IDS]
        self.assertEqual(heatmap._row_labels([0, 1, 2, 3, 6], GENES, ORIGINAL, gene_ids),
                         ["Abc", "Flg", "Flg.1", "Flg.2", "Bcd"])
        # Same Gene and same Original_Gene: the stable id tells them apart.
        self.assertEqual(heatmap._row_labels([0, 1], ["X", "x"], ["", ""], ["7", "8"]), ["X [7]", "x [8]"])


class HeatmapRunTest(unittest.TestCase):
    def test_copies_are_plotted_with_their_own_values_and_stable_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            loom, out, cfg = os.path.join(tmp, "in.loom"), os.path.join(tmp, "out"), os.path.join(tmp, "cfg.json")
            # Row r holds value r + 1 in every cell, so each plotted row shows which loom row it came from.
            matrix = np.repeat(np.arange(1, len(ACCESSIONS) + 1, dtype=np.float32)[:, None], 4, axis=1)
            _write_loom(loom, matrix)
            with open(cfg, "w") as fh:
                json.dump({"gene_identifiers": [{"symbol": "Flg", "ensembl_id": "ENSMUSG_FLG"},
                                                {"symbol": "", "ensembl_id": "__unknown"},
                                                {"symbol": "Other", "ensembl_id": "__unknown"}],
                           "value_transform": "none", "cluster_rows": False, "cluster_cols": False}, fh)
            done = subprocess.run([sys.executable, SCRIPT, "-f", loom, "-o", out, "--input_meta", "/matrix",
                                   "--config", cfg], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            with open(os.path.join(out, "heatmap_meta.json")) as fh:
                meta = json.load(fh)
            self.assertEqual(meta["row_labels"], ["Flg", "Flg.1", "Flg.2", "Other"])
            self.assertEqual(meta["row_stable_ids"], [11, 12, 13, 15])
            self.assertEqual(meta["row_accessions"], ["ENSMUSG_FLG"] * 3 + ["__unknown"])
            self.assertEqual(meta["row_genes"], ["Flg", "Flg", "Flg", "Other"])
            self.assertEqual(meta["row_original_genes"], ["Flg", "Flg.1", "Flg.2", "Other"])
            self.assertIn("1 of 3 genes were not found in the dataset.", meta["warnings"])
            values = np.fromfile(os.path.join(out, "heatmap_matrix.bin"), dtype="<f4").reshape(4, 4)
            self.assertEqual(values[:, 0].tolist(), [2.0, 3.0, 4.0, 6.0])


if __name__ == "__main__":
    unittest.main()
