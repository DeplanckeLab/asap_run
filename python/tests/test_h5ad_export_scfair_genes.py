#!/usr/bin/env python3
"""scFAIR-compliant H5AD export (loom_to_h5ad_chunked.v8.py --scfair_genes): one gene per Ensembl ID.

The loom keeps every row of the uploaded file, so its Accession repeats (several genes on one Ensembl ID) and holds
"__unknown". The scFAIR export leaves the unknown genes out and keeps one row per ID, as chosen on the compliance page:
the most expressed row (keep_max), the first (keep_first), or the sum (sum).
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
GENES = ["Rp1", "Stk19", "Stk19.1", "MyNovelGene", "Fgfr1", "OtherUnknown", "Fgfr1.1", "Fgfr1-alias"]
# Rows 2 and 6 are the most expressed of their ID; X (normalized) is ranked the other way to check raw is used.
COUNTS = np.array([
    [1, 0, 2, 0, 1],
    [0, 1, 0, 0, 0],
    [3, 4, 0, 5, 1],
    [9, 9, 9, 9, 9],
    [0, 0, 1, 0, 0],
    [2, 2, 2, 2, 2],
    [5, 0, 6, 7, 0],
    [0, 2, 0, 0, 1],
], dtype=np.float32)
OUT_IDS = ["ENSMUSG00000025900", "ENSMUSG00000061207", "ENSMUSG00000031565"]


def _write_loom(path: str, accessions=ACCESSIONS) -> None:
    s = h5py.string_dtype()
    n_genes, n_cells = COUNTS.shape
    norm = np.log1p(COUNTS[::-1].copy())  # different ranking from COUNTS
    loadings = np.arange(n_genes * 2, dtype=np.float32).reshape(n_genes, 2)
    with h5py.File(path, "w") as hf:
        hf.create_dataset("matrix", data=norm)
        hf.create_dataset("layers/counts", data=COUNTS)
        hf.create_dataset("row_attrs/Accession", data=np.array(accessions, dtype=object), dtype=s)
        hf.create_dataset("row_attrs/Original_Gene", data=np.array(GENES, dtype=object), dtype=s)
        hf.create_dataset("row_attrs/feature_name", data=np.array(GENES, dtype=object), dtype=s)
        hf.create_dataset("row_attrs/_PCA_loadings", data=loadings)
        hf.create_dataset("col_attrs/CellID", data=np.array([f"c{i}" for i in range(n_cells)], dtype=object), dtype=s)
        mapping = {"x_path": "/matrix", "raw_x_path": "/layers/counts", "varm": {"PCs": "/row_attrs/_PCA_loadings"}}
        hf.create_dataset("attrs/anndata_mapping", data=json.dumps(mapping), dtype=s)


def _export(tmp: str, policy: str | None, accessions=ACCESSIONS):
    loom, h5ad = os.path.join(tmp, "in.loom"), os.path.join(tmp, "out.scfair.h5ad")
    _write_loom(loom, accessions)
    cmd = [sys.executable, os.path.join(PYTHON_DIR, "loom_to_h5ad_chunked.v8.py"), "-i", loom, "-o", h5ad, "-d", tmp,
           "--chunk-cells", "2"]
    if policy:
        cmd += ["--scfair_genes", policy]
    done = subprocess.run(cmd, capture_output=True, text=True)
    with open(os.path.join(tmp, "output.json"), encoding="utf-8") as fh:
        out = json.load(fh)
    return done, out, h5ad


class PlanTest(unittest.TestCase):
    def test_plan_keep_max_keep_first_sum(self) -> None:
        from scfair_gene_reduction import plan_gene_reduction

        totals = COUNTS.sum(axis=1)
        for policy, keep in (("keep_max", [0, 2, 6]), ("keep_first", [0, 1, 4]), ("sum", [0, 1, 4])):
            r = plan_gene_reduction(ACCESSIONS, policy, totals)
            self.assertEqual(r.accessions, OUT_IDS)
            self.assertEqual(list(r.keep_rows), keep, policy)
            self.assertEqual(r.unknown_rows, [3, 5])
            self.assertEqual(r.repeated, {"ENSMUSG00000061207": [1, 2], "ENSMUSG00000031565": [4, 6, 7]})
            n_terms = r.gene_map.sum(axis=0).A1.tolist()
            self.assertEqual(n_terms, [1, 2, 3] if policy == "sum" else [1, 1, 1], policy)
        s = plan_gene_reduction(ACCESSIONS, "sum").summary()
        self.assertEqual(s, {"policy": "sum", "n_genes_in": 8, "n_genes_out": 3, "n_unknown_left_out": 2,
                             "n_repeated_ids": 2, "n_rows_sharing_an_id": 5})

    def test_keep_max_tie_keeps_first_row(self) -> None:
        from scfair_gene_reduction import plan_gene_reduction

        r = plan_gene_reduction(["A", "B", "A"], "keep_max", np.array([5.0, 1.0, 5.0]))
        self.assertEqual(list(r.keep_rows), [0, 1])

    def test_messages_name_the_genes(self) -> None:
        from scfair_gene_reduction import plan_gene_reduction

        notes = plan_gene_reduction(ACCESSIONS, "keep_max", COUNTS.sum(axis=1)).messages(GENES)
        self.assertEqual(notes[0], "2 genes not found in Ensembl were left out (MyNovelGene, OtherUnknown).")
        self.assertIn("2 Ensembl IDs were shared by several genes (5 rows); for each, the row with the most counts "
                      "was kept (ENSMUSG00000061207: Stk19, Stk19.1; ENSMUSG00000031565: Fgfr1, Fgfr1.1, "
                      "Fgfr1-alias)", notes[1])

    def test_bad_policy_and_missing_totals(self) -> None:
        from scfair_gene_reduction import plan_gene_reduction

        with self.assertRaises(ValueError):
            plan_gene_reduction(ACCESSIONS, "mean")
        with self.assertRaises(ValueError):
            plan_gene_reduction(ACCESSIONS, "keep_max")


class ExportTest(unittest.TestCase):
    def _check(self, policy: str, raw_rows: list[list[int]]) -> None:
        import anndata

        with tempfile.TemporaryDirectory() as tmp:
            done, out, h5ad = _export(tmp, policy)
            self.assertEqual(done.returncode, 0, (out, done.stderr[-2000:]))
            self.assertNotIn("warnings", out)  # no -1/-2 renaming warning
            self.assertEqual(out["scfair_genes"]["n_genes_out"], 3)
            self.assertEqual(out["n_vars"], 3)
            self.assertEqual(len(out["messages"]), 2)

            adata = anndata.read_h5ad(h5ad)
            self.assertEqual(list(adata.var_names), OUT_IDS)
            self.assertNotIn("Accession", adata.var.columns)
            self.assertEqual(adata.raw.X.shape, (5, 3))
            norm = np.log1p(COUNTS[::-1])
            expected_raw = np.stack([COUNTS[rows].sum(axis=0) for rows in raw_rows], axis=1)
            expected_x = np.stack([norm[rows].sum(axis=0) for rows in raw_rows], axis=1)
            np.testing.assert_allclose(np.asarray(adata.raw.X.todense()), expected_raw)
            np.testing.assert_allclose(np.asarray(adata.X.todense()), expected_x, rtol=1e-6)
            first = [rows[0] for rows in raw_rows]  # the row giving var / varm (for sum: the ID's first row)
            loadings = np.arange(16, dtype=np.float32).reshape(8, 2)
            np.testing.assert_array_equal(adata.varm["PCs"], loadings[first])
            self.assertEqual(list(adata.var["Original_Gene"]), [GENES[i] for i in first])

    def test_keep_max_uses_the_raw_counts(self) -> None:
        self._check("keep_max", [[0], [2], [6]])

    def test_keep_first(self) -> None:
        self._check("keep_first", [[0], [1], [4]])

    def test_sum_adds_every_matrix(self) -> None:
        self._check("sum", [[0], [1, 2], [4, 6, 7]])

    def test_no_known_gene_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            done, out, h5ad = _export(tmp, "keep_max", accessions=["__unknown"] * len(ACCESSIONS))
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("none of the 8 genes was found in Ensembl", out["displayed_error"])
            self.assertFalse(os.path.exists(h5ad))

    def test_plain_export_is_unchanged(self) -> None:
        import anndata

        with tempfile.TemporaryDirectory() as tmp:
            done, out, h5ad = _export(tmp, None)
            self.assertEqual(done.returncode, 0, out)
            self.assertNotIn("scfair_genes", out)
            self.assertEqual(anndata.read_h5ad(h5ad).n_vars, 8)


if __name__ == "__main__":
    unittest.main()
