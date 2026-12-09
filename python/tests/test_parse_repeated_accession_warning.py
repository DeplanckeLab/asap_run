#!/usr/bin/env python3
"""parse.v8.py warns when several rows of the file map to one Ensembl ID.

Accession is not unique by design (R make.unique copies such as Flg.1 map to Flg, a gene and its alias map to one
gene), but the user is told which IDs repeat. "__unknown" (genes not found) is not reported here: the not-found
warning covers it.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

PYTHON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PYTHON_DIR)  # python/ (scripts live there)


def _load_parse_module():
    spec = importlib.util.spec_from_file_location("parse_v8", os.path.join(PYTHON_DIR, "parse.v8.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules["parse_v8"] = module
    spec.loader.exec_module(module)
    return module


class RepeatedAccessionWarningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.m = _load_parse_module()
        gene = cls.m.Gene
        genes = [
            gene(ensembl_id="ENSMUSG00000102439", name="Flg", latest_ensembl_release=110, first_ensembl_release=50),
            gene(ensembl_id="ENSMUSG00000074637", name="Sox2", alt_names={"SOX-2"},
                 latest_ensembl_release=110, first_ensembl_release=50),
            gene(ensembl_id="ENSMUSG00000025900", name="Rp1", latest_ensembl_release=110, first_ensembl_release=50),
        ]
        mg = cls.m.MapGene.__new__(cls.m.MapGene)
        mg.ensembl_db, mg.gene_db, mg.alt_db, mg.obsolete_db = {}, {}, {}, {}
        for g in genes:
            mg.ensembl_db.setdefault(g.ensembl_id.upper(), []).append(g)
            mg.gene_db.setdefault(g.name.upper(), []).append(g)
            for alias in g.alt_names:
                mg.alt_db.setdefault(alias.upper(), []).append(g)
        cls.mg = mg

    def parse_names(self, names: list[str]) -> list[str]:
        """Runs LoomFile.write_names_and_gene_db on a throwaway loom; returns the warnings."""
        with tempfile.TemporaryDirectory() as tmp:
            loom = self.m.LoomFile(str(Path(tmp) / "out.loom"))
            # The scFAIR field writers query Ensembl over the network; they run after the warning is built.
            loom.write_scfair_gene_fields = lambda **kwargs: None
            loom.write_scfair_global_fields = lambda **kwargs: None
            try:
                result = {"metadata": [], "warnings": []}
                loom.write_names_and_gene_db(cell_ids=["c1", "c2"], original_gene_names=names, gene_db=self.mg,
                                             output_dir=Path(tmp), result=result, n_cells=2, n_genes=len(names))
            finally:
                loom.handle.close()
            return result["warnings"]

    def repeated_warnings(self, warnings: list[str]) -> list[str]:
        return [w for w in warnings if "Ensembl ID(s) are each shared" in w]

    def test_copies_and_alias_are_reported(self) -> None:
        names = ["Flg", "Flg.1", "Flg.2", "Flg.3", "Sox2", "Sox-2", "Rp1", "MyNovel", "Other"]
        warnings = self.repeated_warnings(self.parse_names(names))
        self.assertEqual(len(warnings), 1, warnings)
        w = warnings[0]
        self.assertIn("2 Ensembl ID(s) are each shared by several genes of the file (6 rows)", w)
        self.assertIn("ENSMUSG00000102439 (Flg, Flg.1, Flg.2, ...)", w)
        self.assertIn("ENSMUSG00000074637 (Sox2, Sox-2)", w)
        self.assertNotIn("__unknown", w)  # MyNovel and Other are reported as not found, not here
        self.assertNotIn("Rp1", w)

    def test_no_warning_when_every_id_is_unique(self) -> None:
        warnings = self.parse_names(["Flg", "Sox2", "Rp1", "MyNovel", "Other"])
        self.assertEqual(self.repeated_warnings(warnings), [])

    def test_long_list_is_shortened(self) -> None:
        ids = [f"ENSG{i:011d}" for i in range(7) for _ in range(2)]
        msg = self.m.LoomFile.repeated_accession_warning(ids, [f"g{i}" for i in range(len(ids))])
        self.assertTrue(msg.startswith("7 Ensembl ID(s) are each shared by several genes of the file (14 rows)"))
        self.assertIn(", and 2 more.", msg)


if __name__ == "__main__":
    unittest.main()
