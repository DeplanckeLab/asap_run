#!/usr/bin/env python3
"""parse.v8.py MapGene.parse_gene with a trailing ".N" (versions and R make.unique copies).

Alias lookups used to strip ".N" from any identifier, so R's copies of a symbol went to another gene: Flg.1, Flg.2
-> Fgfr1 (FLG is an old alias of Fgfr1) and Rp1.1 -> Stk19 (RP1 alias), while the "Flg" and "Rp1" rows matched their
own genes. A copy now resolves like its base symbol; versioned IDs (NM_010306.4, ENSMUSG....7) still resolve.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest

PYTHON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PYTHON_DIR)  # python/ (scripts live there)


def _load_parse_module():
    spec = importlib.util.spec_from_file_location("parse_v8", os.path.join(PYTHON_DIR, "parse.v8.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules["parse_v8"] = module
    spec.loader.exec_module(module)
    return module


class ParseGeneVersionSuffixTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        m = _load_parse_module()
        gene = m.Gene
        genes = [
            gene(ensembl_id="ENSMUSG00000025900", name="Rp1", latest_ensembl_release=110, first_ensembl_release=50),
            gene(ensembl_id="ENSMUSG00000061207", name="Stk19", alt_names={"RP1"},
                 latest_ensembl_release=110, first_ensembl_release=50),
            gene(ensembl_id="ENSMUSG00000031565", name="Fgfr1", alt_names={"FLG"},
                 latest_ensembl_release=110, first_ensembl_release=50),
            gene(ensembl_id="ENSMUSG00000102439", name="Flg", latest_ensembl_release=110, first_ensembl_release=50),
            gene(ensembl_id="ENSMUSG00000000001", name="Gnai3", alt_names={"NM_010306"},
                 latest_ensembl_release=110, first_ensembl_release=50),
            # An alias that really contains a dot: the exact identifier must win over its base symbol
            gene(ensembl_id="ENSMUSG00000000002", name="Abc", latest_ensembl_release=110, first_ensembl_release=50),
            gene(ensembl_id="ENSMUSG00000000003", name="Xyz", alt_names={"ABC.2"},
                 latest_ensembl_release=110, first_ensembl_release=50),
        ]
        mg = m.MapGene.__new__(m.MapGene)
        mg.ensembl_db, mg.gene_db, mg.alt_db, mg.obsolete_db = {}, {}, {}, {}
        for g in genes:
            mg.ensembl_db.setdefault(g.ensembl_id.upper(), []).append(g)
            mg.gene_db.setdefault(g.name.upper(), []).append(g)
            for alias in g.alt_names:
                mg.alt_db.setdefault(alias.upper(), []).append(g)
        cls.mg = mg

    def resolve(self, query: str) -> tuple[str, str]:
        g = self.mg.parse_gene(query, 0)
        return g.ensembl_id, g.name

    def test_r_make_unique_copies_resolve_like_their_base(self) -> None:
        self.assertEqual(self.resolve("Flg"), ("ENSMUSG00000102439", "Flg"))
        self.assertEqual(self.resolve("Flg.1"), ("ENSMUSG00000102439", "Flg"))
        self.assertEqual(self.resolve("Flg.6"), ("ENSMUSG00000102439", "Flg"))
        self.assertEqual(self.resolve("Rp1.1"), ("ENSMUSG00000025900", "Rp1"))

    def test_versions_and_exact_identifiers(self) -> None:
        self.assertEqual(self.resolve("NM_010306.4"), ("ENSMUSG00000000001", "Gnai3"))
        self.assertEqual(self.resolve("ENSMUSG00000025900.7"), ("ENSMUSG00000025900", "Rp1"))
        self.assertEqual(self.resolve("RP1"), ("ENSMUSG00000025900", "Rp1"))  # current symbol before alias
        self.assertEqual(self.resolve("Abc.2"), ("ENSMUSG00000000003", "Xyz"))  # exact alias with a dot

    def test_unknown_symbols(self) -> None:
        self.assertEqual(self.resolve("MyNovelGene"), ("__unknown", "MyNovelGene"))
        self.assertEqual(self.resolve("MyNovelGene.1"), ("__unknown", "MyNovelGene.1"))


if __name__ == "__main__":
    unittest.main()
