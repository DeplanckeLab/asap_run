#!/usr/bin/env python3
"""feature_name of genes not in the DB (Accession "__unknown") after fix_feature_name.v8.py.

parse.v8.py names such a gene by the user's identifier, but compute_feature_names fell back to the Accession and
fix_feature_name.v8.py overwrote every one of them with "__unknown".
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from unittest import mock

import h5py
import numpy as np

PYTHON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PYTHON_DIR)  # python/ (scripts live there)

import ensembl_release_names  # noqa: E402

_spec = importlib.util.spec_from_file_location("fix_feature_name_v8", os.path.join(PYTHON_DIR, "fix_feature_name.v8.py"))
fix_feature_name = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fix_feature_name)

ACCESSIONS = ["ENSMUSG00000025900", "__unknown", "__unknown", "ERCC-00002", "__unknown"]
BIOTYPES = ["protein_coding", "__unknown", "__unknown", "spike-in", "__unknown"]
ORIGINAL = ["Rp1", "MyNovelGene", "", "ERCC-00002", ""]
GENES = ["Rp1", "MyNovelGene", "OnlyInGene", "ERCC-00002", ""]
RELEASE_NAMES = {"ENSMUSG00000025900": "Rp1"}


def _fake_names(**_kwargs):
    return dict(RELEASE_NAMES)


class ComputeFeatureNamesTest(unittest.TestCase):
    def test_unknown_genes_are_named_by_their_original_identifier(self) -> None:
        with mock.patch.object(ensembl_release_names, "load_ensembl_release_gene_names", _fake_names):
            names = ensembl_release_names.compute_feature_names(
                accessions=ACCESSIONS, biotypes=BIOTYPES, ensembl_subdomain="vertebrates",
                ensembl_db_name="mus_musculus_core_110_39", release=110,
                original_names=["Rp1", "MyNovelGene", "OnlyInGene", "ERCC-00002", ""])
        self.assertEqual(names, ["Rp1", "MyNovelGene", "OnlyInGene", "ERCC-00002 (spike-in control)", "unknown"])

    def test_without_original_names_never_writes_unknown_accession(self) -> None:
        with mock.patch.object(ensembl_release_names, "load_ensembl_release_gene_names", _fake_names):
            names = ensembl_release_names.compute_feature_names(
                accessions=ACCESSIONS, biotypes=BIOTYPES, ensembl_subdomain="vertebrates",
                ensembl_db_name="mus_musculus_core_110_39", release=110)
        self.assertEqual(names, ["Rp1", "unknown", "unknown", "ERCC-00002 (spike-in control)", "unknown"])


class FixLoomTest(unittest.TestCase):
    def test_fix_loom_uses_original_gene_then_gene(self) -> None:
        s = h5py.string_dtype()
        with tempfile.TemporaryDirectory() as tmp:
            loom = os.path.join(tmp, "in.loom")
            with h5py.File(loom, "w") as hf:
                hf.create_dataset("matrix", data=np.zeros((len(ACCESSIONS), 3), dtype=np.float32))
                for name, values in (("Accession", ACCESSIONS), ("feature_biotype", BIOTYPES),
                                     ("Original_Gene", ORIGINAL), ("Gene", GENES),
                                     ("feature_name", ["Rp1", "MyNovelGene", "OnlyInGene", "x", "y"])):
                    hf.create_dataset(f"row_attrs/{name}", data=np.array(values, dtype=object), dtype=s)
                hf.create_dataset("attrs/ensembl_release", data=110)
                hf.create_dataset("attrs/ensembl_database", data="Ensembl", dtype=s)
                hf.create_dataset("attrs/organism_ontology_term_id", data="NCBITaxon:10090", dtype=s)
            with mock.patch.object(ensembl_release_names, "load_ensembl_release_gene_names", _fake_names):
                report = fix_feature_name.fix_loom(loom, dburl=None, ensembl_db_name="mus_musculus_core_110_39",
                                                   ensembl_subdomain="vertebrates", dry_run=True, schema_only=False)
        # Before: ["Rp1", "__unknown", "__unknown", ..., "__unknown"].
        self.assertEqual(report["feature_names"],
                         ["Rp1", "MyNovelGene", "OnlyInGene", "ERCC-00002 (spike-in control)", "unknown"])


if __name__ == "__main__":
    unittest.main()
