#!/usr/bin/env python3
"""parse.v8.py writes the parsing-page checks itself (asap_web used to compute them from output.json counts).

errors: the dataset is too small, not a count matrix, or many genes are not in Ensembl (parsing still succeeds).
notes: a few genes not found, the share of zeros. Counts left at -1 were not computed and are not checked.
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


def result(**counts):
    base = {"nber_rows": 2000, "nber_cols": 500, "nber_not_found_genes": 0, "nber_zeros": 900000, "is_count_table": 1}
    base.update(counts)
    return base


class ParsingCheckMessagesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.check = staticmethod(_load_parse_module().parsing_check_messages)

    def test_clean_count_matrix_has_only_the_zeros_note(self) -> None:
        errors, notes = self.check(result(), "Homo sapiens")
        self.assertEqual(errors, [])
        self.assertEqual(notes, ["90.0% of values are zeros"])

    def test_too_few_rows_and_columns(self) -> None:
        errors, _ = self.check(result(nber_rows=2, nber_cols=2, nber_zeros=0), "Homo sapiens")
        self.assertEqual(len(errors), 2)
        self.assertIn("fewer than 3 genes (rows)", errors[0])
        self.assertIn("fewer than 3 cells or samples (columns)", errors[1])

    def test_no_column_points_at_the_delimiter(self) -> None:
        errors, notes = self.check(result(nber_cols=0), "Homo sapiens")
        self.assertEqual(len(errors), 1)
        self.assertIn("in particular the delimiter", errors[0])
        self.assertEqual(notes, [])  # no zeros note without columns

    def test_not_a_count_matrix(self) -> None:
        errors, _ = self.check(result(is_count_table=0), "Homo sapiens")
        self.assertEqual(len(errors), 1)
        self.assertIn("non-integer values (floats)", errors[0])

    def test_genes_not_found_note_below_5_percent_error_from_5_percent(self) -> None:
        errors, notes = self.check(result(nber_not_found_genes=40), "Homo sapiens")
        self.assertEqual(errors, [])
        self.assertIn("40 (2.0%) genes were not found in Ensembl", notes)

        errors, _ = self.check(result(nber_not_found_genes=100), "Mus musculus")
        self.assertEqual(len(errors), 1)
        self.assertIn("100 (5.0%) genes were not found in Ensembl", errors[0])
        self.assertIn("(now Mus musculus)", errors[0])

    def test_counts_not_computed_are_not_checked(self) -> None:
        errors, notes = self.check({"nber_rows": -1, "nber_cols": -1, "nber_not_found_genes": -1, "nber_zeros": -1,
                                    "is_count_table": -1}, None)
        self.assertEqual((errors, notes), ([], []))


if __name__ == "__main__":
    unittest.main()
