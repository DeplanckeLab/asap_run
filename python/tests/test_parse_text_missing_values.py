#!/usr/bin/env python3
"""parse.v8.py refuses a text matrix with empty or NaN values instead of writing NaN into /matrix.

A file cut short (interrupted upload or export) ends with a row shorter than the others: polars fills the missing
fields with null, which used to reach /matrix as NaN and break normalization, HVG, PCA and doublet calling.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

PYTHON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PYTHON_DIR)  # python/ (scripts live there)


def _load_parse_module():
    spec = importlib.util.spec_from_file_location("parse_v8", os.path.join(PYTHON_DIR, "parse.v8.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules["parse_v8"] = module
    spec.loader.exec_module(module)
    return module


class TextMissingValuesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.m = _load_parse_module()

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.m._OUTPUT_DIR = self.tmp.name

    def tearDown(self) -> None:
        self.m._OUTPUT_DIR = None
        self.tmp.cleanup()

    def scan(self, text: str):
        path = os.path.join(self.tmp.name, "matrix.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        args = SimpleNamespace(delim="\\t", header="true", col="first")
        return self.m.TextHandler._scan_text_matrix(args, path)

    def scan_error(self, text: str) -> str:
        with self.assertRaises(SystemExit):
            self.scan(text)
        with open(os.path.join(self.tmp.name, "output.json"), encoding="utf-8") as f:
            return json.load(f)["displayed_error"]

    def test_cut_last_row_is_reported_as_a_cut_file(self) -> None:
        text = "\tc1\tc2\tc3\tc4\nA1BG\t0\t1\t2\t0\nACAT1\t3\t0\t1\t5\nATG3\t1\t0"  # no final newline, 2 of 4 values
        message = self.scan_error(text)
        self.assertIn("cut short", message)
        self.assertIn("ATG3", message)
        self.assertIn("has 2 values where the other rows have 4", message)
        self.assertIn("Upload the complete file again", message)

    def test_empty_value_inside_the_matrix(self) -> None:
        message = self.scan_error("\tc1\tc2\tc3\nA\t1\t\t3\nB\t4\t5\t6\n")
        self.assertIn("1 empty or NaN values in 1 rows", message)
        self.assertIn("row A, column c2", message)
        self.assertNotIn("cut short", message)

    def test_nan_text_value(self) -> None:
        message = self.scan_error("\tc1\tc2\nA\t1\t2\nB\tNaN\t5\n")
        self.assertIn("1 empty or NaN values in 1 rows", message)
        self.assertIn("row B, column c1", message)

    def test_short_last_row_with_other_gaps_is_not_called_cut(self) -> None:
        message = self.scan_error("\tc1\tc2\tc3\nA\t1\t\t3\nB\t4")
        self.assertIn("3 empty or NaN values in 2 rows", message)
        self.assertNotIn("cut short", message)

    def test_complete_file_passes(self) -> None:
        genes_raw, _, cells, num_df = self.scan("\tc1\tc2\nA\t1\t2\nB\t0\t5")
        self.assertEqual(genes_raw, ["A", "B"])
        self.assertEqual(cells, ["c1", "c2"])
        self.assertEqual(num_df.shape, (2, 2))

    def test_trailing_delimiter_on_every_row_still_passes(self) -> None:
        genes_raw, _, cells, num_df = self.scan("\tc1\tc2\t\nA\t1\t2\t\nB\t0\t5\t\n")
        self.assertEqual(cells, ["c1", "c2"])
        self.assertEqual(num_df.shape, (2, 2))


if __name__ == "__main__":
    unittest.main()
