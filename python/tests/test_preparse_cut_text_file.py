#!/usr/bin/env python3
"""preparse.v8.py stops on a text file cut short (it ends in the middle of a row shorter than the first data row).

Project j161m7 uploaded such a file: preparse counted the complete rows and showed a count matrix, and only the later
steps failed. A complete file without a final newline is not cut, and its last row is now counted.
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


def _load_preparse_module():
    spec = importlib.util.spec_from_file_location("preparse_v8", os.path.join(PYTHON_DIR, "preparse.v8.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules["preparse_v8"] = module
    spec.loader.exec_module(module)
    return module


class PreparseCutTextFileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.m = _load_preparse_module()

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.m._OUTPUT_DIR = self.tmp.name  # main() sets it from -o: ErrorJSON writes output.json there

    def tearDown(self) -> None:
        self.m._OUTPUT_DIR = None
        self.tmp.cleanup()

    def preparse(self, text: str, col: str = "first", header: str = "true") -> dict:
        path = os.path.join(self.tmp.name, "matrix.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        args = SimpleNamespace(delim="\\t", header=header, col=col, o=self.tmp.name)
        try:
            self.m.TextHandler.preparse(args, path)
        except SystemExit:
            pass
        with open(os.path.join(self.tmp.name, "output.json"), encoding="utf-8") as f:
            return json.load(f)

    def test_cut_file_is_refused_with_the_row_name(self) -> None:
        out = self.preparse("\tc1\tc2\tc3\tc4\nA1BG\t0\t1\t2\t0\nACAT1\t3\t0\t1\t5\nATG3\t1\t0")
        message = out["displayed_error"]
        self.assertIn("cut short: its last row (ATG3) has 2 values where the first row has 4", message)
        self.assertIn("Upload the complete file again", message)

    def test_cut_file_without_row_names(self) -> None:
        out = self.preparse("1\t2\t3\n4\t5\t6\n7", col="none", header="false")
        self.assertIn("its last row has 1 values where the first row has 3", out["displayed_error"])

    def test_complete_file_without_final_newline_counts_its_last_row(self) -> None:
        out = self.preparse("\tc1\tc2\nA\t1\t2\nB\t0\t5")
        self.assertNotIn("displayed_error", out)
        self.assertEqual(out["list_groups"][0]["nber_rows"], 2)

    def test_complete_file_with_final_newline(self) -> None:
        out = self.preparse("\tc1\tc2\nA\t1\t2\nB\t0\t5\n")
        self.assertNotIn("displayed_error", out)
        self.assertEqual(out["list_groups"][0]["nber_rows"], 2)

    def test_single_data_row_is_not_called_cut(self) -> None:
        out = self.preparse("\tc1\tc2\nA\t1\t2")
        self.assertNotIn("displayed_error", out)
        self.assertEqual(out["list_groups"][0]["nber_rows"], 1)


if __name__ == "__main__":
    unittest.main()
