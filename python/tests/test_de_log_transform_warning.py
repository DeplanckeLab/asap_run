"""DE warns about fold changes only when the input is not natural-log (log1p) values (--log-transform from asap_web)."""
from __future__ import annotations

import importlib.util
import os
import unittest

PYTHON_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(PYTHON_DIR, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class LogTransformWarningTest(unittest.TestCase):
    def test_both_scripts(self):
        for mod in (_load("de_v8", "de.v8.py"), _load("de_approx_v8", "de_approx.v8.py")):
            w = mod._log_transform_warning
            self.assertIsNone(w(True, "none"))            # counts: the script normalizes them itself
            self.assertIsNone(w(False, "ln"))             # LogNormalize, normalize_total + log1p
            self.assertIn("log2-transformed", w(False, "log2"))
            self.assertIn("neither counts nor log-transformed", w(False, "none"))
            for unknown in ("unknown", None, "", "#{input_matrix_log_transform}"):
                self.assertIn("check that the input matrix is log-normalized", w(False, unknown))


if __name__ == "__main__":
    unittest.main()
