#!/usr/bin/env python3
"""de.v8.py streaming path (wilcoxon / t-tests on a dense loom dataset) against scanpy's rank_genes_groups.

The streaming path never loads the matrix: it ranks only the non-zero values of each gene (zeros are one tie block)
and keeps per-group sums. On a small loom with ties, zeros and negative values it must give the p-values, FDR, log
fold changes and averages of run_scanpy_method / run_scanpy_all_markers, with and without the Wilcoxon tie
correction, for count and non-count input.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
import warnings

import h5py
import numpy as np

PYTHON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PYTHON_DIR)
os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.gettempdir())

_spec = importlib.util.spec_from_file_location("de_v8", os.path.join(PYTHON_DIR, "de.v8.py"))
de = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(de)

N_GENES, N_CELLS = 40, 900


def _write_loom(path: str) -> np.ndarray:
    rng = np.random.default_rng(3)
    counts = rng.poisson(rng.gamma(0.3, 2.0, size=(N_GENES, 1)), size=(N_GENES, N_CELLS)).astype(np.float32)
    counts[:, 700:800] *= 3                        # some differential expression
    counts[5] = 0                                  # undetected gene
    counts[6] = 2                                  # constant gene
    counts[7, :] = 0
    counts[7, ::3] = 1                             # one big tie block besides the zeros
    scaled = (counts - counts.mean(axis=1, keepdims=True)).astype(np.float32)  # negative values below the zeros
    scaled[:, ::7] = 0
    labels = np.array([f"g{i % 4}" for i in range(N_CELLS)], dtype=object)
    labels[700:800] = "g3"
    with h5py.File(path, "w") as hf:
        hf.create_dataset("matrix", data=counts, chunks=(16, 128), compression="gzip")
        hf.create_dataset("layers/scaled", data=scaled, chunks=(16, 128), compression="gzip")
        hf.create_dataset("col_attrs/grp", data=labels, dtype=h5py.string_dtype())
        hf.create_dataset("col_attrs/_Depth", data=counts.sum(axis=0).astype(np.float64))
    return labels


class StreamScanpyEquivalenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.loom = os.path.join(cls.tmp.name, "t.loom")
        cls.labels = _write_loom(cls.loom)
        warnings.simplefilter("ignore", RuntimeWarning)  # scanpy: log2 of negative means, 0/0 z-scores

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _matrix(self, dataset: str) -> np.ndarray:
        with h5py.File(self.loom, "r") as f:
            return f[dataset][:].astype(np.float64)

    def _check(self, got, expected) -> None:
        names = ("pvals", "padj", "lfc", "ave_g1", "ave_g2")
        for name, g, e in zip(names, got, expected):
            np.testing.assert_allclose(g, e, rtol=1e-9, atol=1e-12, err_msg=name)

    def _for_each_case(self, fn) -> None:
        default = de.WILCOXON_TIE_CORRECT
        for tie_correct in (False, True):
            de.WILCOXON_TIE_CORRECT = tie_correct
            for dataset, is_count in (("/matrix", True), ("/layers/scaled", False)):
                for method in ("wilcoxon", "t-test", "t-test_overestim_var"):
                    with self.subTest(tie_correct=tie_correct, dataset=dataset, method=method):
                        fn(dataset, is_count, method)
        de.WILCOXON_TIE_CORRECT = default

    def test_pairwise(self) -> None:
        cell_group = np.zeros(N_CELLS, dtype=int)
        cell_group[self.labels == "g3"] = 1
        cell_group[self.labels == "g1"] = 2

        def case(dataset, is_count, method):
            keep = np.flatnonzero(cell_group > 0)
            expected = de.run_scanpy_method(self._matrix(dataset)[:, keep], cell_group[keep], [], method, is_count)
            stream = de.StreamInput(self.loom, dataset, N_CELLS)
            got = de.run_stream_pairwise(stream, cell_group, method, is_count, self.labels,
                                         np.ones(N_CELLS, dtype=bool), "all-groups")
            self._check(got[:5], expected)

        self._for_each_case(case)

    def test_all_markers(self) -> None:
        groups = sorted(set(self.labels.tolist()))

        def case(dataset, is_count, method):
            expected = de.run_scanpy_all_markers(self._matrix(dataset), self.labels.astype(str), [], method, is_count)
            stream = de.StreamInput(self.loom, dataset, N_CELLS)
            got = de.run_stream_all_markers(stream, self.labels, groups, method, is_count)
            for grp in groups:
                self._check(got[grp][:5], expected[grp])

        self._for_each_case(case)


if __name__ == "__main__":
    unittest.main()
