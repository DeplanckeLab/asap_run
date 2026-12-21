#!/usr/bin/env python3
"""jackstraw.v8.py against a naive JackStraw (the PCA of the shuffled matrix rerun for every replicate).

Seurat's JackStraw reruns RunPCA on the scaled matrix after permuting a few features. jackstraw.v8.py never reruns a
PCA over the cells: a replicate changes only the rows and columns of X'X that belong to the permuted features, so it
updates those and takes the top eigenvectors of the features x features matrix. With the same draws, the loadings of
the shuffled features must equal those of a full SVD of the shuffled matrix to rounding, and so must the empirical
p-values and the PC scores. Also checked: ScoreJackStraw's prop.test against values printed by R 4.5.2, Seurat's
minimum of 3 shuffled features, dims close to the number of features, constant features, both eigensolvers
(dense LAPACK for small problems, ARPACK above 256 features), and the Loom outputs.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

PYTHON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PYTHON_DIR)

_spec = importlib.util.spec_from_file_location("jackstraw_v8", os.path.join(PYTHON_DIR, "jackstraw.v8.py"))
js = importlib.util.module_from_spec(_spec)
sys.modules["jackstraw_v8"] = js   # the reader processes receive _read_task by its module and name
_spec.loader.exec_module(js)


def make_matrix(n_features: int, n_cells: int, n_factors: int, seed: int, dtype=np.float64, extreme: bool = True) -> np.ndarray:
    """Scaled-like features x cells matrix: n_factors groups of features driven by cell factors, plus noise; every
    feature centred and scaled, then clipped at 10 as ScaleData does (so the means are not exactly 0). extreme: 5% of
    the cells get 4 times larger values (clipped values; also a structure shared by all features)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_features, n_cells))
    for k in range(n_factors):
        members = rng.choice(n_features, size=max(2, n_features // (2 * n_factors)), replace=False)
        x[members] += np.outer(rng.uniform(0.8, 2.0, len(members)) * rng.choice([-1, 1], len(members)),
                               (k + 2.0) * rng.standard_normal(n_cells))
    if extreme:
        x[:, : n_cells // 20] *= 4.0
    x = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, ddof=1, keepdims=True)
    return np.minimum(x, 10.0).astype(dtype)


def naive_jackstraw(x: np.ndarray, n_pcs: int, num_replicate: int, prop_freq: float, seed: int, shuffles=None):
    """Seurat's JackStraw with the draws of jackstraw.v8.py: loadings = right singular vectors of the cells x features
    matrix (RunPCA does not centre), recomputed by a full SVD of the shuffled matrix for every replicate."""
    g = x.shape[0]
    s = js.n_shuffled_features(g, prop_freq) if shuffles is None else len(shuffles[0][0])
    x64 = np.asarray(x, dtype=np.float64)
    loadings = np.linalg.svd(x64.T, full_matrices=True)[2][:n_pcs].T
    features, fake = [], []
    for r in range(num_replicate):
        genes, p = js.draw_shuffle(x, seed, r, s, shuffles=shuffles)
        shuffled = x64.copy()
        shuffled[genes] = p
        vt = np.linalg.svd(shuffled.T, full_matrices=True)[2]
        features.append(genes)
        fake.append(vt[:n_pcs].T[genes])
    return loadings, np.array(features), np.array(fake)


class ExactUpdateTest(unittest.TestCase):
    def assert_same_as_naive(self, x, n_pcs, num_replicate, prop_freq, seed=7, workers=2, atol=1e-9, **kw):
        res = js.jackstraw_matrix(x, n_pcs, num_replicate, prop_freq, 1e-5, seed, workers, **kw)
        loadings, features, fake = naive_jackstraw(x, n_pcs, num_replicate, prop_freq, seed, kw.get("shuffles"))
        np.testing.assert_array_equal(res["features"], features)
        np.testing.assert_allclose(np.abs(res["loadings"]), np.abs(loadings), atol=atol, rtol=0)
        np.testing.assert_allclose(np.abs(res["fake"]), np.abs(fake), atol=atol, rtol=0)
        # the eigenvectors differ from the singular vectors only by their sign
        dots = np.abs(np.einsum("rsk,rsk->rk", res["fake"], fake))
        np.testing.assert_allclose(dots, np.einsum("rsk,rsk->rk", fake, fake), atol=atol, rtol=0)
        emp = js.empirical_pvalues(loadings, fake.reshape(-1, n_pcs))
        np.testing.assert_array_equal(res["empirical_p"], emp)
        np.testing.assert_array_equal(res["pc_pvalues"], js.score_pcs(emp, 1e-5)[0])
        return res

    def test_more_cells_than_features(self):
        x = make_matrix(120, 400, 4, seed=1)
        res = self.assert_same_as_naive(x, 10, 12, 0.05)
        self.assertEqual(res["features"].shape, (12, 6))
        self.assertEqual(res["fake"].shape, (12, 6, 10))

    def test_fewer_cells_than_features(self):
        x = make_matrix(150, 60, 3, seed=2)
        self.assert_same_as_naive(x, 12, 8, 0.04)

    def test_float32_matrix(self):
        # single-precision storage: the sums are still accumulated in double precision
        x = make_matrix(100, 300, 3, seed=3, dtype=np.float32)
        self.assert_same_as_naive(x, 8, 6, 0.05)

    def test_uncentered_matrix(self):
        # nothing in the update relies on centred features
        x = make_matrix(80, 250, 3, seed=4) + np.random.default_rng(0).uniform(-2, 2, size=(80, 1))
        self.assert_same_as_naive(x, 8, 6, 0.05)

    def test_several_batches_and_cell_blocks(self):
        # double precision: one BLAS call per product; single precision, or rows that are not contiguous: products
        # summed over blocks of cells, copied by one or several threads
        x = make_matrix(90, 333, 3, seed=5)
        saved = js.SHUFFLE_RAM_BYTES, js.PRODUCT_BLOCK_BYTES, js.COPY_ROWS
        try:
            js.SHUFFLE_RAM_BYTES = 8 * 4 * 333 * 3      # 3 replicates of 4 features per batch
            js.PRODUCT_BLOCK_BYTES = 8 * 90 * 50        # blocks of at most 50 cells
            js.COPY_ROWS = 7
            self.assert_same_as_naive(x, 8, 10, 0.05, workers=3)
            self.assert_same_as_naive(x.astype(np.float32), 8, 10, 0.05, workers=3)
            self.assert_same_as_naive(x.astype(np.float32), 8, 10, 0.05, workers=1)
            self.assert_same_as_naive(np.asfortranarray(x), 8, 10, 0.05, workers=3)
        finally:
            js.SHUFFLE_RAM_BYTES, js.PRODUCT_BLOCK_BYTES, js.COPY_ROWS = saved

    def test_products_by_blocks(self):
        rng = np.random.default_rng(11)
        x, p = rng.standard_normal((37, 501)), rng.standard_normal((9, 501))
        saved = js.PRODUCT_BLOCK_BYTES, js.COPY_ROWS
        try:
            js.PRODUCT_BLOCK_BYTES, js.COPY_ROWS = 8 * 46 * 64, 5
            with ThreadPoolExecutor(3) as threads:
                for xx, pp, th in ((x, p, None), (x.astype(np.float32), p, threads), (np.asfortranarray(x), p, threads),
                                   (x, np.asfortranarray(p), None)):
                    x64 = np.asarray(xx, dtype=np.float64)
                    np.testing.assert_allclose(js.gram(xx, th), x64 @ x64.T, rtol=1e-12, atol=1e-12)
                    np.testing.assert_allclose(js.cross(xx, pp, th), x64 @ p.T, rtol=1e-12, atol=1e-12)
        finally:
            js.PRODUCT_BLOCK_BYTES, js.COPY_ROWS = saved

    def test_at_least_three_features_shuffled(self):
        # 40 features x 1% = 0.4: Seurat shuffles 3
        self.assertEqual(js.n_shuffled_features(40, 0.01), 3)
        self.assertEqual(js.n_shuffled_features(2000, 0.01), 20)
        self.assertEqual(js.n_shuffled_features(100, 0.29), 28)   # R truncates 0.29 * 100 = 28.999999999999996
        x = make_matrix(40, 200, 2, seed=6)
        res = self.assert_same_as_naive(x, 5, 10, 0.01)
        self.assertEqual(res["features"].shape, (10, 3))
        self.assertTrue(all(len(set(row)) == 3 for row in res["features"].tolist()))

    def test_dims_close_to_number_of_features(self):
        x = make_matrix(12, 150, 2, seed=8)
        self.assert_same_as_naive(x, 11, 10, 0.25, atol=1e-8)   # n_pcs = features - 1, RunPCA's maximum
        self.assert_same_as_naive(x, 12, 4, 0.25, atol=1e-8)    # every eigenvector

    def test_all_features_shuffled(self):
        x = make_matrix(20, 120, 2, seed=9)
        res = self.assert_same_as_naive(x, 6, 4, 1.0)
        self.assertEqual(res["features"].shape, (4, 20))

    def test_arpack_solver(self):
        # above DENSE_MAX_FEATURES features a replicate's eigenproblem (diagonal + rank 2s in the eigenbasis of X'X)
        # is solved by ARPACK instead of dense LAPACK
        x = make_matrix(90, 300, 3, seed=10)
        dense = js.jackstraw_matrix(x, 8, 6, 0.05, 1e-5, 3, 2)
        arpack = self.assert_same_as_naive(x, 8, 6, 0.05, seed=3, dense_max=0)
        np.testing.assert_allclose(np.abs(arpack["fake"]), np.abs(dense["fake"]), atol=1e-9, rtol=0)
        np.testing.assert_allclose(arpack["eigenvalues"], dense["eigenvalues"], rtol=1e-12)

    def test_arpack_solver_larger(self):
        x = make_matrix(300, 500, 5, seed=15)
        self.assertGreater(x.shape[0], js.DENSE_MAX_FEATURES)
        self.assert_same_as_naive(x, 20, 6, 0.02, atol=1e-8)

    def test_replayed_shuffles(self):
        # given draws (those exported from Seurat's JackRandom in bench/jackstraw) instead of numpy's
        x = make_matrix(60, 200, 2, seed=11)
        rng = np.random.default_rng(5)
        shuffles = [(rng.choice(60, 4, replace=False), np.array([rng.permutation(200) for _ in range(4)])) for _ in range(5)]
        res = self.assert_same_as_naive(x, 6, 5, 0.05, shuffles=shuffles)
        np.testing.assert_array_equal(res["features"], np.array([s[0] for s in shuffles]))

    def test_seed_and_workers(self):
        x = make_matrix(100, 300, 3, seed=12)
        a = js.jackstraw_matrix(x, 8, 12, 0.05, 1e-5, 42, 1)
        b = js.jackstraw_matrix(x, 8, 12, 0.05, 1e-5, 42, 4)
        c = js.jackstraw_matrix(x, 8, 12, 0.05, 1e-5, 43, 4)
        np.testing.assert_array_equal(a["features"], b["features"])
        np.testing.assert_allclose(a["fake"], b["fake"], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(a["empirical_p"], b["empirical_p"])
        self.assertFalse(np.array_equal(a["features"], c["features"]))
        # a replicate does not depend on the number of replicates
        d = js.jackstraw_matrix(x, 8, 5, 0.05, 1e-5, 42, 2)
        np.testing.assert_array_equal(d["features"], a["features"][:5])

    def test_shuffle_keeps_the_values_of_each_feature(self):
        x = make_matrix(30, 500, 2, seed=13)
        genes, p = js.draw_shuffle(x, 1, 0, 5)
        for j, g in enumerate(genes):
            np.testing.assert_array_equal(np.sort(p[j]), np.sort(x[g]))
            self.assertFalse(np.array_equal(p[j], x[g]))
        self.assertFalse(np.array_equal(np.argsort(p[0]), np.argsort(p[1])))   # one permutation per feature

    def test_signal_and_noise_pcs(self):
        # 4 planted factors: PCs 1-4 significant, the next ones are noise
        x = make_matrix(400, 1500, 4, seed=14, extreme=False)
        res = js.jackstraw_matrix(x, 10, 100, 0.02, 1e-5, 1, 4)
        self.assertTrue((res["pc_pvalues"][:4] < 1e-10).all(), res["pc_pvalues"])
        self.assertTrue((res["pc_pvalues"][4:] > 0.05).all(), res["pc_pvalues"])


class ScoreTest(unittest.TestCase):
    # suppressWarnings(prop.test(x = c(x1, x2), n = c(n, n))$p.value), R 4.5.2 (image asap_run:bench-v8.13)
    R_PROP_TEST = [((5, 0, 2000), 0.073458177232810104), ((1, 0, 2000), 1.0), ((2000, 0, 2000), 0.0),
                   ((37, 0, 2000), 2.7489606392628323e-09), ((3, 1, 150000), 0.61707273032828014),
                   ((1, 1, 5000), 1.0), ((120, 3, 300000), 1.3124475502482049e-25),
                   ((2, 5, 700), 0.44855522413138738), ((700, 699, 700), 0.9999999999999476),
                   ((14, 0, 13714), 0.00051031430289454668)]

    def test_prop_test_as_r(self):
        for (x1, x2, n), expected in self.R_PROP_TEST:
            got = js.prop_test_pvalue(x1, x2, n)
            if expected == 0.0:
                self.assertEqual(got, 0.0)
            else:
                self.assertAlmostEqual(got / expected, 1.0, places=9, msg=f"prop.test({x1}, {x2}, {n})")

    def test_prop_test_as_scipy(self):
        from scipy.stats import chi2_contingency
        for x1, x2, n in [(5, 0, 2000), (37, 2, 2000), (300, 20, 30000), (9, 9, 100), (17, 40, 500)]:
            expected = chi2_contingency([[x1, n - x1], [x2, n - x2]], correction=True)[1]
            self.assertAlmostEqual(js.prop_test_pvalue(x1, x2, n) / expected, 1.0, places=9)

    def test_score_pcs(self):
        emp = np.full((2000, 3), 0.5)
        emp[:37, 0] = 0.0          # 37 features under the threshold
        emp[:5, 1] = 1e-5          # <= threshold counts
        scores, n_sig = js.score_pcs(emp, 1e-5)
        self.assertEqual(n_sig.tolist(), [37, 5, 0])
        self.assertAlmostEqual(scores[0] / 2.7489606392628323e-09, 1.0, places=9)
        self.assertAlmostEqual(scores[1] / 0.073458177232810104, 1.0, places=9)
        self.assertEqual(scores[2], 1.0)   # ScoreJackStraw: 1 when no feature passes

    def test_empirical_pvalues(self):
        # EmpiricalP: sum(nullval > x) / length(nullval), on absolute values
        fake = np.array([[0.1], [-0.2], [0.3], [-0.4]])
        loadings = np.array([[0.05], [-0.2], [0.25], [0.5]])
        np.testing.assert_array_equal(js.empirical_pvalues(loadings, fake).ravel(), [1.0, 0.5, 0.5, 0.0])

    def test_qq_table(self):
        emp = np.array([[0.3, 0.9], [0.1, 0.2], [0.2, 0.5], [0.0, 0.1], [0.5, 0.7]])
        qq = js.qq_table(emp)
        np.testing.assert_allclose(qq[:, 0], [0.1190476, 0.3095238, 0.5, 0.6904762, 0.8809524], atol=1e-7)  # ppoints(5)
        np.testing.assert_array_equal(qq[:, 1], [0.0, 0.1, 0.2, 0.3, 0.5])
        np.testing.assert_array_equal(qq[:, 2], [0.1, 0.2, 0.5, 0.7, 0.9])
        big = js.qq_table(np.random.default_rng(0).uniform(size=(5000, 2)), max_points=100)
        self.assertEqual(big.shape, (100, 3))
        self.assertAlmostEqual(big[0, 0], 0.5 / 5000)       # ppoints(5000)[1]
        self.assertAlmostEqual(big[-1, 0], 4999.5 / 5000)
        self.assertTrue((np.diff(big, axis=0) >= 0).all())


def _write_loom(path: str, scaled: np.ndarray, flags: np.ndarray, cells_first: bool = False, dtype="float64") -> None:
    n_genes, n_cells = scaled.shape
    with h5py.File(path, "w") as f:
        f.create_dataset("matrix", data=np.zeros((n_genes, n_cells), dtype=np.float32))
        data = scaled.T if cells_first else scaled
        f.create_dataset("layers/scaled", data=data.astype(dtype), chunks=(16, 16), compression="gzip", compression_opts=2)
        f.create_dataset("row_attrs/_StableID", data=np.arange(1, n_genes + 1))
        f.create_dataset("col_attrs/CellID", data=np.array([f"c{i}".encode() for i in range(n_cells)]))
        f.create_dataset("row_attrs/hvg", data=flags.astype(np.uint8))


def _args(loom: str, out_dir: str, **kw) -> argparse.Namespace:
    base = dict(loom=loom, o=out_dir, input_meta="/layers/scaled", output_meta="/row_attrs/_js", output_pc_meta=None,
                output_qq_meta=None, features="/row_attrs/hvg", n_pcs=6, num_replicate=10, prop_freq=0.05,
                score_thresh=1e-5, pc_thresh=0.05, seed=42, workers=1)
    base.update(kw)
    return argparse.Namespace(**base)


class LoomTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.loom = os.path.join(self.tmp.name, "t.loom")
        self.out = os.path.join(self.tmp.name, "out")
        rng = np.random.default_rng(21)
        self.n_genes, self.n_cells = 150, 230
        self.flags = np.zeros(self.n_genes, dtype=bool)
        self.flags[rng.choice(self.n_genes, 70, replace=False)] = True
        self.scaled = np.zeros((self.n_genes, self.n_cells))   # genes outside the features: constant, as scaling writes them
        self.scaled[self.flags] = make_matrix(70, self.n_cells, 3, seed=22)
        self.constant = np.flatnonzero(self.flags)[[3, 40]]    # two flagged genes without variance
        self.scaled[self.constant[0]] = 0.0
        self.scaled[self.constant[1]] = -1.5
        self.rows = np.setdiff1d(np.flatnonzero(self.flags), self.constant)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_cli(self, **kw) -> dict:
        try:
            js.jackstraw(_args(self.loom, self.out, **kw))
        except SystemExit as e:
            self.assertIn(e.code, (0, 1))
        with open(os.path.join(self.out, "output.json")) as f:
            return json.load(f)

    def test_constant_features_are_left_out(self):
        _write_loom(self.loom, self.scaled, self.flags)
        out = self.run_cli(prop_freq=0.04)   # 68 x 0.04 = 2.72 -> 3 features, with Seurat's warning
        expected = js.jackstraw_matrix(self.scaled[self.rows], 6, 10, 0.04, 1e-5, 42, 1)
        with h5py.File(self.loom, "r") as f:
            gene_p = f["row_attrs/_js"][()]
        np.testing.assert_array_equal(gene_p[self.rows], expected["empirical_p"])
        self.assertTrue(np.isnan(gene_p[self.constant]).all())
        self.assertEqual(out["jackstraw"]["n_features"], 68)
        self.assertEqual(out["jackstraw"]["n_shuffled_features"], 3)
        self.assertTrue(any("2 of the 70 selected features have no variance" in w for w in out["warnings"]))
        self.assertTrue(any("fewer than 3 features" in w for w in out["warnings"]))

    def test_outputs_one_reader(self):
        _write_loom(self.loom, self.scaled, self.flags)
        out = self.run_cli(prop_freq=0.04)
        self.check_outputs_with(out, 0.04)

    def test_outputs_parallel_readers(self):
        _write_loom(self.loom, self.scaled, self.flags)
        saved = js.READ_BLOCK_CELLS
        try:
            js.READ_BLOCK_CELLS = 32   # 8 blocks of cells, read by 3 forked processes
            out = self.run_cli(prop_freq=0.04, workers=3)
        finally:
            js.READ_BLOCK_CELLS = saved
        self.check_outputs_with(out, 0.04)

    def test_cells_first_float32_layer(self):
        _write_loom(self.loom, self.scaled, self.flags, cells_first=True, dtype="float32")
        out = self.run_cli(prop_freq=0.04, workers=2)
        self.check_outputs_with(out, 0.04, dtype=np.float32)
        self.assertEqual(out["jackstraw"]["precision"], "float32")

    def check_outputs_with(self, out: dict, prop_freq: float, dtype=np.float64) -> None:
        self.assertNotIn("displayed_error", out)
        expected = js.jackstraw_matrix(self.scaled[self.rows].astype(dtype), 6, 10, prop_freq, 1e-5, 42, 1)
        with h5py.File(self.loom, "r") as f:
            gene_p, pc, qq = f["row_attrs/_js"][()], f["attrs/_js_pc"][()], f["attrs/_js_qq"][()]
            self.assertEqual([str(v) for v in f["attrs/_js_pc"].attrs["column_names"]],
                             ["pc", "p_value", "n_features_below_score_thresh"])
            self.assertEqual([str(v) for v in f["attrs/_js_qq"].attrs["column_names"]],
                             ["theoretical"] + [f"PC{i}" for i in range(1, 7)])
        self.assertEqual(gene_p.shape, (self.n_genes, 6))
        np.testing.assert_array_equal(gene_p[self.rows], expected["empirical_p"])
        self.assertTrue(np.isnan(gene_p[np.setdiff1d(np.arange(self.n_genes), self.rows)]).all())   # not features, or constant
        np.testing.assert_array_equal(pc[:, 0], np.arange(1, 7))
        np.testing.assert_array_equal(pc[:, 1], expected["pc_pvalues"])
        np.testing.assert_array_equal(pc[:, 2], expected["n_significant_features"])
        np.testing.assert_array_equal(qq, js.qq_table(expected["empirical_p"]))
        self.assertEqual(out["jackstraw"]["pc_pvalues"], expected["pc_pvalues"].tolist())
        self.assertEqual(out["jackstraw"]["significant_pcs"],
                         [int(i + 1) for i in np.flatnonzero(expected["pc_pvalues"] < 0.05)])
        meta = {m["name"]: m for m in out["metadata"]}
        self.assertEqual([meta[k]["on"] for k in ("/row_attrs/_js", "/attrs/_js_pc", "/attrs/_js_qq")], ["GENE", "GLOBAL", "GLOBAL"])
        self.assertEqual((meta["/row_attrs/_js"]["nber_rows"], meta["/row_attrs/_js"]["nber_cols"]), (self.n_genes, 6))
        self.assertEqual((meta["/attrs/_js_pc"]["nber_rows"], meta["/attrs/_js_pc"]["nber_cols"]), (6, 3))
        self.assertEqual((meta["/attrs/_js_qq"]["nber_rows"], meta["/attrs/_js_qq"]["nber_cols"]), (len(self.rows), 7))

    def test_n_pcs_capped(self):
        flags = np.zeros(self.n_genes, dtype=bool)
        flags[self.rows[:5]] = True
        _write_loom(self.loom, self.scaled, flags)
        out = self.run_cli(n_pcs=20, prop_freq=0.5)
        self.assertEqual(out["jackstraw"]["n_pcs"], 4)   # features - 1
        self.assertTrue(any("n_pcs capped from 20 to 4" in w for w in out["warnings"]))

    def test_too_few_features(self):
        flags = np.zeros(self.n_genes, dtype=bool)
        flags[self.rows[:2]] = True
        flags[self.constant] = True
        _write_loom(self.loom, self.scaled, flags)
        out = self.run_cli()
        self.assertIn("Too few features", out["displayed_error"])

    def test_nan_values(self):
        scaled = self.scaled.copy()
        scaled[self.rows[4], 17] = np.nan
        _write_loom(self.loom, scaled, self.flags)
        out = self.run_cli(workers=2)
        self.assertIn("NaN or infinite values", out["displayed_error"])

    def test_bad_paths(self):
        _write_loom(self.loom, self.scaled, self.flags)
        self.assertIn("not found in LOOM file", self.run_cli(input_meta="/layers/missing")["displayed_error"])
        self.assertIn("must be under /row_attrs/", self.run_cli(output_meta="/col_attrs/x")["displayed_error"])
        self.assertIn("--features path", self.run_cli(features="/row_attrs/none")["displayed_error"])


if __name__ == "__main__":
    unittest.main()
