"""integration_scvi.v8.py honours its contract with integration.v8.R: it reads the h5ad BPCells writes, re-executes itself
with the scVI environment's interpreter, writes /latent (n_cells x n_latent, float32, obs order) and output.json, and
stops with a displayed_error the user can act on (non-integer values, too few cells, missing environment).

Run inside an image with /opt/scvi_env (Dockerfile.v8.13, or the thin asap_run:scvi-test):
    docker run --rm -v $PWD/python:/w:ro -w /w asap_run:scvi-test python3 -m unittest tests.test_integration_scvi -v
The training tests are skipped where the scVI environment is missing.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np
import scipy.sparse as sp

PYTHON_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(PYTHON_DIR, "integration_scvi.v8.py")
SCVI_PYTHON = "/opt/scvi_env/bin/python"
HAS_SCVI_ENV = os.access(SCVI_PYTHON, os.X_OK) or importlib.util.find_spec("scvi") is not None


def write_bpcells_h5ad(path, counts, fmt="csr", dtype=np.uint32, cell_names=None, gene_names=None):
    """counts (cells x genes) in the layout of BPCells::write_matrix_anndata_hdf5 (BPCells 0.3.1): X a csr_matrix group
    with a uint32 shape attribute, uint32 indices and int64 indptr; obs/var dataframes indexed by 'bpcells_name'."""
    n_cells, n_genes = counts.shape
    m = sp.csr_matrix(counts) if fmt == "csr" else sp.csc_matrix(counts)
    with h5py.File(path, "w") as f:
        x = f.create_group("X")
        x.attrs["encoding-type"] = f"{fmt}_matrix"
        x.attrs["encoding-version"] = "0.1.0"
        x.attrs["shape"] = np.array([n_cells, n_genes], dtype=np.uint32)
        x.create_dataset("data", data=m.data.astype(dtype))
        x.create_dataset("indices", data=m.indices.astype(np.uint32))
        x.create_dataset("indptr", data=m.indptr.astype(np.int64))
        for grp, names in (("obs", cell_names or [f"cell{i}" for i in range(n_cells)]),
                           ("var", gene_names or [f"gene{j}" for j in range(n_genes)])):
            g = f.create_group(grp)
            g.attrs["_index"] = "bpcells_name"
            g.attrs["column-order"] = np.array(["bpcells_name"], dtype=h5py.string_dtype())
            g.attrs["encoding-type"] = "dataframe"
            g.attrs["encoding-version"] = "0.2.0"
            g.create_dataset("bpcells_name", data=np.array(names, dtype=object), dtype=h5py.string_dtype())


def synthetic(n_cells=480, n_genes=200, n_types=3, seed=0):
    """Poisson counts: cell types with distinct marker genes, batch B with a per-gene shift. Returns counts, types,
    batch labels, in a shuffled cell order."""
    rng = np.random.default_rng(seed)
    types = rng.integers(0, n_types, n_cells)
    batch = np.where(rng.random(n_cells) < 0.5, "A", "B")
    base = rng.gamma(1.0, 1.0, n_genes) + 0.2
    type_fac = np.ones((n_types, n_genes))
    for t in range(n_types):
        type_fac[t, t * 20:(t + 1) * 20] = 12.0      # 20 marker genes per type
    batch_fac = np.exp(rng.normal(0, 0.5, n_genes))
    mu = base * type_fac[types] * np.where(batch[:, None] == "B", batch_fac, 1.0)
    depth = rng.lognormal(np.log(1.0), 0.3, n_cells)[:, None]
    counts = rng.poisson(mu * depth).astype(np.float64)
    return counts, types, batch


class ScviContractTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="test_scvi_")

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def run_script(self, counts, batch, extra=(), env=None, **write_kw):
        inp, bf, out = (os.path.join(self.d, n) for n in ("scvi_input.h5ad", "scvi_batch.txt", "scvi_latent.h5"))
        write_bpcells_h5ad(inp, counts, **write_kw)
        with open(bf, "w") as fh:
            fh.write("".join(f"{b}\n" for b in batch))
        e = dict(os.environ, HOME=self.d, **(env or {}))
        e.pop("ASAP_SCVI_REEXEC", None)
        cmd = [sys.executable, SCRIPT, "--input", inp, "--batch", bf, "--output", out, "-o", self.d,
               "--threads", "2", *extra]
        p = subprocess.run(cmd, capture_output=True, text=True, env=e, timeout=900)
        with open(os.path.join(self.d, "output.json")) as fh:
            res = json.load(fh)
        return p, res, out

    def assert_error(self, p, res, out, *fragments):
        self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(set(res), {"displayed_error"})
        for frag in fragments:
            self.assertIn(frag, res["displayed_error"])
        self.assertFalse(os.path.exists(out))

    @unittest.skipUnless(HAS_SCVI_ENV, "scVI environment not installed")
    def test_latent_shape_order_and_reexec(self):
        counts, types, batch = synthetic()
        p, res, out = self.run_script(counts, batch, extra=["--max_epochs", "60", "--n_latent", "10"])
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        # started with the image's python3, ran in the scVI environment
        if os.access(SCVI_PYTHON, os.X_OK):
            self.assertEqual(res["python"], SCVI_PYTHON)
        with h5py.File(out, "r") as f:
            self.assertEqual(list(f.keys()), ["latent"])
            lat = f["latent"][()]
            self.assertEqual(f["latent"].dtype, np.float32)
        self.assertEqual(lat.shape, (counts.shape[0], 10))
        self.assertTrue(np.isfinite(lat).all())
        # rows in the obs order: each row lies nearest the centroid of its own (shuffled) cell type
        cent = np.stack([lat[types == t].mean(0) for t in range(3)])
        nearest = np.argmin(((lat[:, None, :] - cent[None]) ** 2).sum(-1), axis=1)
        self.assertGreater((nearest == types).mean(), 0.95)
        for k in ("n_latent", "epochs", "train_elbo_last", "validation_elbo_last", "warnings", "scvi_tools_version",
                  "torch_version", "seconds"):
            self.assertIn(k, res)
        self.assertEqual(res["n_latent"], 10)
        self.assertEqual(res["n_batches"], 2)
        self.assertLessEqual(res["epochs"], 60)
        self.assertEqual(res["warnings"], [])
        self.assertTrue(np.isfinite(res["train_elbo_last"]) and np.isfinite(res["validation_elbo_last"]))
        self.assertTrue(res["torch_version"].endswith("+cpu"))

    @unittest.skipUnless(HAS_SCVI_ENV, "scVI environment not installed")
    def test_csc_float64_input_empty_genes_and_cells(self):
        counts, types, batch = synthetic(n_cells=300, seed=1)
        counts[:, [5, 50, 150]] = 0          # genes with no counts
        counts[[0, 7], :] = 0                # cells with no counts
        p, res, out = self.run_script(counts, batch, extra=["--max_epochs", "10"], fmt="csc", dtype=np.float64)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        with h5py.File(out, "r") as f:
            lat = f["latent"][()]
        self.assertEqual(lat.shape, (300, 30))
        self.assertTrue(np.isfinite(lat).all())
        self.assertEqual(res["n_genes"], 197)
        self.assertEqual(len(res["warnings"]), 2)
        self.assertIn("3 of the 200 selected genes have no counts", res["warnings"][0])
        self.assertIn("2 cells have no counts", res["warnings"][1])

    @unittest.skipUnless(HAS_SCVI_ENV, "scVI environment not installed")
    def test_single_batch_warns(self):
        counts, _, _ = synthetic(n_cells=200, seed=2)
        p, res, out = self.run_script(counts, ["only"] * 200, extra=["--max_epochs", "5"])
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(res["n_batches"], 1)
        self.assertTrue(any("single batch" in w for w in res["warnings"]), res["warnings"])
        with h5py.File(out, "r") as f:
            self.assertEqual(f["latent"].shape, (200, 30))

    @unittest.skipUnless(HAS_SCVI_ENV, "scVI environment not installed")
    def test_non_integer_values_error(self):
        counts, _, batch = synthetic(n_cells=200, seed=3)
        p, res, out = self.run_script(np.log1p(counts), batch, dtype=np.float32)
        self.assert_error(p, res, out, "raw counts", "non-integer")

    @unittest.skipUnless(HAS_SCVI_ENV, "scVI environment not installed")
    def test_negative_values_error(self):
        counts, _, batch = synthetic(n_cells=200, seed=3)
        counts[3, 4] = -2
        p, res, out = self.run_script(counts, batch, dtype=np.float32)
        self.assert_error(p, res, out, "raw counts", "negative")

    @unittest.skipUnless(HAS_SCVI_ENV, "scVI environment not installed")
    def test_too_few_cells_error(self):
        counts, _, batch = synthetic(n_cells=60, seed=4)
        p, res, out = self.run_script(counts, batch)
        self.assert_error(p, res, out, "at least 100 cells", "60")

    def test_batch_file_length_mismatch_error(self):
        counts, _, batch = synthetic(n_cells=150, seed=5)
        p, res, out = self.run_script(counts, batch[:-1])
        self.assert_error(p, res, out, "149 labels for 150 cells")

    @unittest.skipIf(importlib.util.find_spec("scvi") is not None, "scvi importable in this interpreter")
    def test_missing_environment_error(self):
        counts, _, batch = synthetic(n_cells=150, seed=6)
        p, res, out = self.run_script(counts, batch, env={"ASAP_SCVI_PYTHON": "/nonexistent/scvi_env/bin/python"})
        self.assert_error(p, res, out, "not available", "Harmony")

    @unittest.skipUnless(HAS_SCVI_ENV and shutil.which("Rscript"), "needs the scVI environment and R")
    def test_file_written_by_bpcells(self):
        """The h5ad of the real writer (BPCells::write_matrix_anndata_hdf5, uint32 counts as integration.v8.R
        stores them) is read in the right orientation."""
        counts, types, batch = synthetic(n_cells=240, n_genes=120, seed=7)
        from scipy.io import mmwrite
        mtx = os.path.join(self.d, "counts.mtx")
        mmwrite(mtx, sp.coo_matrix(counts.T))   # genes x cells, as R holds it
        inp = os.path.join(self.d, "scvi_input.h5ad")
        r = subprocess.run(["Rscript", "-e", f"""
            suppressPackageStartupMessages({{library(BPCells); library(Matrix)}})
            m <- as(readMM("{mtx}"), "CsparseMatrix")
            rownames(m) <- paste0("gene", seq_len(nrow(m)) - 1); colnames(m) <- paste0("cell", seq_len(ncol(m)) - 1)
            write_matrix_anndata_hdf5(convert_matrix_type(as(m, "IterableMatrix"), "uint32_t"), "{inp}")"""],
            capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr)
        with h5py.File(inp, "r") as f:
            self.assertEqual(tuple(f["X"].attrs["shape"]), counts.shape)
        bf, out = os.path.join(self.d, "scvi_batch.txt"), os.path.join(self.d, "scvi_latent.h5")
        with open(bf, "w") as fh:
            fh.write("".join(f"{b}\n" for b in batch))
        p = subprocess.run([sys.executable, SCRIPT, "--input", inp, "--batch", bf, "--output", out, "-o", self.d,
                            "--threads", "2", "--max_epochs", "40", "--n_latent", "8"],
                           capture_output=True, text=True, env=dict(os.environ, HOME=self.d), timeout=900)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        with h5py.File(out, "r") as f:
            lat = f["latent"][()]
        self.assertEqual(lat.shape, (240, 8))
        cent = np.stack([lat[types == t].mean(0) for t in range(3)])
        nearest = np.argmin(((lat[:, None, :] - cent[None]) ** 2).sum(-1), axis=1)
        self.assertGreater((nearest == types).mean(), 0.95)


if __name__ == "__main__":
    unittest.main()
