#!/usr/bin/env python3
"""How close jackstraw.v8.py is to a naive JackStraw (full SVD of the shuffled matrix per replicate, same draws).

usage: exactness_check.py OUT.json [--python_dir /srv]

The unit tests (python/tests/test_jackstraw_exact.py) assert the equality on small matrices; this script records
the size of the differences on the same kind of matrices, up to 600 features x 4,000 cells, for the notebook.
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    _n = _os.environ.get(_v, "").strip()
    _os.environ[_v] = str(max(1, min(int(_n) if _n.isdigit() else (_os.cpu_count() or 1), 64)))
import argparse
import importlib.util
import json
import sys
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--python_dir", default="/srv")
a = ap.parse_args()
sys.path.insert(0, a.python_dir)
spec = importlib.util.spec_from_file_location("test_jackstraw_exact", _os.path.join(a.python_dir, "tests", "test_jackstraw_exact.py"))
tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tests)   # loads jackstraw.v8.py as tests.js, and the naive implementation
js = tests.js

rows = []
for n_features, n_cells, n_factors, n_pcs, n_rep, prop, dtype in [
        (120, 400, 4, 10, 20, 0.05, "float64"), (150, 60, 3, 12, 20, 0.04, "float64"),
        (100, 300, 3, 8, 20, 0.05, "float32"), (300, 1000, 5, 20, 20, 0.02, "float64"),
        (600, 4000, 8, 20, 20, 0.01, "float64"), (600, 4000, 8, 50, 20, 0.01, "float64")]:
    x = tests.make_matrix(n_features, n_cells, n_factors, seed=n_features + n_cells, dtype=np.dtype(dtype))
    t0 = time.time()
    res = js.jackstraw_matrix(x, n_pcs, n_rep, prop, 1e-5, 7, 4)
    t_fast = time.time() - t0
    t0 = time.time()
    loadings, features, fake = tests.naive_jackstraw(x, n_pcs, n_rep, prop, 7)
    t_naive = time.time() - t0
    emp = js.empirical_pvalues(loadings, fake.reshape(-1, n_pcs))
    rows.append(dict(
        n_features=n_features, n_cells=n_cells, n_pcs=n_pcs, replicates=n_rep, n_shuffled=int(res["features"].shape[1]),
        dtype=dtype, solver="dense LAPACK" if n_features <= js.DENSE_MAX_FEATURES else "ARPACK",
        same_features=bool(np.array_equal(res["features"], features)),
        max_abs_diff_fake=float(np.max(np.abs(np.abs(res["fake"]) - np.abs(fake)))),
        max_abs_diff_loadings=float(np.max(np.abs(np.abs(res["loadings"]) - np.abs(loadings)))),
        empirical_p_identical=bool(np.array_equal(res["empirical_p"], emp)),
        pc_pvalues_identical=bool(np.array_equal(res["pc_pvalues"], js.score_pcs(emp, 1e-5)[0])),
        fast_s=round(t_fast, 3), naive_s=round(t_naive, 3)))
    print(rows[-1], flush=True)
with open(a.out, "w") as f:
    json.dump(dict(rows=rows, numpy=np.__version__), f, indent=1)
