#!/usr/bin/env python3
"""jackstraw.v8.py above the largest fixture: the matrix of a project repeated several times over the cells.

usage: capacity_check.py --loom L --input_meta /layers/... --features /row_attrs/... -o OUT.json
                         [--copies 3:float64,6:float32] [--script /srv/jackstraw.v8.py] [--workers 16] [--n_pcs 20]

No fixture has more than 1,000,000 cells. To measure the computation near the largest matrix jackstraw.v8.py accepts
(MATRIX_RAM_BYTES, in double then in single precision), the features x cells matrix of one Loom is repeated k times
side by side (k x the cells, same features) and given to jackstraw_matrix (100 replicates). What is measured: every
step after reading (X'X, its eigenvectors, the permutations, X'P, the eigenproblems) and the peak resident memory of
the process. Not measured: reading that many cells from a Loom (it grows in proportion to the cells), and the
statistics, which are those of repeated cells. Read by the notebook.
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    _n = _os.environ.get(_v, "").strip()
    _os.environ[_v] = str(max(1, min(int(_n) if _n.isdigit() else (_os.cpu_count() or 1), 64)))
import argparse
import importlib.util
import json
import resource
import sys
import time

import h5py
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--loom", required=True)
ap.add_argument("--input_meta", required=True)
ap.add_argument("--features", required=True)
ap.add_argument("-o", required=True)
ap.add_argument("--copies", default="3:float64,6:float32")
ap.add_argument("--script", default="/srv/jackstraw.v8.py")
ap.add_argument("--workers", type=int, default=16)
ap.add_argument("--n_pcs", type=int, default=20)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

sys.path.insert(0, _os.path.dirname(_os.path.abspath(a.script)))   # loom_chunks.py sits next to it
spec = importlib.util.spec_from_file_location("jackstraw_v8", a.script)
js = importlib.util.module_from_spec(spec)
sys.modules["jackstraw_v8"] = js
spec.loader.exec_module(js)


def peak_gb():
    """Peak resident memory of this process (the matrix and the permuted rows live here), in GB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


with h5py.File(a.loom, "r", locking=False) as f:
    n_cells = f["col_attrs/CellID"].shape[0]
    rows = np.flatnonzero(f[a.features][()].astype(int).ravel() == 1)
t0 = time.time()
base, mn, mx = js.read_features(a.loom, a.input_meta, False, rows, n_cells, np.float32, a.workers)
if not np.all(mx > mn):
    base = np.ascontiguousarray(base[mx > mn])
read_s = time.time() - t0
g = base.shape[0]
print(f"read {g} x {n_cells} as float32 in {read_s:.1f} s", flush=True)

out_rows = []
for item in a.copies.split(","):
    k, dtype = item.split(":")
    k, dtype = int(k), np.dtype(dtype)
    n = k * n_cells
    if g * n * dtype.itemsize > js.MATRIX_RAM_BYTES:
        print(f"{k} copies as {dtype.name}: above MATRIX_RAM_BYTES, skipped", flush=True)
        continue
    x = np.empty((g, n), dtype=dtype)
    for i in range(k):
        x[:, i * n_cells:(i + 1) * n_cells] = base
    tm = {}
    t0 = time.time()
    res = js.jackstraw_matrix(x, a.n_pcs, 100, 0.01, 1e-5, a.seed, a.workers, timings=tm)
    seconds = time.time() - t0
    out_rows.append(dict(
        copies=k, n_cells=int(n), n_features=int(g), dtype=dtype.name, matrix_gb=round(g * n * dtype.itemsize / 1024**3, 1),
        seconds=round(seconds, 1), timings={key: round(v, 1) for key, v in tm.items()}, peak_gb_so_far=round(peak_gb(), 1),
        n_significant_pcs=int(np.sum(res["pc_pvalues"] < 0.05)), read_s_of_one_copy=round(read_s, 1)))
    print(out_rows[-1], flush=True)
    del x, res
with open(a.o, "w") as f:
    json.dump(dict(rows=out_rows, base_cells=int(n_cells), workers=a.workers, n_pcs=a.n_pcs,
                   matrix_ram_bytes=int(js.MATRIX_RAM_BYTES), shuffle_ram_bytes=int(js.SHUFFLE_RAM_BYTES),
                   note="peak_gb_so_far is the peak resident memory of the process up to the end of that row; it includes "
                        "the single-precision copy of the base matrix that the rows are built from"), f, indent=1)
