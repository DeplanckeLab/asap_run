#!/usr/bin/env python3
"""jackstraw.v8.py on a matrix held in single precision, against the same matrix in double precision.

usage: single_precision_check.py --loom L --input_meta /layers/... --features /row_attrs/... -o OUT.json
                                 [--script /srv/jackstraw.v8.py] [--workers 16] [--n_pcs 20]

jackstraw.v8.py holds the features x cells matrix in double precision up to MATRIX_RAM_BYTES and in single precision
above. The two cases take different paths (one BLAS call per product, or products summed over blocks of cells copied
to double precision), and no fixture is large enough for the second one: this script runs both on one Loom, with the
same seed, and records the run times and the differences. Read by the notebook.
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

import h5py
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--loom", required=True)
ap.add_argument("--input_meta", required=True)
ap.add_argument("--features", required=True)
ap.add_argument("-o", required=True)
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

with h5py.File(a.loom, "r", locking=False) as f:
    n_cells = f["col_attrs/CellID"].shape[0]
    rows = np.flatnonzero(f[a.features][()].astype(int).ravel() == 1)
x, mn, mx = js.read_features(a.loom, a.input_meta, False, rows, n_cells, np.float64, a.workers)
if not np.all(mx > mn):
    x = np.ascontiguousarray(x[mx > mn])

runs = {}
for name, m in (("float64", x), ("float32", x.astype(np.float32))):
    tm = {}
    t0 = time.time()
    runs[name] = js.jackstraw_matrix(m, a.n_pcs, 100, 0.01, 1e-5, a.seed, a.workers, timings=tm)
    runs[name]["seconds"] = time.time() - t0
    runs[name]["timings"] = {k: round(v, 2) for k, v in tm.items()}
    print(name, round(runs[name]["seconds"], 1), runs[name]["timings"], flush=True)
    del m
d, s = runs["float64"], runs["float32"]
sig = lambda p: [int(i + 1) for i in np.flatnonzero(np.asarray(p) < 0.05)]
out = dict(
    n_cells=int(n_cells), n_features=int(x.shape[0]), n_pcs=a.n_pcs, workers=a.workers,
    float64_s=round(d["seconds"], 1), float32_s=round(s["seconds"], 1), float64_timings=d["timings"], float32_timings=s["timings"],
    same_features_drawn=bool(np.array_equal(d["features"], s["features"])),
    loadings_max_abs_diff=float(np.max(np.abs(np.abs(d["loadings"]) - np.abs(s["loadings"])))),
    fake_max_abs_diff=float(np.max(np.abs(np.abs(d["fake"]) - np.abs(s["fake"])))),
    empirical_p_identical=float(np.mean(d["empirical_p"] == s["empirical_p"])),
    empirical_p_max_abs_diff=float(np.max(np.abs(d["empirical_p"] - s["empirical_p"]))),
    pc_pvalues_float64=d["pc_pvalues"].tolist(), pc_pvalues_float32=s["pc_pvalues"].tolist(),
    significant_float64=sig(d["pc_pvalues"]), significant_float32=sig(s["pc_pvalues"]),
    matrix_ram_bytes=int(js.MATRIX_RAM_BYTES), shuffle_ram_bytes=int(js.SHUFFLE_RAM_BYTES),
)
with open(a.o, "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps({k: v for k, v in out.items() if not k.startswith("pc_pvalues")}, indent=1))
