#!/usr/bin/env python3
"""Inputs of integration_scvi.v8.py from a benchmark fixture, as integration.v8.R --method scvi will hand them over.

usage: make_inputs.py FIXTURE.loom OUT_DIR [--workers 8]

Writes into OUT_DIR:
  scvi_input.h5ad   raw counts of the fixture's 2,000 variable genes (/row_attrs/_hvg_1_vst), cells x genes, in the
                    layout of BPCells::write_matrix_anndata_hdf5 (BPCells 0.3.1, checked 21 Dec 2026): X a csr_matrix
                    group with a uint32 shape attribute, uint32 data (integration.v8.R stores counts as uint32_t),
                    uint32 indices, int64 indptr, no compression; obs / var dataframes indexed by "bpcells_name".
  scvi_batch.txt    /col_attrs/_Batch, one label per line, in the cell order
  celltype.txt      /col_attrs/celltype (12 types), for the mixing check
The fixture is opened read-only without the HDF5 lock. Cell blocks are decompressed in parallel and appended in order.
"""
import argparse
import os
import sys
from multiprocessing import get_context

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import h5py
import numpy as np
import scipy.sparse as sp

CELL_BLOCK = 16384
_ds = None
_hvg = None


def _init(path, hvg):
    global _ds, _hvg
    _ds = h5py.File(path, "r", locking=False)["matrix"]
    _hvg = hvg


def _block(c):
    """csr (cells x HVG) of cells c:c+CELL_BLOCK, reading only the gene chunk rows that hold variable genes."""
    c1 = min(c + CELL_BLOCK, _ds.shape[1])
    gch = _ds.chunks[0]
    out = np.empty((_hvg.size, c1 - c), dtype=np.float32)
    pos = 0
    for g0 in range(0, _ds.shape[0], gch):
        rows = _hvg[(_hvg >= g0) & (_hvg < g0 + gch)]
        if rows.size == 0:
            continue
        blk = _ds[g0:min(g0 + gch, _ds.shape[0]), c:c1]
        out[pos:pos + rows.size] = blk[rows - g0]
        pos += rows.size
    m = sp.csr_matrix(out.T)
    m.sort_indices()
    if m.data.size and (m.data != np.round(m.data)).any():
        raise ValueError("fixture /matrix holds non-integer values")
    return c, m.data.astype(np.uint32), m.indices.astype(np.uint32), np.diff(m.indptr).astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    with h5py.File(a.fixture, "r", locking=False) as f:
        hvg = np.flatnonzero(f["row_attrs/_hvg_1_vst"][()].astype(bool))
        n_genes_all, n_cells = f["matrix"].shape
        cells = [x.decode() for x in f["col_attrs/CellID"][()]]
        genes = [x.decode() for x in f["row_attrs/Gene"][()]]
        batch = [x.decode() for x in f["col_attrs/_Batch"][()]]
        ctype = [x.decode() for x in f["col_attrs/celltype"][()]]
    print(f"{a.fixture}: {n_cells} cells, {hvg.size} variable genes", flush=True)
    tmp = os.path.join(a.out_dir, "scvi_input.h5ad.tmp")
    with h5py.File(tmp, "w") as f:
        x = f.create_group("X")
        x.attrs["encoding-type"] = "csr_matrix"
        x.attrs["encoding-version"] = "0.1.0"
        x.attrs["shape"] = np.array([n_cells, hvg.size], dtype=np.uint32)
        dd = x.create_dataset("data", shape=(0,), maxshape=(None,), dtype=np.uint32, chunks=(1 << 20,))
        di = x.create_dataset("indices", shape=(0,), maxshape=(None,), dtype=np.uint32, chunks=(1 << 20,))
        indptr = np.zeros(n_cells + 1, dtype=np.int64)
        nnz = 0
        with get_context("fork").Pool(a.workers, initializer=_init, initargs=(a.fixture, hvg)) as pool:
            for c, data, ind, counts in pool.imap(_block, range(0, n_cells, CELL_BLOCK)):
                dd.resize((nnz + data.size,))
                di.resize((nnz + data.size,))
                dd[nnz:] = data
                di[nnz:] = ind
                indptr[c + 1:c + 1 + counts.size] = nnz + np.cumsum(counts)
                nnz += data.size
                print(f"  cells {c + counts.size}/{n_cells}, {nnz} values", flush=True)
        x.create_dataset("indptr", data=indptr)
        for grp, names in (("obs", cells), ("var", [genes[i] for i in hvg])):
            g = f.create_group(grp)
            g.attrs["_index"] = "bpcells_name"
            g.attrs["column-order"] = np.array(["bpcells_name"], dtype=h5py.string_dtype())
            g.attrs["encoding-type"] = "dataframe"
            g.attrs["encoding-version"] = "0.2.0"
            g.create_dataset("bpcells_name", data=np.array(names, dtype=object), dtype=h5py.string_dtype())
    for name, vals in (("scvi_batch.txt", batch), ("celltype.txt", ctype)):
        with open(os.path.join(a.out_dir, name), "w") as fh:
            fh.write("".join(f"{v}\n" for v in vals))
    os.replace(tmp, os.path.join(a.out_dir, "scvi_input.h5ad"))
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
