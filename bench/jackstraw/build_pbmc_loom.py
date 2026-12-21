#!/usr/bin/env python3
"""Project-style Loom of the PBMC 3k tutorial object exported by pbmc3k_tutorial.R (run with python3 -I).

usage: build_pbmc_loom.py pbmc3k_seurat.h5 pbmc3k.loom

/matrix = counts, /layers/_scale_1_seurat = the tutorial's ScaleData values of every gene (float64, 64 x 64 gzip
chunks as scaling.v8.R writes them), /row_attrs/_hvg_1_vst = the 2,000 variable features of the tutorial.
"""
import sys

import h5py
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
with h5py.File(src, "r") as h:
    n_genes, n_cells = (int(v) for v in h["dim"][()])
    scaled = h["scaled"][()].T                      # hdf5r stores an R genes x cells matrix reversed
    assert scaled.shape == (n_genes, n_cells), scaled.shape
    assert np.array_equal(scaled[2, :5], h["probe"][()]), "orientation of the scaled matrix"
    i, p, x = h["counts_i"][()], h["counts_p"][()], h["counts_x"][()]
    counts = np.zeros((n_genes, n_cells), dtype=np.float32)
    cols = np.repeat(np.arange(n_cells), np.diff(p))
    counts[i, cols] = x
    genes, cells, ens, hvg = h["genes"][()], h["cells"][()], h["ensembl"][()], h["hvg"][()]
assert hvg.sum() == 2000 and len(genes) == n_genes and len(cells) == n_cells
with h5py.File(dst, "w") as f:
    f.create_dataset("matrix", data=counts, chunks=(min(n_genes, 1024), min(n_cells, 1024)), compression="gzip", compression_opts=4)
    f.create_dataset("layers/_scale_1_seurat", data=scaled.astype(np.float64), chunks=(64, 64), compression="gzip", compression_opts=2)
    f.create_dataset("row_attrs/Gene", data=genes)
    f.create_dataset("row_attrs/Original_Gene", data=genes)
    f.create_dataset("row_attrs/Accession", data=ens)
    f.create_dataset("row_attrs/_StableID", data=np.arange(1, n_genes + 1, dtype=np.int64))
    f.create_dataset("row_attrs/_hvg_1_vst", data=hvg.astype(np.uint8))
    f.create_dataset("col_attrs/CellID", data=cells)
    f.create_dataset("col_attrs/_StableID", data=np.arange(1, n_cells + 1, dtype=np.int64))
    f.create_group("attrs")
    f.create_group("row_graphs")
    f.create_group("col_graphs")
    f["attrs"].create_dataset("LOOM_SPEC_VERSION", data="3.0.0", dtype=h5py.string_dtype())
print(f"{dst}: {n_genes} genes x {n_cells} cells, {int(hvg.sum())} HVG, counts sum {counts.sum():.0f}")
