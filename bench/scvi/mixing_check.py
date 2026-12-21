#!/usr/bin/env python3
"""Batch mixing and cell-type separation of the scVI latent space against the uncorrected PCA, on a fixture.

usage: mixing_check.py SIZE [SIZE ...] [--tag default] [--k 30] [--max_cells 50000]

For each size: cells subsampled to --max_cells (seed 0); k nearest neighbours (Euclidean, self excluded) within the
subsample, in (a) the scVI latent (<BENCH>/runs/<size>_<tag>/scvi_latent.h5, 30 D), (b) the fixture's uncorrected PCA
(/col_attrs/_pca_1_seurat_50D: scaled LogNormalize variable genes; all 50 PCs and the first 30).
  batch entropy   per cell, entropy of the batch labels of its k neighbours / log(number of batches), averaged:
                  1 = neighbours drawn from both batches in equal parts, 0 = from its own batch only
  cell-type purity  per cell, fraction of its k neighbours of its own cell type (/col_attrs/celltype, 12 types), averaged
  cross-batch type agreement  among the neighbours from the other batch, fraction of the cell's own type (cells with
                  at least one such neighbour), averaged
Writes <BENCH>/mixing_check.tsv (one row per size and embedding) and prints it.
"""
import argparse
import os
from pathlib import Path

import h5py
import numpy as np
from sklearn.neighbors import NearestNeighbors

BENCH = Path(os.environ.get("ASAP_SCVI_BENCH_DIR", "/data/gardeux/asap_bench/scvi"))
FIXTURES = Path("/data/gardeux/asap_bench/fixtures")


def metrics(emb, batch, ctype, k):
    nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=int(os.environ.get("OMP_NUM_THREADS", "16"))).fit(emb)
    idx = nn.kneighbors(emb, return_distance=False)[:, 1:]
    nb_b, nb_t = batch[idx], ctype[idx]
    cats = np.unique(batch)
    p = np.stack([(nb_b == c).mean(1) for c in cats], 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(np.where(p > 0, p * np.log(p), 0.0), 1) / np.log(len(cats))
    same_type = nb_t == ctype[:, None]
    other = nb_b != batch[:, None]
    has_other = other.any(1)
    cross = (same_type & other).sum(1)[has_other] / other.sum(1)[has_other]
    return dict(batch_entropy=float(h.mean()), celltype_purity=float(same_type.mean()),
                cross_batch_type_agreement=float(cross.mean()), cells_with_other_batch_neighbour=float(has_other.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sizes", nargs="+", type=int)
    ap.add_argument("--tag", default="default")
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--max_cells", type=int, default=50000)
    a = ap.parse_args()
    out = BENCH / "mixing_check.tsv"
    rows = {}
    if out.exists():
        for line in out.read_text().splitlines()[1:]:
            f = line.split("\t")
            rows[(int(f[0]), f[1])] = line
    header = "n_cells\tembedding\tcells_used\tk\tbatch_entropy\tcelltype_purity\tcross_batch_type_agreement\tcells_with_other_batch_neighbour"
    for n in a.sizes:
        inp = BENCH / "inputs" / str(n)
        batch = np.array(open(inp / "scvi_batch.txt").read().split("\n")[:-1])
        ctype = np.array(open(inp / "celltype.txt").read().split("\n")[:-1])
        rng = np.random.default_rng(0)
        sel = np.sort(rng.choice(n, size=min(n, a.max_cells), replace=False))
        with h5py.File(BENCH / "runs" / f"{n}_{a.tag}" / "scvi_latent.h5", "r") as f:
            lat = f["latent"][()]
        with h5py.File(FIXTURES / f"fx_{n}.loom", "r", locking=False) as f:
            pca = f["col_attrs/_pca_1_seurat_50D"][()]
        assert lat.shape[0] == n and pca.shape == (n, 50), (lat.shape, pca.shape)
        for name, emb in ((f"scVI latent ({lat.shape[1]} D)", lat), ("uncorrected PCA (50 PCs)", pca),
                          ("uncorrected PCA (first 30 PCs)", pca[:, :30])):
            m = metrics(np.ascontiguousarray(emb[sel], dtype=np.float32), batch[sel], ctype[sel], a.k)
            rows[(n, name)] = "\t".join([str(n), name, str(sel.size), str(a.k)] +
                                        [f"{m[c]:.3f}" for c in ("batch_entropy", "celltype_purity",
                                                                 "cross_batch_type_agreement",
                                                                 "cells_with_other_batch_neighbour")])
            print(rows[(n, name)], flush=True)
    text = header + "\n" + "\n".join(rows[k] for k in sorted(rows)) + "\n"
    tmp = out.with_suffix(".tsv.tmp")
    tmp.write_text(text)
    tmp.replace(out)


if __name__ == "__main__":
    main()
