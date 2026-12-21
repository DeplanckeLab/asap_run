"""(bench/pred copy of the 11 Dec 2026 NAS script, plus the 3 QC percentages.)
Write one synthetic ASAP project Loom (the layout parse.v8.py produces) for scale tests, fast.

usage: python3 make_project_fixture.py OUT.loom N_CELLS N_GENES WORKERS

Model (as make_big_parallel.py): 12 cell types, 8 samples (2 batches with a batch shift), Poisson counts with
lognormal depth (median 1,500), ~95% zeros. Parts are generated in parallel and their compressed chunks copied as
is into the final file.

Datasets written (names follow asap_web's output paths for run 1):
  /matrix                          counts, float32 genes x cells, gzip 4, chunks 1024 x 1024
  /layers/_norm_1_seurat           log1p(count / depth * 1e4), same shape and chunking (Seurat LogNormalize)
  /row_attrs/Accession, Gene, Name, Original_Gene, _StableID, _Sum
  /row_attrs/_hvg_1_vst            uint8 0/1, the 2,000 genes with the largest cell-type effect
  /col_attrs/CellID, _StableID, celltype, sample, _Batch, _Depth, _Detected_Genes
  /col_attrs/_pca_1_seurat_50D     float64 (n_cells, 50): PCA of the scaled normalized HVGs, fitted on a 100k-cell
                                   subsample and applied to every cell
  /col_attrs/_clust_1_seurat_leiden  int64 cluster id (= cell type index; stand-in for a clustering run)
"""
import os
import sys
import time
from multiprocessing import get_context

import h5py
import numpy as np

out, n_cells, ng, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
CH = 1024
PART = CH * 48
BLOCK = CH * 2
N_TYPES, N_SAMPLES, N_HVG, N_PCS = 12, 8, 2000, 50
PART_DIR = out + "._parts"

rng0 = np.random.default_rng(1)
BASE = rng0.gamma(0.3, 1.0, size=ng)
TYPE_FAC = np.exp(rng0.normal(0, 1.2, size=(N_TYPES, ng)) * (rng0.random((N_TYPES, ng)) < 0.08))
BATCH_FAC = [np.ones(ng), np.exp(rng0.normal(0, 0.5, size=ng))]
# Variable genes: largest spread of the log cell-type factor, weighted by expression.
HVG = np.sort(np.argsort(-(np.log(TYPE_FAC).std(0) * np.sqrt(BASE)))[:N_HVG])


def make_part(task):
    k, c0, c1 = task
    rng = np.random.default_rng([7, k])
    n = c1 - c0
    types = rng.integers(0, N_TYPES, size=n)
    samples = rng.integers(0, N_SAMPLES, size=n)
    batch = samples % 2
    depth_target = rng.lognormal(np.log(1500), 0.4, size=n)
    path = os.path.join(PART_DIR, f"p{k}.h5")
    depth = np.zeros(n)
    detected = np.zeros(n)
    gsum = np.zeros(ng)
    hvg_norm = np.zeros((n, N_HVG), dtype="float32")
    with h5py.File(path, "w") as f:
        kw = dict(shape=(ng, n), maxshape=(ng, None), dtype="float32", chunks=(CH, CH), compression="gzip",
                  compression_opts=4)
        dm = f.create_dataset("matrix", **kw)
        dn = f.create_dataset("norm", **kw)
        for b0 in range(0, n, BLOCK):
            b1 = min(b0 + BLOCK, n)
            fac = np.where(batch[b0:b1, None] == 1, BATCH_FAC[1][None, :], 1.0)
            mu = BASE[None, :] * TYPE_FAC[types[b0:b1]] * fac
            mu = mu / mu.sum(1, keepdims=True) * depth_target[b0:b1, None]
            x = rng.poisson(mu).astype("float32")                    # cells x genes
            d = x.sum(1)
            depth[b0:b1] = d
            detected[b0:b1] = (x > 0).sum(1)
            gsum += x.sum(0)
            nrm = np.log1p(x / np.maximum(d, 1)[:, None] * 1e4).astype("float32")
            hvg_norm[b0:b1] = nrm[:, HVG]
            dm[:, b0:b1] = x.T
            dn[:, b0:b1] = nrm.T
        f["types"] = types
        f["samples"] = samples
        f["depth"] = depth
        f["detected"] = detected
        f["gsum"] = gsum
        f["hvg_norm"] = hvg_norm
    return path


def copy_chunks(src, dst, c0):
    for i in range(src.id.get_num_chunks()):
        info = src.id.get_chunk_info(i)
        mask, data = src.id.read_direct_chunk(info.chunk_offset)
        dst.id.write_direct_chunk((info.chunk_offset[0], c0 + info.chunk_offset[1]), data, mask)


if __name__ == "__main__":
    os.makedirs(PART_DIR, exist_ok=True)
    tasks = [(k, c0, min(c0 + PART, n_cells)) for k, c0 in enumerate(range(0, n_cells, PART))]
    t0 = time.time()
    with get_context("fork").Pool(workers) as pool:
        paths = pool.map(make_part, tasks, chunksize=1)
    print(f"parts: {len(paths)} in {time.time() - t0:.0f} s", flush=True)

    # PCA of the scaled HVGs: mean/sd and the loadings from a 100k-cell subsample (or all cells if fewer).
    t0 = time.time()
    rng = np.random.default_rng(3)
    sub = []
    for p in paths:
        with h5py.File(p, "r") as f:
            h = f["hvg_norm"][:]
        take = rng.random(h.shape[0]) < min(1.0, 100_000 / n_cells)
        sub.append(h[take])
    sub = np.concatenate(sub).astype("float64")
    mean, sd = sub.mean(0), sub.std(0, ddof=1)
    sd[sd == 0] = 1
    z = np.clip((sub - mean) / sd, None, 10)
    _, _, vt = np.linalg.svd(z - z.mean(0), full_matrices=False)
    load = vt[:N_PCS].T                                              # HVG x PCs
    print(f"pca fit on {sub.shape[0]} cells in {time.time() - t0:.0f} s", flush=True)

    t0 = time.time()
    with h5py.File(out, "w") as f:
        for g in ("attrs", "col_attrs", "row_attrs", "layers", "row_graphs", "col_graphs"):
            f.create_group(g)
        kw = dict(shape=(ng, n_cells), dtype="float32", chunks=(CH, CH), compression="gzip", compression_opts=4)
        dm = f.create_dataset("matrix", **kw)
        dn = f.create_dataset("layers/_norm_1_seurat", **kw)
        types, samples, depth, detected, pcs = [], [], [], [], []
        gsum = np.zeros(ng)
        for (k, c0, c1), p in zip(tasks, paths):
            with h5py.File(p, "r") as s:
                copy_chunks(s["matrix"], dm, c0)
                copy_chunks(s["norm"], dn, c0)
                types.append(s["types"][:]); samples.append(s["samples"][:])
                depth.append(s["depth"][:]); detected.append(s["detected"][:])
                gsum += s["gsum"][:]
                pcs.append(np.clip((s["hvg_norm"][:] - mean) / sd, None, 10) @ load)
        types = np.concatenate(types); samples = np.concatenate(samples)
        genes = np.array([f"ENSG{i:011d}" for i in range(ng)])
        names = np.array([f"Gene{i}" for i in range(ng)])
        sopt = dict(compression="gzip")
        f.create_dataset("row_attrs/Accession", data=genes.astype("S"), **sopt)
        f.create_dataset("row_attrs/Gene", data=names.astype("S"), **sopt)
        f.create_dataset("row_attrs/Name", data=names.astype("S"), **sopt)
        f.create_dataset("row_attrs/Original_Gene", data=names.astype("S"), **sopt)
        f.create_dataset("row_attrs/_StableID", data=np.arange(1, ng + 1, dtype="int64"), **sopt)
        f.create_dataset("row_attrs/_Sum", data=gsum, **sopt)
        flags = np.zeros(ng, dtype="uint8"); flags[HVG] = 1
        f.create_dataset("row_attrs/_hvg_1_vst", data=flags, **sopt)
        f.create_dataset("col_attrs/CellID", data=np.array([f"c{i}" for i in range(n_cells)]).astype("S"), **sopt)
        f.create_dataset("col_attrs/_StableID", data=np.arange(1, n_cells + 1, dtype="int64"), **sopt)
        f.create_dataset("col_attrs/celltype", data=np.array([f"T{t}" for t in types]).astype("S"), **sopt)
        f.create_dataset("col_attrs/sample", data=np.array([f"S{s}" for s in samples]).astype("S"), **sopt)
        f.create_dataset("col_attrs/_Batch", data=np.array([f"B{s % 2}" for s in samples]).astype("S"), **sopt)
        f.create_dataset("col_attrs/_Depth", data=np.concatenate(depth), **sopt)
        f.create_dataset("col_attrs/_Detected_Genes", data=np.concatenate(detected), **sopt)
        # QC percentages as parse.v8.py writes them (0-100): synthetic, for the cell filtering step and its page.
        rq = np.random.default_rng(11)
        f.create_dataset("col_attrs/_Mitochondrial_Content", data=rq.beta(2, 40, n_cells) * 100, **sopt)
        f.create_dataset("col_attrs/_Ribosomal_Content", data=rq.beta(5, 30, n_cells) * 100, **sopt)
        f.create_dataset("col_attrs/_Protein_Coding_Content", data=70 + rq.beta(5, 2, n_cells) * 28, **sopt)
        f.create_dataset("col_attrs/_pca_1_seurat_50D", data=np.concatenate(pcs), chunks=(min(n_cells, 8192), N_PCS),
                         **sopt)
        f.create_dataset("col_attrs/_clust_1_seurat_leiden", data=types.astype("int64"), **sopt)
        f["attrs/LOOM_SPEC_VERSION"] = "3.0.0"
    print(f"assembled {out} in {time.time() - t0:.0f} s", flush=True)
    for p in paths:
        os.remove(p)
    os.rmdir(PART_DIR)
    with h5py.File(out, "r") as f:
        m = f["matrix"][:, :2000]
        print("shape", f["matrix"].shape, "zero fraction (first 2000 cells):", round(1 - np.count_nonzero(m) / m.size, 4),
              "| last cell sum:", float(f["matrix"][:, -1].sum()), "| pca", f["col_attrs/_pca_1_seurat_50D"].shape)
