#!/usr/bin/env python3
"""Measure wall time and peak RAM of the ASAP v8 methods on synthetic projects, for asap_web's prediction models.

usage: run_bench.py SIZE [SIZE ...] [--only step/method[,step/method...]] [--force] [--image IMAGE]
                    [--rerun-other-image step/method[,step/method...]]

For each size (number of cells; fixtures are 30,000 genes), runs every method below, one at a time, in a
`docker run --cpus 16` container of the asap_run image, with the command line asap_web builds for it (defaults of
the form). Methods that write into the project Loom share one working copy per size, as runs of one ASAP project
do; the others read the fixture. Results:
  <BENCH>/work/<size>/<step>__<method>/bench.json   one record per run (resume: a recorded run is not run again
                                                    unless --force, or unless --rerun-other-image names it and
                                                    it was measured with another image)
  <BENCH>/pred_benchmarks.json                      all records, rewritten after every run
Peak RAM = max(GNU time maximum RSS of the largest process, the container cgroup's `anon` sampled every 2 s): forked
workers share copy-on-write pages, so their RSS cannot be summed (FINDINGS.md, 11 Dec 2026).
"""
import argparse
import datetime as dt
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np

BENCH = Path(os.environ.get("ASAP_BENCH_DIR", "/data/gardeux/asap_bench"))
FIXTURES = BENCH / "fixtures"
WORK = BENCH / "work"
OUT_JSON = BENCH / "pred_benchmarks.json"
IMAGE_DEFAULT = "asap_run:bench-v8.13"
# Each record carries the image it was measured with ("image"); records written before 19 Dec 2026 have none and were
# measured with bench-v8.11. v8.11 -> v8.12 changed only the Loom locking, plus filter.v8.py's threaded copy (1ebec5f),
# so the filter methods are measured again with v8.12.
OLD_IMAGE = "asap_run:bench-v8.11"
IMAGE_NOTES = {"asap_run:bench-v8.11": "asap_run:bench-v8.11 (Dockerfile.v8.11 at asap_run fa9ee04, built locally)",
               "asap_run:bench-v8.12": "asap_run:bench-v8.12 (Dockerfile.v8.12 at asap_run 1ebec5f, built locally; "
                                       "scripts as in the deployed fabdavid/asap_run:v8.12)",
               "asap_run:bench-v8.13": "asap_run:bench-v8.13 (Dockerfile.v8.13 at asap_run a916393, built locally from its "
                                       "pre-rebase twin 5e475e0, same pca.v8.py: reads small chunks on 2 threads)",
               "asap_run:bench-v8.13b": "asap_run:bench-v8.13b (Dockerfile.v8.13 at asap_run 2279859, built locally: "
                                        "Wilcoxon Find markers, sketched CCA / RPCA above 50,000 cells, scVI)",
               "asap_run:bench-v8.13c": "asap_run:bench-v8.13c (Dockerfile.v8.13 at asap_run 524fd5d, built locally: "
                                        "adds jackstraw.v8.py)"}
CPUS = 16
GENES = 30000
TIMEOUT_S = 6 * 3600
SAMPLE_S = 2
# asap_web closes the methods not flagged large_dataset_ok at or above 100,000 cells (Basic.large_dataset_min_cells)
GATE_MAX = 99_999
# Integration makes a new project and has no size gate in asap_web. integration.v8.R runs cca / rpca exactly up to
# ANCHOR_EXACT_MAX_CELLS cells and on a sketch above (5,000 cells per batch, the others projected).
MIN_FREE_GB = 500  # stop before the shared /data disk gets tight

# Datasets of the fixture (make_fixture.py)
MATRIX = "/matrix"
NORM = "/layers/_norm_1_seurat"
HVG = "/row_attrs/_hvg_1_vst"
PCA = "/col_attrs/_pca_1_seurat_50D"
CLUST = "/col_attrs/_clust_1_seurat_leiden"
SAMPLE = "/col_attrs/sample"
BATCH = "/col_attrs/_Batch"
# Written by the scaling runs, read by the PCA runs of the same size
SCALED = {"seurat": "/layers/_scale_b_seurat", "scanpy": "/layers/_scale_b_scanpy"}


SIDE = "includes building the gene-chunked sidecar of the input layer (cold cache)"


def m(step, method, program, build, shared=False, max_cells=None, aliases=(), match=None, note="", timeout_s=TIMEOUT_S,
      variant=None):
    """variant: an extra measurement of a method under another input condition (own run folder, `variant` key in the
    record, not run and not recorded above max_cells)."""
    return dict(step=step, method=method, program=program, build=build, shared=shared, max_cells=max_cells,
                timeout_s=timeout_s, variant=variant,
                aliases=list(aliases), match=match or {}, note=note)


def specs():
    """Methods in pipeline order. build(ctx) returns the argument string after the program."""
    S = []
    # --- filtering (new Loom written in the run folder)
    S.append(m("cell_filtering", "filter_cols", "python3 filter.v8.py",
               lambda c: f"-T FilterCols -loom {c['fixture']} -o {c['dir']} -col_indexes_file {c['dir']}/discarded.json",
               match={"program": "filter.v8.py", "filter_mode": "FilterCols"},
               note="5% of the cells discarded"))
    # No "match" for the FilterRows runs: no prod gene filtering method runs filter.v8.py itself (they run filtering.R,
    # filtering.bulk.v8.R or hvg_scanpy_opti.py; asap.epfl.ch/std_methods, 21 Dec 2026), and basic and cpm would both
    # match one FilterRows method.
    S.append(m("gene_filtering", "filter_rows_basic", "python3 filter.v8.py",
               lambda c: f"-T FilterRows -loom {c['fixture']} -o {c['dir']} -m basic"))
    S.append(m("gene_filtering", "filter_rows_cpm", "python3 filter.v8.py",
               lambda c: f"-T FilterRows -loom {c['fixture']} -o {c['dir']} -m cpm 1 3"))
    # --- normalization (layer appended to the project Loom)
    for name, meth in [("seurat", "LogNormalize"), ("seurat_rc", "RC"), ("seurat_clr", "CLR")]:
        S.append(m("normalization", name, "Rscript --vanilla normalization.v8.R",
                   lambda c, meth=meth, name=name: f"-f {c['loom']} --input_meta {MATRIX} --method {meth} "
                   f"--output_meta /layers/_norm_b_{name} -o {c['dir']}", shared=True,
                   aliases=["seurat_log"] if name == "seurat" else []))  # LogNormalize is seurat_log on prod
    S.append(m("normalization", "seurat_sct", "Rscript --vanilla normalization.v8.R",
               lambda c: f"-f {c['loom']} --input_meta {MATRIX} --method SCTransform --output_meta /layers/_norm_b_seurat_sct "
               f"-o {c['dir']} --variable_features_n 3000 --seed_use 1448145", shared=True,
               note="n_cells empty (all cells below 100,000, 5,000 from 100,000 on)"))
    S.append(m("normalization", "scanpy", "python3.12 normalize.v8.py",
               lambda c: f"-f {c['loom']} --input_meta {MATRIX} --method normalize_total --output_meta /layers/_norm_b_scanpy "
               f"-o {c['dir']} --log", shared=True))
    # --- HVG (row_attrs flag)
    for name, meth in [("vst", "vst"), ("dispersion", "disp"), ("mvp", "mvp")]:
        S.append(m("hvg", name, "Rscript --vanilla hvg.v8.R",
                   lambda c, meth=meth, name=name: f"-f {c['loom']} --input_meta {NORM} --output_meta /row_attrs/_hvg_b_{name} "
                   f"--method {meth} -o {c['dir']} --n_top_genes 2000", shared=True))
    for name, meth, inp in [("hvg_seurat", "seurat", NORM), ("hvg_seurat_v3", "seurat_v3", MATRIX),
                            ("hvg_cell_ranger", "cell_ranger", NORM)]:
        S.append(m("hvg", name, "python3.12 hvg.v8.py",
                   lambda c, meth=meth, name=name, inp=inp: f"-f {c['loom']} --input_meta {inp} --method {meth} "
                   f"--output_meta /row_attrs/_hvg_b_{name} -o {c['dir']} --n_top_genes 2000", shared=True))
    # --- scaling (layer; the HVG genes only, as the form preselects the HVG of the input's lineage)
    S.append(m("scaling", "seurat", "Rscript --vanilla scaling.v8.R",
               lambda c: f"-f {c['loom']} --input_meta {NORM} --output_meta {SCALED['seurat']} --method ScaleData "
               f"--features {HVG} -o {c['dir']}", shared=True,
               match={"program": "scaling.v8.R"}, note="--features: 2,000 HVG"))
    S.append(m("scaling", "scanpy", "python3.12 scaling.v8.py",
               lambda c: f"-f {c['loom']} --input_meta {NORM} --output_meta {SCALED['scanpy']} --method scale "
               f"--features {HVG} -o {c['dir']}", shared=True,
               match={"program": "scaling.v8.py"}, note="--features: 2,000 HVG"))
    # --- PCA (col_attrs embedding) on the scaled layer of the same size
    S.append(m("pca_sc", "pca", "python3.12 pca.v8.py",
               lambda c: f"-f {c['loom']} --input_meta {SCALED['scanpy']} --method pca --features {HVG} "
               f"--output_meta /col_attrs/_pca_b_pca_50D -o {c['dir']} --n_pcs 50 --random_state 0", shared=True,
               aliases=["scanpy"]))
    S.append(m("pca_sc", "seurat", "Rscript --vanilla pca.v8.R",
               lambda c: f"-f {c['loom']} --input_meta {SCALED['seurat']} --method RunPCA --features {HVG} "
               f"--output_meta /col_attrs/_pca_b_seurat_50D -o {c['dir']} --n_pcs 50 --weight_by_var TRUE --seed_use 42",
               shared=True))
    # --- JackStraw (new step after PCA, from January 2027) on the Seurat scaled layer, 50 PCs: the form's default is the
    # PCA's number of PCs (50 by default). At 1M cells: 55 s for 50 PCs, 84 s for 200 (bench/jackstraw).
    S.append(m("jackstraw", "jackstraw", "python3 -u jackstraw.v8.py",
               lambda c: f"-loom {c['loom']} --input_meta {SCALED['seurat']} --features {HVG} "
               f"--output_meta /row_attrs/_jackstraw_b_jackstraw --n_pcs 50 --num_replicate 100 --seed 42 -o {c['dir']}",
               shared=True, note="50 PCs, 100 replicates, 2,000 HVG"))
    # --- clustering (col_attrs) on the fixture PCA
    for name, meth in [("seurat_louvain", "louvain"), ("seurat_louvain_mlr", "louvain_mlr"), ("seurat_slm", "slm"),
                       ("seurat_leiden", "leiden")]:
        S.append(m("clustering", name, "Rscript --vanilla clustering.v8.R",
                   lambda c, meth=meth, name=name: f"-f {c['loom']} --input_meta {PCA} --method {meth} "
                   f"--output_meta /col_attrs/_clust_b_{name} -o {c['dir']} --n_dims 50 --n_neighbors 20 --metric cosine "
                   f"--resolution 0.5 --seed_use 42", shared=True))
    for name, meth in [("scanpy_leiden", "leiden"), ("scanpy_louvain", "louvain")]:
        S.append(m("clustering", name, "python3.12 clustering.v8.py",
                   lambda c, meth=meth, name=name: f"-f {c['loom']} --input_meta {PCA} --method {meth} "
                   f"--output_meta /col_attrs/_clust_b_{name} -o {c['dir']} --n_dims 50 --n_neighbors 15 "
                   f"--metric euclidean --resolution 0.5 --random_state 0", shared=True))
    # --- t-SNE / UMAP (col_attrs) on the fixture PCA
    S.append(m("tsne", "scanpy", "python3.12 tsne.v8.py",
               lambda c: f"-f {c['loom']} --input_meta {PCA} --method tsne --output_meta /col_attrs/_tsne_b_scanpy_2D "
               f"-o {c['dir']} --n_dims 50 --n_components 2 --random_state 0 --perplexity 30", shared=True))
    S.append(m("tsne", "seurat", "Rscript --vanilla tsne.v8.R",
               lambda c: f"-f {c['loom']} --input_meta {PCA} --method RunTSNE --output_meta /col_attrs/_tsne_b_seurat_2D "
               f"-o {c['dir']} --n_dims 50 --n_components 2 --seed_use 42 --perplexity 30", shared=True,
               aliases=["seurat_tsne"]))
    S.append(m("umap", "scanpy", "python3.12 umap.v8.py",
               lambda c: f"-f {c['loom']} --input_meta {PCA} --method umap --output_meta /col_attrs/_umap_b_scanpy_2D "
               f"-o {c['dir']} --n_dims 50 --n_components 2 --random_state 0 --n_neighbors 15 --min_dist 0.5", shared=True))
    S.append(m("umap", "seurat", "Rscript --vanilla umap.v8.R",
               lambda c: f"-f {c['loom']} --input_meta {PCA} --method RunUMAP --output_meta /col_attrs/_umap_b_seurat_2D "
               f"-o {c['dir']} --n_dims 50 --n_components 2 --seed_use 42 --n_neighbors 30 --metric cosine --min_dist 0.3",
               shared=True, aliases=["seurat_umap"]))
    # --- doublets (col_attrs), per sample (8 samples)
    S.append(m("doublet_calling", "doublet_finder", "Rscript --vanilla doublet.scoring.v8.R",
               lambda c: f"-f {c['loom']} --input_meta {MATRIX} --sample_meta {SAMPLE} "
               f"--output_score_meta /col_attrs/_dbl_b_doublet_finder_score_df --output_call_meta /col_attrs/_dbl_b_doublet_finder_call_df "
               f"-o {c['dir']} --method DoubletFinder --clustering_meta {CLUST} --pK 0.09 --seed_use 42 --n_features 2000 --pN 0.25",
               shared=True))
    S.append(m("doublet_calling", "scrublet", "python doublet.scoring.v8.py",
               lambda c: f"-f {c['loom']} --input_meta {MATRIX} --sample_meta {SAMPLE} "
               f"--output_score_meta /col_attrs/_dbl_b_scrublet_score_df --output_call_meta /col_attrs/_dbl_b_scrublet_call_df "
               f"-o {c['dir']} --method scrublet --random_state 0", shared=True))
    # --- DE: cluster 1 vs the rest, on the LogNormalize layer
    for name, prog in [("wilcoxon", "python -u de.v8.py"), ("t_test", "python -u de.v8.py"),
                       ("t_test_overestim_var", "python -u de.v8.py"), ("t_test_approx", "python de_approx.v8.py")]:
        S.append(m("de", name, prog,
                   lambda c, name=name: f"-f {c['loom']} -o {c['dir']} --method {name} --input-dataset {NORM} "
                   f"--write-metadata /attrs/_de_b_{name} --group-dataset {CLUST} --group 1 --group-2 null "
                   f"--is-count false --log-transform ln", shared=True, note=SIDE))
    deseq2_args = (f"--method deseq2 --input-dataset {MATRIX} --write-metadata /attrs/_de_b_deseq2 "
                   f"--group-dataset {CLUST} --group 1 --group-2 null --is-count true")
    S.append(m("de", "deseq2", "python -u de.v8.py", lambda c: f"-f {c['dir']}/input.loom -o {c['dir']} {deseq2_args}",
               max_cells=GATE_MAX,
               note="holds the matrix in memory; not flagged, so closed from 100,000 cells; on a copy of the project "
               "where 10 genes are detected in every cell, as MALAT1 or mitochondrial genes usually are, so pydeseq2 "
               "uses median-of-ratios size factors"))
    S.append(m("de", "deseq2", "python -u de.v8.py", lambda c: f"-f {c['loom']} -o {c['dir']} {deseq2_args}",
               shared=True, max_cells=5000, timeout_s=3600, variant="iterative_size_factors",
               note="no gene detected in every cell (the fixture as built): pydeseq2 0.5.4 then switches to iterative "
               "size factors, a Powell fit over all cells per iteration; 5,000 cells only"))
    # Find markers: de.v8.py Wilcoxon in FindAllMarkers mode from January 2027 (de_approx.v8.py t_test_approx before)
    S.append(m("markers", "asap_markers", "python -u de.v8.py",
               lambda c: f"-f {c['loom']} -o {c['dir']} --method wilcoxon --input-dataset {NORM} --group-dataset {CLUST} "
               f"--is-count false --log-transform ln --write-tsv", shared=True,
               note="12 clusters, Wilcoxon; " + SIDE))
    S.append(m("heatmap", "heatmap", "python3.12 heatmap.v8.py",
               lambda c: f"-f {c['loom']} -o {c['dir']} --input_meta {NORM} --config {c['dir']}/heatmap_config.json",
               note="50 genes, at most 5,000 cells drawn"))
    S.append(m("module_score", "seurat", "java -jar ASAP.jar",
               lambda c: f"-T ModuleScore -m seurat -loom {c['loom']} -dataset {NORM} -indexes_file {c['dir']}/genes.txt "
               f"-oAnnot /col_attrs/_module_score_b -o {c['dir']}/output.json -seed 42 -nBackgroundGenes 100 -nBins 24",
               shared=True, match={"program": "ASAP.jar", "mode": "ModuleScore"}, note="200 genes"))
    # --- integration (new Loom in the run folder), batches of the fixture
    # cca / rpca: exact up to 50,000 cells, sketch above (integration.v8.R ANCHOR_EXACT_MAX_CELLS); scvi: CPU training
    for name in ["harmony", "uncorrected", "cca", "rpca", "scvi"]:
        S.append(m("integration", name, "Rscript --vanilla integration.v8.R",
                   lambda c, name=name: f"--input_looms {c['fixture']} --batch_paths {BATCH} --output_path {c['dir']}/integrated.loom "
                   f"-o {c['dir']} --method {name}",
                   note={"cca": "exact up to the limit, sketch above", "rpca": "exact up to the limit, sketch above",
                         "scvi": "scVI on CPU, 16 threads"}.get(name, "")))
    # --- export
    S.append(m("export_h5ad", "loom_to_h5ad", "python loom_to_h5ad.v8.py",
               lambda c: f"-i {c['loom']} -o {c['dir']}/project.h5ad -d {c['dir']}", shared=True,
               note="X = LogNormalize layer, raw = counts (anndata_mapping written by the harness, as asap_web does)"))
    return S


SKIPPED = [
    dict(step="ge", method="*", note="gene enrichment reads gene sets from the ASAP Postgres database"),
    dict(step="import_metadata", method="*", note="needs an uploaded metadata file handled by asap_web"),
]


def prepare_inputs(spec, ctx):
    d = ctx["dir"]
    n = ctx["n"]
    if spec["step"] == "cell_filtering":
        rnd = random.Random(5)
        json.dump({"discarded_cols": sorted(rnd.sample(range(n), max(1, n // 20)))}, open(d / "discarded.json", "w"))
    if spec["step"] == "heatmap":
        json.dump({"gene_identifiers": [{"stable_id": i, "ensembl_id": f"ENSG{i - 1:011d}", "symbol": f"Gene{i - 1}"}
                                         for i in range(1, 51)], "value_transform": "zscore",
                   "column_mode": "cells", "cells_metadata": CLUST, "max_cells": 5000, "seed": 42},
                  open(d / "heatmap_config.json", "w"))
    if spec["step"] == "module_score":
        rnd = random.Random(9)
        (d / "genes.txt").write_text(",".join(str(i) for i in sorted(rnd.sample(range(GENES), 200))))
    if spec["step"] == "de" and spec["method"] == "deseq2" and not spec["shared"]:
        # 10 genes detected in every cell (counts + 1 + Poisson(5)), as housekeeping genes are in real data
        tmp = d / "input.loom.tmp"
        shutil.copyfile(ctx["fixture"], tmp)
        rng = np.random.default_rng(3)
        with h5py.File(tmp, "r+") as f:
            x = f["matrix"][:10, :]
            f["matrix"][:10, :] = x + 1 + rng.poisson(5, size=x.shape)
        tmp.replace(d / "input.loom")
    if spec["step"] in ("de", "markers") and spec["method"] != "deseq2":
        # The DE methods (de.v8.py streamed tests, the approximate t-test, Find markers) build a gene-chunked sidecar
        # next to the Loom once, then reuse it. Move a sidecar left by an earlier run into this run's folder, so that
        # every point includes the build, as a first run does (1 million cells: Wilcoxon building it peaked at 8.2 GB,
        # the t-test reusing it at 3.6 GB).
        loom = Path(ctx["loom"])
        for p in [loom.with_name(loom.stem + ".chunked_by_gene.loom"), *loom.parent.glob(loom.stem + "_*.de_cache.npz")]:
            if p.exists():
                (d / "moved_cache").mkdir(exist_ok=True)
                os.replace(p, d / "moved_cache" / p.name)


def read_anon(cid):
    try:
        with open(f"/sys/fs/cgroup/system.slice/docker-{cid}.scope/memory.stat") as f:
            for line in f:
                if line.startswith("anon "):
                    return int(line.split()[1])
    except OSError:
        return None
    return None


def srv_mounts():
    repo = Path(__file__).resolve().parents[2]
    files = [*repo.glob("python/*.py"), *repo.glob("R/*.R"), *repo.glob("java/bin/*.jar")]
    out = []
    for f in files:
        out += ["-v", f"{f}:/srv/{f.name}:ro"]
    return out


def ensure_scaled(ctx, image, mount_srv):
    """JackStraw reads the scaled layer of a scaling run, as the PCA runs do. When the working copy of this size has
    none (scaling recorded in an earlier pass), make it first with the scaling run's command, not timed."""
    loom = Path(ctx["loom"])
    with h5py.File(loom, "r", locking=False) as f:
        if SCALED["seurat"].lstrip("/") in f:
            return
    spec = next(s for s in specs() if s["step"] == "scaling" and s["method"] == "seurat")
    rec = run_one(spec, RunContext(n=ctx["n"], fixture=ctx["fixture"], dir=ctx["dir"] / "prep_scaling"), image, mount_srv)
    if rec["status"] != "ok":
        raise RuntimeError(f"could not make {SCALED['seurat']} for JackStraw at {ctx['n']} cells: {rec['note'][:200]}")


def run_one(spec, ctx, image, mount_srv=False):
    d = ctx["dir"]
    d.mkdir(parents=True, exist_ok=True)
    prepare_inputs(spec, ctx)
    cmd = f"{spec['program']} {spec['build'](ctx)}"
    (d / "cmd.txt").write_text(cmd + "\n")
    threads = str(CPUS)
    env = ["-e", "HOME=/tmp", "-e", "NUMBA_CACHE_DIR=/tmp/numba", "-e", "MPLCONFIGDIR=/tmp/mpl",
           "-e", "POSTGRES_USER=bench", "-e", "POSTGRES_PASSWORD=bench"]
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env += ["-e", f"{v}={threads}"]
    name = f"asapbench_{ctx['n']}_{spec['step']}_{spec['method']}"
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    docker = ["docker", "run", "-d", "--name", name, "--cpus", str(CPUS), "--user", f"{os.getuid()}:{os.getgid()}",
              *env, "-v", f"{BENCH}:{BENCH}", *(srv_mounts() if mount_srv else []), "-w", "/srv", image,
              "/usr/bin/time", "-f", "BENCH_TIME %e %M", "-o", f"{d}/time.txt", "sh", "-c",
              f"{cmd} > {d}/exec.out 2> {d}/exec.err"]
    t0 = time.time()
    cid = subprocess.run(docker, capture_output=True, text=True, check=True).stdout.strip()
    peak_anon = 0
    status = None
    while True:
        st = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}} {{.State.ExitCode}}", cid],
                            capture_output=True, text=True).stdout.split()
        if not st or st[0] != "true":
            break
        a = read_anon(cid)
        if a:
            peak_anon = max(peak_anon, a)
        if time.time() - t0 > spec["timeout_s"]:
            subprocess.run(["docker", "kill", cid], capture_output=True)
            status = "timeout"
            break
        time.sleep(SAMPLE_S)
    host_wall = time.time() - t0
    st = subprocess.run(["docker", "inspect", "-f", "{{.State.ExitCode}}", cid], capture_output=True, text=True).stdout.strip()
    exit_code = int(st) if st.lstrip("-").isdigit() else None
    subprocess.run(["docker", "rm", "-f", cid], capture_output=True)

    elapsed, max_rss_kb = None, None
    tf = d / "time.txt"
    if tf.exists():
        for line in tf.read_text().splitlines():
            if line.startswith("BENCH_TIME"):
                _, e, r = line.split()
                elapsed, max_rss_kb = float(e), int(r)
    out = {}
    oj = d / "output.json"
    if oj.exists():
        try:
            out = json.loads(oj.read_text())
        except Exception:
            out = {}
    note = spec["note"]
    if status == "timeout":
        note = (note + "; " if note else "") + f"stopped at the {spec['timeout_s'] / 3600:g} h limit"
    if status is None:
        if exit_code == 0 and not out.get("displayed_error"):
            status = "ok"
        else:
            status = "failed"
            err = out.get("displayed_error") or ""
            if not err and (d / "exec.err").exists():
                err = " | ".join((d / "exec.err").read_text(errors="replace").strip().splitlines()[-3:])
            if not err and (d / "exec.out").exists():
                err = " | ".join((d / "exec.out").read_text(errors="replace").strip().splitlines()[-3:])
            note = (note + "; " if note else "") + f"exit {exit_code}: {err[:400]}"
    m_kb = max(max_rss_kb or 0, peak_anon // 1024) or None
    rec = dict(step=spec["step"], method=spec["method"], aliases=spec["aliases"], program=spec["program"],
               match=spec["match"], nber_cols=ctx["n"], nber_rows=GENES,
               t=round(elapsed if elapsed is not None else host_wall, 1), m_kb=m_kb,
               rss_kb=max_rss_kb, anon_peak_kb=peak_anon // 1024 if peak_anon else None, host_wall=round(host_wall, 1),
               status=status, note=note, finished=dt.datetime.now().isoformat(timespec="seconds"))
    if spec["variant"]:
        rec["variant"] = spec["variant"]
    (d / "bench.json").write_text(json.dumps(rec, indent=1))
    return rec


def collect():
    pts = []
    for f in sorted(WORK.glob("*/*/bench.json")):
        try:
            pts.append(json.loads(f.read_text()))
        except Exception:
            pass
    current = {(sp["step"], sp["method"]): sp for sp in specs()}
    for r in pts:
        r.setdefault("image", OLD_IMAGE)
        sp = current.get((r["step"], r["method"]))
        if sp:  # names and match conditions as the specs give them now (records keep what they were run with otherwise)
            r["aliases"], r["match"] = sp["aliases"], sp["match"]
    pts.sort(key=lambda r: (r["nber_cols"], r["step"], r["method"]))
    images = "; ".join(IMAGE_NOTES.get(i, i) for i in sorted({r["image"] for r in pts}))
    doc = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "image": images, "cpus": CPUS,
           "genes": GENES, "fixture": "bench/pred/make_fixture.py: synthetic Poisson counts, 12 cell types, 8 samples "
           "(2 batches), median depth 1,500, ~95% zeros; LogNormalize layer, 2,000 HVG, 50-D PCA, clusters precomputed",
           "skipped": SKIPPED, "points": pts}
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1))
    tmp.replace(OUT_JSON)


def loom_opens(loom):
    try:
        with h5py.File(loom, "r") as f:
            return "matrix" in f
    except Exception:
        return False


def working_copy(n):
    wdir = WORK / str(n)
    wdir.mkdir(parents=True, exist_ok=True)
    loom = wdir / "project.loom"
    if not loom.exists():
        tmp = wdir / "project.loom.tmp"
        shutil.copyfile(FIXTURES / f"fx_{n}.loom", tmp)
        # asap_web writes /attrs/anndata_mapping before an export (loom_to_h5ad needs it)
        with h5py.File(tmp, "r+") as f:
            f["attrs/anndata_mapping"] = json.dumps({"x_path": NORM, "raw_x_path": MATRIX, "layers": {}})
        tmp.replace(loom)
    return loom


class RunContext(dict):
    """Arguments of one run. ctx["loom"], the shared working copy of the size, is made on first use: a method that
    reads only the fixture (integration), or is refused at this size, never copies it."""

    def __missing__(self, key):
        if key != "loom":
            raise KeyError(key)
        return str(working_copy(self["n"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sizes", nargs="+", type=int)
    ap.add_argument("--only", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--image", default=IMAGE_DEFAULT)
    ap.add_argument("--rerun-other-image", default="",
                    help="step/method list: run again the records of these methods measured with another image")
    ap.add_argument("--mount-srv", action="store_true",
                    help="mount the working tree's scripts over /srv (harness checks with an older image only)")
    a = ap.parse_args()
    only = {s.strip() for s in a.only.split(",") if s.strip()}
    rerun = {s.strip() for s in a.rerun_other_image.split(",") if s.strip()}

    def recorded(d, key):
        f = d / "bench.json"
        if not f.exists():
            return False
        if key in rerun:
            try:
                return json.loads(f.read_text()).get("image", OLD_IMAGE) == a.image
            except Exception:
                return False
        return True
    for n in a.sizes:
        fixture = FIXTURES / f"fx_{n}.loom"
        while not fixture.exists():
            print(f"[{dt.datetime.now():%H:%M}] waiting for {fixture}", flush=True)
            time.sleep(60)
        for spec in specs():
            key = f"{spec['step']}/{spec['method']}"
            if only and key not in only:
                continue
            d = WORK / str(n) / (f"{spec['step']}__{spec['method']}" + (f"__{spec['variant']}" if spec["variant"] else ""))
            if recorded(d, key) and not a.force:
                continue
            ctx = RunContext(n=n, fixture=str(fixture), dir=d)
            if spec["max_cells"] and n > spec["max_cells"] and spec["variant"]:
                continue
            if spec["max_cells"] and n > spec["max_cells"]:
                d.mkdir(parents=True, exist_ok=True)
                rec = dict(step=spec["step"], method=spec["method"], aliases=spec["aliases"], program=spec["program"],
                           match=spec["match"], nber_cols=n, nber_rows=GENES, t=None, m_kb=None, status="refused",
                           note=(spec["note"] + "; " if spec["note"] else "") + f"not run above {spec['max_cells']:,} cells",
                           finished=dt.datetime.now().isoformat(timespec="seconds"), image=a.image)
                (d / "bench.json").write_text(json.dumps(rec, indent=1))
            else:
                print(f"[{dt.datetime.now():%H:%M}] {n} {key} ...", flush=True)
                free_gb = shutil.disk_usage(BENCH).free / 1e9
                if free_gb < MIN_FREE_GB:
                    print(f"stopping: {free_gb:.0f} GB free on {BENCH} (< {MIN_FREE_GB})", flush=True)
                    sys.exit(1)
                if spec["step"] == "jackstraw":
                    ensure_scaled(ctx, a.image, a.mount_srv)
                rec = run_one(spec, ctx, a.image, a.mount_srv)
                rec["image"] = a.image
                (d / "bench.json").write_text(json.dumps(rec, indent=1))
                loom = Path(ctx["loom"]) if spec["shared"] else None
                if loom and rec["status"] != "ok" and not loom_opens(loom):
                    # a killed writer can leave the working copy unreadable: keep it aside; the next run makes a new copy
                    broken = loom.with_name(f"project.loom.broken_{spec['step']}_{spec['method']}")
                    os.replace(loom, broken)
                    print(f"working copy unreadable after {key}: moved to {broken.name}", flush=True)
                print(f"[{dt.datetime.now():%H:%M}] {n} {key} {rec['status']} t={rec['t']} m_kb={rec['m_kb']} {rec['note'][:200]}",
                      flush=True)
            collect()
    collect()
    print("done", flush=True)


if __name__ == "__main__":
    main()
