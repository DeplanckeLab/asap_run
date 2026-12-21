#!/usr/bin/env python3
"""Agreement of jackstraw.v8.py with Seurat's JackStraw + ScoreJackStraw on one scaled matrix.

usage: agreement.py --loom L --input_meta /layers/... --features /row_attrs/... --seurat_dir DIR --label NAME -o OUT.json
                    [--script /srv/jackstraw.v8.py] [--workers 16] [--seeds 42,1,2,3,4]

DIR holds what seurat_jackstraw.R wrote with --details details.h5 --export_shuffles (output.json, details.h5).
Two comparisons:
  replay       jackstraw.v8.py with the very features and permutations Seurat drew in each replicate: the fake
               loadings, empirical p-values and PC scores must then be Seurat's, up to the accuracy of the truncated
               SVD (irlba, tol 1e-5) that Seurat's RunPCA uses where jackstraw.v8.py solves the eigenproblem exactly.
  independent  jackstraw.v8.py with its own draws (numpy), one run per seed: a statistical agreement (PC scores,
               significant PCs, QQ curves, null distributions).
Writes OUT.json (per-PC table, summary, QQ curves), read by the notebook.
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


def load_script(path):
    sys.path.insert(0, _os.path.dirname(_os.path.abspath(path)))   # loom_chunks.py sits next to it
    spec = importlib.util.spec_from_file_location("jackstraw_v8", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["jackstraw_v8"] = mod
    spec.loader.exec_module(mod)
    return mod


def ks_two_sample(a, b):
    """Two-sample Kolmogorov-Smirnov statistic (largest distance between the two empirical distributions)."""
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, side="right") / len(a) - np.searchsorted(b, grid, side="right") / len(b))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loom", required=True)
    ap.add_argument("--input_meta", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--seurat_dir", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("-o", required=True)
    ap.add_argument("--script", default="/srv/jackstraw.v8.py")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seeds", default="42,1,2,3,4")
    ap.add_argument("--pc_thresh", type=float, default=0.05)
    a = ap.parse_args()
    js = load_script(a.script)

    sj = json.load(open(_os.path.join(a.seurat_dir, "output.json")))
    with h5py.File(_os.path.join(a.seurat_dir, "details.h5"), "r") as d:
        # hdf5r writes R arrays with their dimensions reversed for h5py
        s_emp = d["empirical_p"][()].T                  # features x dims
        s_fake = d["fake"][()].T                        # null values x dims
        s_load = d["loadings"][()].T                    # features x dims
        s_rows = d["feature_rows"][()].astype(np.int64)
        s_pc = np.asarray(d["pc_pvalues"][()], dtype=np.float64)
        sh_genes = d["shuffle_features"][()].T.astype(np.int64)        # replicates x s
        sh_perms = d["shuffle_permutations"][()].transpose(2, 1, 0)    # replicates x s x cells
        # Seurat's JackStraw body run with other seeds (seurat_jackstraw.R --extra_seed_offsets)
        extra = None
        if "extra_pc_pvalues" in d:
            extra = dict(offsets=np.atleast_1d(d["extra_offsets"][()]).astype(int).tolist(),
                         pc_pvalues=np.atleast_2d(d["extra_pc_pvalues"][()].T), n_sig=np.atleast_2d(d["extra_n_sig"][()].T),
                         offset0_identical=bool(d["extra_offset0_emp_identical"][()].ravel()[0]) if "extra_offset0_emp_identical" in d else None)
    dims, n_rep, prop, thresh = int(sj["dims"]), int(sj["num_replicate"]), float(sj["prop_freq"]), float(sj["score_thresh"])
    assert s_emp.shape[1] == dims and sh_genes.shape[0] == n_rep, (s_emp.shape, sh_genes.shape)

    # The matrix, read and filtered as jackstraw.v8.py does
    with h5py.File(a.loom, "r", locking=False) as f:
        n_cells = f["col_attrs/CellID"].shape[0]
        rows = np.flatnonzero(f[a.features][()].astype(int).ravel() == 1)
    x, mn, mx = js.read_features(a.loom, a.input_meta, False, rows, n_cells, np.float64, a.workers)
    keep = mx > mn
    x, rows = np.ascontiguousarray(x[keep]), rows[keep]
    assert np.array_equal(rows, s_rows), "Seurat and jackstraw.v8.py do not use the same features"
    g = len(rows)
    s = sh_genes.shape[1]
    assert s == js.n_shuffled_features(g, prop), (s, js.n_shuffled_features(g, prop))

    # ── Replay of Seurat's draws ──
    t0 = time.time()
    shuffles = [(sh_genes[r], sh_perms[r]) for r in range(n_rep)]
    rep = js.jackstraw_matrix(x, dims, n_rep, prop, thresh, 0, a.workers, shuffles=shuffles)
    t_replay = time.time() - t0
    r_fake = rep["fake"].reshape(-1, dims)
    assert r_fake.shape == s_fake.shape, (r_fake.shape, s_fake.shape)
    # Seurat's own real loadings with jackstraw.v8.py's exact null: isolates the effect of irlba on the real PCA
    mixed_emp = js.empirical_pvalues(s_load, r_fake)
    mixed_pc, _ = js.score_pcs(mixed_emp, thresh)

    # ── Independent draws ──
    seeds = [int(v) for v in a.seeds.split(",")]
    ind = []
    for seed in seeds:
        tm = {}
        t0 = time.time()
        res = js.jackstraw_matrix(x, dims, n_rep, prop, thresh, seed, a.workers, timings=tm)
        ind.append(dict(seed=seed, res=res, seconds=time.time() - t0))
    first = ind[0]["res"]

    def log10p(p):
        return np.log10(np.maximum(p, 1e-300))

    from scipy.stats import ks_2samp
    # Seurat's runs with other seeds (offset 0 repeats JackStraw itself and is left out of the ranges)
    s_sets_p, s_sets_n = [s_pc], [(s_emp <= thresh).sum(axis=0)]
    if extra is not None:
        for i, off in enumerate(extra["offsets"]):
            if off == 0:
                assert extra["offset0_identical"], "the JackStraw body with offset 0 does not give JackStraw's values"
                assert np.array_equal(extra["pc_pvalues"][i], s_pc)
            else:
                s_sets_p.append(extra["pc_pvalues"][i])
                s_sets_n.append(extra["n_sig"][i])
    s_sets_p, s_sets_n = np.array(s_sets_p), np.array(s_sets_n)
    a_sets_p = np.array([r["res"]["pc_pvalues"] for r in ind])
    a_sets_n = np.array([r["res"]["n_significant_features"] for r in ind])

    s_nsig = (s_emp <= thresh).sum(axis=0)
    per_pc = []
    for j in range(dims):
        row = dict(
            pc=j + 1,
            seurat_p=float(s_pc[j]), replay_p=float(rep["pc_pvalues"][j]),
            asap_p=float(first["pc_pvalues"][j]),
            asap_p_min=float(min(r["res"]["pc_pvalues"][j] for r in ind)),
            asap_p_max=float(max(r["res"]["pc_pvalues"][j] for r in ind)),
            seurat_n_sig=int(s_nsig[j]), replay_n_sig=int(rep["n_significant_features"][j]),
            asap_n_sig=int(first["n_significant_features"][j]),
            seurat_runs_n_sig_min=int(s_sets_n[:, j].min()), seurat_runs_n_sig_max=int(s_sets_n[:, j].max()),
            asap_runs_n_sig_min=int(a_sets_n[:, j].min()), asap_runs_n_sig_max=int(a_sets_n[:, j].max()),
            seurat_runs_p_min=float(s_sets_p[:, j].min()), seurat_runs_p_max=float(s_sets_p[:, j].max()),
            # replay against Seurat, same draws
            loading_max_abs_diff=float(np.max(np.abs(np.abs(rep["loadings"][:, j]) - np.abs(s_load[:, j])))),
            loading_abs_cor=float(abs(np.corrcoef(rep["loadings"][:, j], s_load[:, j])[0, 1])),
            fake_max_abs_diff=float(np.max(np.abs(np.abs(r_fake[:, j]) - np.abs(s_fake[:, j])))),
            fake_abs_cor=float(np.corrcoef(np.abs(r_fake[:, j]), np.abs(s_fake[:, j]))[0, 1]),
            emp_p_identical=float(np.mean(rep["empirical_p"][:, j] == s_emp[:, j])),
            emp_p_max_abs_diff=float(np.max(np.abs(rep["empirical_p"][:, j] - s_emp[:, j]))),
            mixed_p=float(mixed_pc[j]),
            mixed_emp_p_identical=float(np.mean(mixed_emp[:, j] == s_emp[:, j])),
            # independent draws against Seurat
            null_ks=ks_two_sample(np.abs(first["fake"].reshape(-1, dims)[:, j]), np.abs(s_fake[:, j])),
            null_ks_p=float(ks_2samp(np.abs(first["fake"].reshape(-1, dims)[:, j]), np.abs(s_fake[:, j])).pvalue),
            qq_max_abs_diff=float(np.max(np.abs(np.sort(first["empirical_p"][:, j]) - np.sort(s_emp[:, j])))),
            emp_p_spearman=float(np.corrcoef(np.argsort(np.argsort(first["empirical_p"][:, j])),
                                             np.argsort(np.argsort(s_emp[:, j])))[0, 1]),
            eigenvalue=float(rep["eigenvalues"][j]), variance=float(rep["eigenvalues"][j] / max(1, n_cells - 1)),
        )
        per_pc.append(row)

    def sig(p):
        return [int(i + 1) for i in np.flatnonzero(np.asarray(p) < a.pc_thresh)]
    sig_seurat = sig(s_pc)
    summary = dict(
        label=a.label, n_cells=int(n_cells), n_features=int(g), dims=dims, num_replicate=n_rep, n_shuffled=int(s),
        n_null=int(n_rep * s), score_thresh=thresh, pc_thresh=a.pc_thresh, seurat_version=sj.get("seurat_version"),
        seurat_workers=sj.get("workers"), seurat_jackstraw_s=sj["timings"]["jackstraw_s"], seurat_total_s=sj["timings"]["total_s"],
        replay_s=round(t_replay, 2), asap_s=[round(r["seconds"], 2) for r in ind], seeds=seeds,
        significant_seurat=sig_seurat, significant_replay=sig(rep["pc_pvalues"]),
        n_seurat_runs=int(len(s_sets_p)), n_asap_runs=int(len(a_sets_p)),
        significant_seurat_runs=[sig(p) for p in s_sets_p],
        seurat_offset0_identical=None if extra is None else extra["offset0_identical"],
        significant_asap=[sig(r["res"]["pc_pvalues"]) for r in ind],
        same_significant_replay=sig(rep["pc_pvalues"]) == sig_seurat,
        same_significant_asap=[sig(r["res"]["pc_pvalues"]) == sig_seurat for r in ind],
        replay_emp_p_identical=float(np.mean(rep["empirical_p"] == s_emp)),
        replay_emp_p_max_abs_diff=float(np.max(np.abs(rep["empirical_p"] - s_emp))),
        replay_fake_max_abs_diff=float(np.max(np.abs(np.abs(r_fake) - np.abs(s_fake)))),
        replay_log10p_max_abs_diff=float(np.max(np.abs(log10p(rep["pc_pvalues"]) - log10p(s_pc)))),
        asap_log10p_max_abs_diff=[float(np.max(np.abs(log10p(r["res"]["pc_pvalues"]) - log10p(s_pc)))) for r in ind],
    )
    # QQ curves (JackStrawPlot): at most 400 ranks per PC, denser where the plot looks (small p-values)
    q = js.qq_table(first["empirical_p"], max_points=10**9)
    theo = q[:, 0]
    idx = np.unique(np.concatenate([np.arange(min(g, 150)), np.round(np.linspace(0, g - 1, 250)).astype(int)]))
    qq = dict(theoretical=theo[idx].tolist(),
              seurat=np.sort(s_emp, axis=0)[idx].T.tolist(), replay=np.sort(rep["empirical_p"], axis=0)[idx].T.tolist(),
              asap=np.sort(first["empirical_p"], axis=0)[idx].T.tolist())
    out = dict(summary=summary, per_pc=per_pc, qq=qq,
               asap_seeds=[dict(seed=r["seed"], pc_pvalues=r["res"]["pc_pvalues"].tolist(),
                                n_sig=r["res"]["n_significant_features"].tolist()) for r in ind],
               seurat_runs=[dict(run=i, pc_pvalues=s_sets_p[i].tolist(), n_sig=s_sets_n[i].tolist()) for i in range(len(s_sets_p))])
    with open(a.o, "w") as f:
        json.dump(out, f)
    print(json.dumps(summary, indent=1))
    print("pc  seurat_p   replay_p   asap_p     n_sig(S/R/A)   fake_maxdiff  emp_identical")
    for r in per_pc:
        print(f"{r['pc']:2d}  {r['seurat_p']:9.3g}  {r['replay_p']:9.3g}  {r['asap_p']:9.3g}  "
              f"{r['seurat_n_sig']:4d}/{r['replay_n_sig']:4d}/{r['asap_n_sig']:4d}   {r['fake_max_abs_diff']:.2e}     {r['emp_p_identical']:.4f}")


if __name__ == "__main__":
    main()
