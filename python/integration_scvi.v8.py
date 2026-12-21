#!/usr/bin/env python3
"""scVI batch integration (Lopez et al. 2018, Nat Methods 15:1053) for integration.v8.R --method scvi.

integration.v8.R merges the projects, selects the variable genes (vst) and exports their raw counts; this script
trains scVI on them and writes the latent space, which integration.v8.R stores as /col_attrs/_scvi.

    python3 integration_scvi.v8.py --input DIR/scvi_input.h5ad --batch DIR/scvi_batch.txt \
        --output DIR/scvi_latent.h5 -o DIR [--n_latent 30] [--n_layers 2] [--max_epochs N] [--seed 42] [--threads 16]

Input:  --input  AnnData HDF5 as BPCells::write_matrix_anndata_hdf5 writes it: X = raw counts, cells x genes, sparse
                 (csr_matrix group; csc_matrix or a dense dataset also read), obs = cells in the merged order.
        --batch  one batch label per line, in the obs order.
Output: --output HDF5 with dataset /latent, float32 (n_cells, n_latent), rows in the obs order (h5py).
        -o DIR   output.json: n_latent, epochs, train/validation ELBO, warnings, versions, seconds; on failure
                 {"displayed_error": ...} and exit status 1.

scvi-tools and PyTorch live in their own virtual environment (/opt/scvi_env, see Dockerfile.v8.13), whose numpy, anndata
and h5py are newer than the image's. Started with any other interpreter, the script re-executes itself with
/opt/scvi_env/bin/python ($ASAP_SCVI_PYTHON overrides the path), so integration.v8.R can call plain python3.

Model, as the scvi-tools tutorial "Atlas-level integration of lung data" (docs.scvi-tools.org, scrna/harmonization):
SCVI.setup_anndata(batch_key=...), SCVI(n_layers=2, n_latent=30, gene_likelihood="nb"), train() with its defaults
(max_epochs = min(round(20,000 / n_cells x 400), 400), get_max_epochs_heuristic; minibatches of 128; 90% of the cells
for training, 10% for validation), latent = get_latent_representation() (mean of q(z|x)).
One change from train()'s defaults: early stopping on, with the scvi Trainer's own settings (validation ELBO, patience 45
epochs, min_delta 0): the validation ELBO is then computed every epoch (reported in output.json), and small datasets,
which get up to 400 epochs, stop when it no longer improves.
CPU only. Torch threads = --threads; data loading in the main process (scvi-tools default, dl_num_workers 0).
"""
from __future__ import annotations
# OpenBLAS in the numpy/scipy wheels supports at most 64 threads. On nodes with more cores, OpenMP code that calls BLAS from
# every thread overflows that limit and segfaults. Cap both pools before numpy/scipy/torch are loaded.
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    _n = _os.environ.get(_v, "").strip()
    _os.environ[_v] = str(max(1, min(int(_n) if _n.isdigit() else (_os.cpu_count() or 1), 64)))
import argparse
import json
import os
import shutil
import sys
import tempfile
import time

SCVI_PYTHON_DEFAULT = "/opt/scvi_env/bin/python"
REEXEC_MARK = "ASAP_SCVI_REEXEC"   # set before re-executing, so a misconfigured environment cannot loop
MIN_CELLS = 100                    # below this many cells, scVI is not trained (too few to fit a neural network)
N_LATENT_DEFAULT = 30              # scvi-tools atlas integration tutorial
N_LAYERS_DEFAULT = 2
GENE_LIKELIHOOD = "nb"
THREADS_DEFAULT = 16
READ_CHUNK = 1 << 24               # values read per block from the h5ad (16 M)

OUTPUT_JSON_NAME = "output.json"
_output_json_path: str | None = None
_t0 = time.time()


def _write_json(payload: dict) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=1)
    if _output_json_path:
        tmp = _output_json_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, _output_json_path)
    else:
        print(text)


class ErrorJSON(Exception):
    """Write {"displayed_error": message} to output.json and exit 1 (shown to the user, mailed as [ASAP Run Error])."""
    def __init__(self, message: str):
        super().__init__(message)
        print(f"ERROR: {message}", file=sys.stderr, flush=True)
        _write_json({"displayed_error": message})
        sys.exit(1)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        ErrorJSON(f"integration_scvi.v8.py: {message}. This is an ASAP error, please report it to the ASAP team.")


def parse_args(argv=None) -> argparse.Namespace:
    p = _Parser(description="scVI batch integration (called by integration.v8.R --method scvi)")
    p.add_argument("--input", required=True, help="AnnData HDF5 of raw counts, cells x genes (BPCells writer)")
    p.add_argument("--batch", required=True, help="batch label per line, in the obs order")
    p.add_argument("--output", required=True, help="HDF5 file written with dataset /latent (n_cells x n_latent)")
    p.add_argument("-o", "--output_dir", default=None, help="folder of output.json (default: stdout)")
    p.add_argument("--n_latent", type=int, default=N_LATENT_DEFAULT)
    p.add_argument("--n_layers", type=int, default=N_LAYERS_DEFAULT)
    p.add_argument("--max_epochs", type=int, default=None,
                   help="default: scvi-tools heuristic min(round(20000 / n_cells * 400), 400)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=THREADS_DEFAULT)
    return p.parse_args(argv)


def _early_output_dir(argv) -> str | None:
    """-o / --output_dir from the raw arguments, so that argument errors also reach output.json."""
    for i, a in enumerate(argv):
        if a in ("-o", "--output_dir") and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--output_dir="):
            return a.split("=", 1)[1]
    return None


def _set_output_dir(d: str | None) -> None:
    global _output_json_path
    if d:
        os.makedirs(d, exist_ok=True)
        _output_json_path = os.path.join(d, OUTPUT_JSON_NAME)


def ensure_scvi_interpreter() -> None:
    """Re-execute with the scVI environment's interpreter unless already running in it (or scvi imports here)."""
    py = os.environ.get("ASAP_SCVI_PYTHON", SCVI_PYTHON_DEFAULT)
    env_prefix = os.path.dirname(os.path.dirname(py))
    if os.path.realpath(sys.prefix) == os.path.realpath(env_prefix):
        return
    if not os.environ.get(REEXEC_MARK) and os.access(py, os.X_OK):
        os.environ[REEXEC_MARK] = "1"
        sys.stdout.flush()
        sys.stderr.flush()
        os.execv(py, [py, os.path.abspath(__file__), *sys.argv[1:]])
    import importlib.util
    if importlib.util.find_spec("scvi") is None or importlib.util.find_spec("torch") is None:
        ErrorJSON("scVI integration is not available in this ASAP image (the scVI environment "
                  f"{env_prefix} is missing). Choose another integration method (Harmony), and report it to the "
                  "ASAP team.")


## ── Input ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def _decode(a) -> list[str]:
    return [x.decode("utf-8", "replace") if isinstance(x, bytes) else str(x) for x in a]


def read_index(f, group: str) -> list[str] | None:
    """obs / var index of an AnnData HDF5 (dataframe encoding: attribute _index names the index column)."""
    if group not in f:
        return None
    g = f[group]
    key = g.attrs.get("_index", "_index")
    if isinstance(key, bytes):
        key = key.decode()
    if key not in g or not hasattr(g[key], "shape"):
        return None
    return _decode(g[key][()])


class CountChecker:
    """Accumulates per-gene totals and checks that the values are counts (finite, non-negative, whole)."""
    def __init__(self, n_genes: int):
        import numpy as np
        self.np = np
        self.gene_sum = np.zeros(n_genes, dtype=np.float64)
        self.bad = None   # first problem found

    def add(self, data, gene_idx) -> None:
        np = self.np
        if self.bad is None and data.dtype.kind == "f":
            if not np.isfinite(data).all():
                self.bad = "missing (NaN) or infinite values"
            elif (data < 0).any():
                self.bad = "negative values"
            elif (data != np.floor(data)).any():
                self.bad = "non-integer values"
        elif self.bad is None and data.dtype.kind == "i" and (data < 0).any():
            self.bad = "negative values"
        self.gene_sum += np.bincount(gene_idx, weights=data, minlength=self.gene_sum.size)


def read_counts(path: str):
    """X of the h5ad as a float32 CSR matrix (cells x genes), with obs and var names and the per-gene totals.
    Streams the file in blocks: no float64 copy of the values is made."""
    import h5py
    import numpy as np
    import scipy.sparse as sp
    try:
        f = h5py.File(path, "r")
    except OSError as e:
        ErrorJSON(f"Could not read the scVI input file {path}: {e}. This is an ASAP error, please report it.")
    with f:
        if "X" not in f:
            ErrorJSON(f"The scVI input file {path} has no X matrix. This is an ASAP error, please report it.")
        X = f["X"]
        obs = read_index(f, "obs")
        var = read_index(f, "var")
        if isinstance(X, h5py.Group):
            enc = X.attrs.get("encoding-type", b"")
            enc = enc.decode() if isinstance(enc, bytes) else str(enc)
            if enc not in ("csr_matrix", "csc_matrix"):
                ErrorJSON(f"Unsupported X encoding '{enc}' in the scVI input file. This is an ASAP error, please report it.")
            shape = tuple(int(s) for s in X.attrs["shape"])
            n_cells, n_genes = shape
            nnz = int(X["data"].shape[0])
            n_minor = n_genes if enc == "csr_matrix" else n_cells
            idx_dtype = np.int32 if max(nnz, n_cells, n_genes) < 2**31 - 1 else np.int64
            data = np.empty(nnz, dtype=np.float32)
            indices = np.empty(nnz, dtype=idx_dtype)
            indptr = X["indptr"][()].astype(idx_dtype, copy=False)
            checker = CountChecker(n_genes)
            for s in range(0, nnz, READ_CHUNK):
                e = min(s + READ_CHUNK, nnz)
                d = X["data"][s:e]
                i = X["indices"][s:e]
                if i.size and (int(i.max()) >= n_minor or int(i.min()) < 0):
                    ErrorJSON("The scVI input matrix is corrupted (index out of range). This is an ASAP error, please report it.")
                if enc == "csr_matrix":
                    checker.add(d, i)
                else:  # csc: gene of each value from indptr
                    genes = np.searchsorted(indptr, np.arange(s, e), side="right") - 1
                    checker.add(d, genes)
                data[s:e] = d
                indices[s:e] = i
            if enc == "csr_matrix":
                m = sp.csr_matrix((data, indices, indptr), shape=shape)
            else:
                m = sp.csc_matrix((data, indices, indptr), shape=shape).tocsr()
        else:  # dense dataset, cells x genes
            n_cells, n_genes = X.shape
            checker = CountChecker(n_genes)
            blocks = []
            step = max(1, READ_CHUNK // max(1, n_genes))
            for s in range(0, n_cells, step):
                blk = X[s:s + step]
                r, c = np.nonzero(blk)
                checker.add(blk[r, c], c)
                blocks.append(sp.csr_matrix(blk.astype(np.float32)))
            m = sp.vstack(blocks, format="csr") if blocks else sp.csr_matrix((n_cells, n_genes), dtype=np.float32)
        m.sort_indices()
        return m, obs, var, checker


def read_batches(path: str) -> list[str]:
    try:
        with open(path, encoding="utf-8", errors="replace", newline="") as fh:
            lines = fh.read().split("\n")
    except OSError as e:
        ErrorJSON(f"Could not read the batch file {path}: {e}. This is an ASAP error, please report it.")
    if lines and lines[-1] == "":
        lines.pop()
    return [x[:-1] if x.endswith("\r") else x for x in lines]


## ── Training ──────────────────────────────────────────────────────────────────────────────────────────────────────

def run(args, work_dir: str) -> None:
    import warnings as pywarnings
    import h5py
    import numpy as np
    import pandas as pd

    warnings: list[str] = []
    t_start = time.time()

    labels = read_batches(args.batch)
    X, obs_names, var_names, checker = read_counts(args.input)
    n_cells, n_genes_in = X.shape
    print(f"read {n_cells} cells x {n_genes_in} genes, {X.nnz} non-zero values ({time.time() - t_start:.1f} s)", flush=True)
    if obs_names is not None and len(obs_names) != n_cells:
        ErrorJSON(f"The scVI input file has {len(obs_names)} cell names for {n_cells} cells. This is an ASAP error, please report it.")
    if len(labels) != n_cells:
        ErrorJSON(f"The batch file has {len(labels)} labels for {n_cells} cells. This is an ASAP error, please report it.")
    if checker.bad:
        ErrorJSON(f"scVI models raw counts, but the merged matrix holds {checker.bad}. Integrate projects whose main "
                  "matrix holds raw counts (whole numbers, as uploaded before normalization), or choose Harmony, which "
                  "works on normalized data.")
    if n_cells < MIN_CELLS:
        ErrorJSON(f"scVI needs at least {MIN_CELLS} cells to train its model, and the merged projects have {n_cells}. "
                  "Choose Harmony for so few cells.")

    keep = checker.gene_sum > 0
    n_zero_genes = int((~keep).sum())
    if n_zero_genes == n_genes_in:
        ErrorJSON("None of the selected genes has any count in the merged projects, so scVI has nothing to model. "
                  "Check that the projects hold raw counts, or choose Harmony.")
    if n_zero_genes:
        X = X[:, np.flatnonzero(keep)]
        warnings.append(f"{n_zero_genes} of the {n_genes_in} selected genes have no counts in any cell; scVI was "
                        f"trained on the other {n_genes_in - n_zero_genes}.")
    n_genes = X.shape[1]
    cell_sum = np.asarray(X.sum(axis=1)).ravel()
    n_empty = int((cell_sum == 0).sum())
    if n_empty:
        warnings.append(f"{n_empty} cells have no counts in the selected genes; their scVI coordinates carry no "
                        "information. Consider filtering them out before integration.")

    batch_cat = pd.Categorical(labels)
    n_batches = len(batch_cat.categories)
    if n_batches == 1:
        warnings.append("All cells belong to a single batch, so scVI corrected no batch effect: its latent space is a "
                        "dimension reduction only. Give a batch per project, or a batch column, to integrate.")

    import torch
    import scvi
    import anndata as ad
    from lightning.pytorch import Callback

    # Lightning's notes on CPU runs (no GPU, few data loader workers) are expected here: keep them out of the logs.
    for pat in (".*does not have many workers.*", ".*GPU available.*", ".*TPU available.*", ".*LeafSpec.*",
                ".*Trying to infer the `batch_size`.*"):
        pywarnings.filterwarnings("ignore", message=pat)

    scvi.settings.seed = args.seed
    scvi.settings.num_threads = args.threads
    scvi.settings.dl_num_workers = 0
    scvi.settings.logging_dir = os.path.join(work_dir, "scvi_log")  # Lightning's default_root_dir
    scvi.settings.verbosity = 30  # warnings only

    adata = ad.AnnData(X=X, obs=pd.DataFrame({"batch": batch_cat}, index=[str(i) for i in range(n_cells)]),
                       var=pd.DataFrame(index=[str(i) for i in range(n_genes)]))
    scvi.model.SCVI.setup_anndata(adata, batch_key="batch")
    model = scvi.model.SCVI(adata, n_layers=args.n_layers, n_latent=args.n_latent, gene_likelihood=GENE_LIKELIHOOD)
    max_epochs = args.max_epochs or scvi.model.get_max_epochs_heuristic(n_cells)

    class EpochLog(Callback):
        def __init__(self):
            self.t = time.time()

        def on_train_epoch_end(self, trainer, pl_module):
            m = trainer.callback_metrics
            vals = " ".join(f"{k}={float(m[k]):.2f}" for k in ("elbo_train", "elbo_validation") if k in m)
            print(f"epoch {trainer.current_epoch + 1}/{max_epochs} {vals} ({time.time() - self.t:.1f} s)", flush=True)
            self.t = time.time()

    print(f"scVI: {n_cells} cells, {n_genes} genes, {n_batches} batches, n_latent={args.n_latent}, "
          f"n_layers={args.n_layers}, max_epochs={max_epochs}, threads={torch.get_num_threads()}", flush=True)
    t_train = time.time()
    model.train(max_epochs=max_epochs, accelerator="cpu", devices=1, early_stopping=True,
                enable_progress_bar=False, callbacks=[EpochLog()])
    seconds_training = time.time() - t_train

    hist = model.history
    def last(key):
        if key in hist and len(hist[key]):
            v = float(hist[key].iloc[-1, 0])
            return v if np.isfinite(v) else None
        return None
    epochs = int(len(hist["elbo_train"])) if "elbo_train" in hist else None
    train_elbo = last("elbo_train")
    val_elbo = last("elbo_validation")

    t_lat = time.time()
    latent = np.asarray(model.get_latent_representation(), dtype=np.float32)
    seconds_latent = time.time() - t_lat
    if latent.shape != (n_cells, args.n_latent):
        ErrorJSON(f"scVI returned a latent space of shape {latent.shape}, expected ({n_cells}, {args.n_latent}). "
                  "This is an ASAP error, please report it.")
    if train_elbo is None or not np.isfinite(latent).all():
        ErrorJSON("scVI training diverged (the loss or the latent space is not a number). Check the merged projects "
                  "for cells or genes with extreme counts, try again with another seed, or choose Harmony.")

    out_tmp = args.output + ".tmp"
    with h5py.File(out_tmp, "w") as f:
        f.create_dataset("latent", data=latent, dtype="float32")
    os.replace(out_tmp, args.output)

    early_stopped = epochs is not None and epochs < max_epochs
    payload = {
        "n_latent": args.n_latent,
        "n_layers": args.n_layers,
        "gene_likelihood": GENE_LIKELIHOOD,
        "epochs": epochs,
        "max_epochs": max_epochs,
        "early_stopped": early_stopped,
        "train_elbo_last": train_elbo,
        "validation_elbo_last": val_elbo,
        "n_cells": n_cells,
        "n_genes": n_genes,
        "n_genes_input": n_genes_in,
        "n_batches": n_batches,
        "batch_size": 128,
        "seed": args.seed,
        "threads": torch.get_num_threads(),
        "latent_path": "/latent",
        "warnings": warnings,
        "scvi_tools_version": scvi.__version__,
        "torch_version": torch.__version__,
        "python": sys.executable,
        "seconds_training": round(seconds_training, 1),
        "seconds_latent": round(seconds_latent, 1),
        "seconds": round(time.time() - _t0, 1),
    }
    _write_json(payload)
    print(f"done: {epochs} epochs, train ELBO {train_elbo}, validation ELBO {val_elbo}, {payload['seconds']} s", flush=True)


def main() -> None:
    _set_output_dir(_early_output_dir(sys.argv[1:]))
    args = parse_args()
    _set_output_dir(args.output_dir)
    if args.threads < 1:
        ErrorJSON("--threads must be at least 1. This is an ASAP error, please report it.")
    if args.n_latent < 1 or args.n_layers < 1 or (args.max_epochs is not None and args.max_epochs < 1):
        ErrorJSON("--n_latent, --n_layers and --max_epochs must be at least 1. Change them in the integration form.")
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = str(min(args.threads, 64))
    for p in (args.input, args.batch):
        if not os.path.isfile(p):
            ErrorJSON(f"scVI input file not found: {p}. This is an ASAP error, please report it.")
    ensure_scvi_interpreter()
    # Writable caches for numba / matplotlib and Lightning's folder (HOME, /srv and site-packages may be read-only)
    work_dir = tempfile.mkdtemp(prefix="asap_scvi_")
    os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(work_dir, "numba"))
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(work_dir, "mpl"))
    try:
        run(args, work_dir)
    except SystemExit:
        raise
    except MemoryError:
        ErrorJSON("scVI ran out of memory. Integrate fewer cells or fewer variable genes, or choose Harmony.")
    except Exception as e:  # unexpected: keep the traceback in the log, a readable message in output.json
        import traceback
        traceback.print_exc()
        ErrorJSON(f"scVI integration failed: {type(e).__name__}: {e}. Try again with another seed or choose Harmony; "
                  "if it persists, report it to the ASAP team.")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
