#!/usr/bin/env python3
"""Wall time and peak RAM of JackStraw: ASAP's jackstraw.v8.py against Seurat's JackStraw + ScoreJackStraw.

usage: run_bench.py SIZE [SIZE ...] [--only method[,method...]] [--force] [--image IMAGE] [--prepare-only]

For each size (number of cells; fixtures of bench/pred, 30,000 genes, 2,000 HVG):
  1. working copy  <JS>/work/<size>/project.loom  (copy of the read-only fixture)
  2. scaled layer  /layers/_scale_js_seurat       (ASAP's scaling.v8.R, Seurat ScaleData on the 2,000 HVG, as
                                                   bench/pred/run_bench.py does)
  3. the methods of specs(), one container at a time (`docker run --cpus 16 --memory 100g`, thread variables at 16),
     each timed with /usr/bin/time: <JS>/work/<size>/<method>/bench.json, all records in <JS>/jackstraw_bench.json
     and results/jackstraw_bench.json next to this script (read by the notebook).
A Seurat series stops at its first size that passes 6 h or 100 GB; larger sizes are recorded as "not_run".
Seurat runs in its best case (16 workers, RunPCA with 20 PCs, no scan of the matrix for globals: see specs()). Run
only when named in --only: `seurat_mc16_default_d20` (Seurat with its defaults), `seurat_seq_r3_d20` (the probes the
notebook extrapolates from: one worker, 3 replicates) and `seurat_mc<W>_d20` (W = 8, 6, 4, 3 or 2 workers, draws
exported for agreement.py).
Peak RAM = max(GNU time maximum RSS, the container cgroup's `anon` + `shmem` sampled every 2 s): as
bench/pred/run_bench.py (forked workers share copy-on-write pages, so their RSS cannot be summed), plus the shared
memory, where jackstraw.v8.py holds the matrix.
The run in progress is stopped when the host has less than 250 GB of available memory (shared server).
"""
import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import h5py

JS = Path(os.environ.get("ASAP_JS_DIR", "/data/gardeux/asap_bench/jackstraw"))
FIXTURES = Path(os.environ.get("ASAP_FIXTURES_DIR", "/data/gardeux/asap_bench/fixtures"))
WORK = JS / "work"
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT_JSON = JS / "jackstraw_bench.json"
IMAGE_DEFAULT = "asap_run:bench-v8.13"
CPUS = 16
GENES = 30000
MEM_LIMIT_GB = 100          # ASAP's memory limit per job
TIMEOUT_S = 6 * 3600        # a run is stopped after 6 h (ASAP's own limit is 2 days; larger sizes are extrapolated)
SAMPLE_S = 2
HOST_MIN_AVAILABLE_GB = 250  # stop the run in progress below this (other users' jobs come first)
MIN_FREE_DISK_GB = 500

NORM = "/layers/_norm_1_seurat"
HVG = "/row_attrs/_hvg_1_vst"
SCALED = "/layers/_scale_js_seurat"


def m(method, program, build, series, dims, timeout_s=TIMEOUT_S, note="", probe=False):
    """probe: run only when named in --only (not part of the default run)."""
    return dict(method=method, program=program, build=build, series=series, dims=dims, timeout_s=timeout_s, note=note,
                probe=probe)


def specs():
    """Methods in run order. build(ctx) returns the argument string after the program. `series`: runs of one series
    stop at the first size that is not ok (Seurat); None = always run."""
    S = []
    for dims in (20, 50):
        S.append(m(f"asap_d{dims}", "python3 /srv/jackstraw.v8.py",
                   lambda c, dims=dims: f"-loom {c['loom']} --input_meta {SCALED} --features {HVG} --n_pcs {dims} "
                   f"--num_replicate 100 --prop_freq 0.01 --score_thresh 1e-05 --seed 42 --workers {CPUS} "
                   f"--output_meta /row_attrs/_jackstraw_b{dims} -o {c['dir']}",
                   series=None, dims=dims, note="jackstraw.v8.py, 16 workers"))
    # Seurat's best case: 16 workers (JackStraw runs its replicates through future), RunPCA with 20 PCs only (the
    # fewest JackStraw needs for dims = 20; Seurat's default is 50), and future's scan of the scaled matrix for global
    # variables switched off (seurat_jackstraw.R --globals_method ordered, its default).
    seurat = (f"--loom {{loom}} --input_meta {SCALED} --features {HVG} --dims 20 --npcs 20 --prop_freq 0.01 "
              f"--score_thresh 1e-05 -o {{dir}}")
    S.append(m("seurat_mc16_d20", "Rscript --vanilla /bench/seurat_jackstraw.R",
               lambda c: seurat.format(**c) + f" --num_replicate 100 --workers {CPUS}",
               series="seurat_mc16", dims=20, note="Seurat JackStraw + ScoreJackStraw, future multicore, 16 workers"))
    # Seurat as installed and with its defaults: RunPCA with 50 PCs, future's default way of looking for globals, which
    # converts the scaled matrix to character before the first replicate (see seurat_jackstraw.R).
    S.append(m("seurat_mc16_default_d20", "Rscript --vanilla /bench/seurat_jackstraw.R",
               lambda c: f"--loom {c['loom']} --input_meta {SCALED} --features {HVG} --dims 20 --num_replicate 100 "
               f"--prop_freq 0.01 --score_thresh 1e-05 --workers {CPUS} --globals_method default -o {c['dir']}",
               series="seurat_mc16_default", dims=20,
               note="Seurat JackStraw + ScoreJackStraw, future multicore, 16 workers, RunPCA 50 PCs, future's default globals method",
               probe=True))
    # Seurat with fewer workers (less memory, more time), at the sizes where 16 workers pass the memory limit. Its
    # draws are exported after the run (timed apart, "details_s"), so that agreement.py can replay them.
    for w in (8, 6, 4, 3, 2):
        S.append(m(f"seurat_mc{w}_d20", "Rscript --vanilla /bench/seurat_jackstraw.R",
                   lambda c, w=w: seurat.format(**c) + f" --num_replicate 100 --workers {w} --details {c['dir']}/details.h5 --export_shuffles",
                   series=f"seurat_mc{w}", dims=20, note=f"Seurat JackStraw + ScoreJackStraw, future multicore, {w} workers",
                   probe=True))
    # Seurat with one worker, 3 replicates only: the cost of one replicate (time, memory) at sizes where 100 replicates
    # cannot be run; the notebook extrapolates Seurat's larger sizes from these probes.
    S.append(m("seurat_seq_r3_d20", "Rscript --vanilla /bench/seurat_jackstraw.R",
               lambda c: seurat.format(**c) + " --num_replicate 1 --direct_replicates 2 --workers 1",
               series="seurat_seq", dims=20,
               note="Seurat, one worker, 3 replicates only: JackStraw with 1 replicate, then 2 direct calls of JackRandom "
                    "(probe of the cost per replicate)", probe=True))
    return S


def mem_available_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024**2
    return float("inf")


def read_anon(cid):
    """Anonymous memory of the container plus its shared memory (jackstraw.v8.py holds the matrix in a shared
    mapping that its reader processes fill; `anon` alone would miss it)."""
    try:
        total = 0
        with open(f"/sys/fs/cgroup/system.slice/docker-{cid}.scope/memory.stat") as f:
            for line in f:
                if line.startswith(("anon ", "shmem ")):
                    total += int(line.split()[1])
        return total
    except OSError:
        return None


def srv_mounts():
    """The working tree's scripts over /srv (the image is older than the tree), and this folder as /bench."""
    out = []
    for f in [*REPO.glob("python/*.py"), *REPO.glob("R/*.R")]:
        out += ["-v", f"{f}:/srv/{f.name}:ro"]
    return out + ["-v", f"{HERE}:/bench:ro"]


def run_container(name, cmd, d, image, timeout_s, extra_mounts=()):
    """Runs `cmd` in a container, timed by /usr/bin/time. Returns a record: t (s), m_kb, status, exit_code, note."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "cmd.txt").write_text(cmd + "\n")
    for f in ("time.txt", "output.json"):
        if (d / f).exists():
            os.replace(d / f, d / (f + ".previous"))
    env = ["-e", "HOME=/tmp", "-e", "NUMBA_CACHE_DIR=/tmp/numba", "-e", "MPLCONFIGDIR=/tmp/mpl"]
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env += ["-e", f"{v}={CPUS}"]
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)   # a container of this name is ours (asapjs_*)
    docker = ["docker", "run", "-d", "--name", name, "--cpus", str(CPUS), "--memory", f"{MEM_LIMIT_GB}g",
              "--memory-swap", f"{MEM_LIMIT_GB}g", "--user", f"{os.getuid()}:{os.getgid()}", *env,
              "-v", f"{JS}:{JS}", *srv_mounts(), *extra_mounts, "-w", "/srv", image,
              "/usr/bin/time", "-f", "BENCH_TIME %e %M", "-o", f"{d}/time.txt", "sh", "-c",
              f"{cmd} > {d}/exec.out 2> {d}/exec.err"]
    t0 = time.time()
    cid = subprocess.run(docker, capture_output=True, text=True, check=True).stdout.strip()
    peak_anon, status = 0, None
    while True:
        st = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", cid], capture_output=True, text=True).stdout.split()
        if not st or st[0] != "true":
            break
        a = read_anon(cid)
        if a:
            peak_anon = max(peak_anon, a)
        if time.time() - t0 > timeout_s:
            subprocess.run(["docker", "kill", cid], capture_output=True)
            status = "timeout"
            break
        if mem_available_gb() < HOST_MIN_AVAILABLE_GB:
            subprocess.run(["docker", "kill", cid], capture_output=True)
            status = "stopped_host_memory"
            break
        time.sleep(SAMPLE_S)
    host_wall = time.time() - t0
    insp = subprocess.run(["docker", "inspect", "-f", "{{.State.ExitCode}} {{.State.OOMKilled}}", cid],
                          capture_output=True, text=True).stdout.split()
    exit_code = int(insp[0]) if insp and insp[0].lstrip("-").isdigit() else None
    oom = len(insp) > 1 and insp[1] == "true"
    subprocess.run(["docker", "rm", "-f", cid], capture_output=True)

    elapsed, max_rss_kb = None, None
    if (d / "time.txt").exists():
        for line in (d / "time.txt").read_text().splitlines():
            if line.startswith("BENCH_TIME"):
                _, e, r = line.split()
                elapsed, max_rss_kb = float(e), int(r)
    out = {}
    if (d / "output.json").exists():
        try:
            out = json.loads((d / "output.json").read_text())
        except Exception:
            out = {}
    note = ""
    if status == "timeout":
        note = f"stopped at the {timeout_s / 3600:g} h limit"
    elif status == "stopped_host_memory":
        note = f"stopped: less than {HOST_MIN_AVAILABLE_GB} GB available on the host"
    elif oom:
        status, note = "out_of_memory", f"exceeded the {MEM_LIMIT_GB} GB memory limit (exit {exit_code})"
    elif exit_code == 0 and not out.get("displayed_error"):
        status = "ok"
    else:
        status = "failed"
        err = out.get("displayed_error") or ""
        for f in ("exec.err", "exec.out"):
            if not err and (d / f).exists():
                err = " | ".join((d / f).read_text(errors="replace").strip().splitlines()[-3:])
        note = f"exit {exit_code}: {err[:400]}"
    m_kb = max(max_rss_kb or 0, peak_anon // 1024) or None
    return dict(t=round(elapsed if elapsed is not None else host_wall, 1), m_kb=m_kb, rss_kb=max_rss_kb,
                anon_peak_kb=peak_anon // 1024 if peak_anon else None, host_wall=round(host_wall, 1), status=status,
                exit_code=exit_code, note=note, finished=dt.datetime.now().isoformat(timespec="seconds"), image=image,
                phases=out.get("timings"), pc_pvalues=(out.get("jackstraw") or out).get("pc_pvalues"),
                variance=(out.get("jackstraw") or out).get("variance"),
                n_below_score_thresh=(out.get("jackstraw") or out).get("n_features_below_score_thresh"),
                num_replicate=(out.get("parameters") or out).get("num_replicate"),
                versions={k: out[k] for k in ("seurat_version", "irlba_version", "future_version", "globals_version") if out.get(k)} or None,
                warnings=out.get("warnings"))


def has_dataset(loom, path):
    try:
        with h5py.File(loom, "r", locking=False) as f:
            return path in f
    except OSError:
        return False


def prepare(n, image):
    """Working copy of the fixture with the Seurat-scaled layer of its 2,000 HVG. Returns the Loom path."""
    d = WORK / str(n)
    d.mkdir(parents=True, exist_ok=True)
    loom = d / "project.loom"
    if not loom.exists():
        tmp = d / "project.loom.tmp"
        shutil.copyfile(FIXTURES / f"fx_{n}.loom", tmp)
        tmp.replace(loom)
    sd = d / "scaling"
    if not has_dataset(loom, SCALED) or not (sd / "bench.json").exists():
        print(f"[{dt.datetime.now():%H:%M}] {n} scaling ...", flush=True)
        cmd = (f"Rscript --vanilla scaling.v8.R -f {loom} --input_meta {NORM} --output_meta {SCALED} --method ScaleData "
               f"--features {HVG} -o {sd}")
        rec = run_container(f"asapjs_{n}_scaling", cmd, sd, image, TIMEOUT_S)
        rec.update(method="scaling", nber_cols=n, nber_rows=GENES)
        if rec["status"] != "ok":
            print(f"scaling failed at {n}: {rec['note']}", flush=True)
            sys.exit(1)
        (sd / "bench.json").write_text(json.dumps(rec, indent=1))
        print(f"[{dt.datetime.now():%H:%M}] {n} scaling {rec['status']} t={rec['t']} m_kb={rec['m_kb']}", flush=True)
    return loom


def collect():
    pts = []
    for f in sorted(WORK.glob("*/*/bench.json")):
        try:
            pts.append(json.loads(f.read_text()))
        except Exception:
            pass
    pts.sort(key=lambda p: (p["nber_cols"], p["method"]))
    doc = dict(generated=dt.datetime.now().isoformat(timespec="seconds"), cpus=CPUS, mem_limit_gb=MEM_LIMIT_GB,
               timeout_s=TIMEOUT_S, genes=GENES, features=2000, points=pts)
    for target in (OUT_JSON, HERE / "results" / "jackstraw_bench.json"):
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=1))
        tmp.replace(target)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sizes", nargs="+", type=int)
    ap.add_argument("--only", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--image", default=IMAGE_DEFAULT)
    ap.add_argument("--prepare-only", action="store_true")
    a = ap.parse_args()
    only = {s.strip() for s in a.only.split(",") if s.strip()}
    for n in sorted(a.sizes):
        if shutil.disk_usage(JS).free / 1e9 < MIN_FREE_DISK_GB:
            print(f"stopping: less than {MIN_FREE_DISK_GB} GB free on {JS}", flush=True)
            sys.exit(1)
        loom = prepare(n, a.image)
        if a.prepare_only:
            continue
        for spec in specs():
            if (only and spec["method"] not in only) or (spec["probe"] and spec["method"] not in only):
                continue
            d = WORK / str(n) / spec["method"]
            if (d / "bench.json").exists() and not a.force:
                continue
            base = dict(method=spec["method"], series=spec["series"], dims=spec["dims"], program=spec["program"],
                        nber_cols=n, nber_rows=GENES, spec_note=spec["note"])
            # A series (Seurat) stops at its first size that is not ok: larger sizes are not run
            stopped_at = None
            if spec["series"]:
                for f in WORK.glob(f"*/{spec['method']}/bench.json"):
                    r = json.loads(f.read_text())
                    if r["nber_cols"] < n and r["status"] not in ("ok", "not_run"):
                        stopped_at = min(stopped_at or r["nber_cols"], r["nber_cols"])
            if stopped_at:
                d.mkdir(parents=True, exist_ok=True)
                rec = dict(base, t=None, m_kb=None, status="not_run", note=f"not run: the series stopped at {stopped_at:,} cells",
                           finished=dt.datetime.now().isoformat(timespec="seconds"), image=a.image)
            else:
                print(f"[{dt.datetime.now():%H:%M}] {n} {spec['method']} ...", flush=True)
                ctx = {"n": n, "loom": str(loom), "dir": d}
                rec = dict(base, **run_container(f"asapjs_{n}_{spec['method']}", f"{spec['program']} {spec['build'](ctx)}",
                                                 d, a.image, spec["timeout_s"]))
                print(f"[{dt.datetime.now():%H:%M}] {n} {spec['method']} {rec['status']} t={rec['t']} m_kb={rec['m_kb']} "
                      f"{rec['note'][:200]}", flush=True)
                if rec["status"] == "stopped_host_memory":
                    print("stopping the benchmark: host memory", flush=True)
                    sys.exit(1)   # not recorded: run again later
            (d / "bench.json").write_text(json.dumps(rec, indent=1))
            collect()
    collect()
    print("done", flush=True)


if __name__ == "__main__":
    main()
