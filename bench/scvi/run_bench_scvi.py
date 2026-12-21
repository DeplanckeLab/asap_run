#!/usr/bin/env python3
"""Wall time and peak RAM of integration_scvi.v8.py alone, on inputs built from the benchmark fixtures.

usage: run_bench_scvi.py SIZE [SIZE ...] [--image asap_run:scvi-test] [--tag default] [--force] [-- EXTRA SCRIPT ARGS]

As bench/pred/run_bench.py run_one: one `docker run --cpus 16` container at a time (named asapscvi_<size>_<tag>),
OMP/OpenBLAS/MKL threads 16, GNU time "%e %M", the container cgroup's `anon` sampled every 2 s, 6 h limit. The working
tree's integration_scvi.v8.py is mounted over /srv and started with the image's python3 (it re-executes itself in
/opt/scvi_env, as integration.v8.R will call it). Builds the inputs (make_inputs.py) when missing. Stops its own
container, and the run, if the host's MemAvailable falls below 250 GB.
Results: <BENCH>/runs/<size>_<tag>/bench.json, all records in <BENCH>/scvi_benchmarks.json.
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

BENCH = Path(os.environ.get("ASAP_SCVI_BENCH_DIR", "/data/gardeux/asap_bench/scvi"))
FIXTURES = Path("/data/gardeux/asap_bench/fixtures")
HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parents[1] / "python" / "integration_scvi.v8.py"
CPUS = 16
TIMEOUT_S = 6 * 3600
SAMPLE_S = 2
MIN_AVAIL_GB = 250


def mem_available_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024 ** 2
    return float("inf")


def read_anon(cid):
    try:
        with open(f"/sys/fs/cgroup/system.slice/docker-{cid}.scope/memory.stat") as f:
            for line in f:
                if line.startswith("anon "):
                    return int(line.split()[1])
    except OSError:
        return None
    return None


def ensure_inputs(n):
    d = BENCH / "inputs" / str(n)
    if not (d / "scvi_input.h5ad").exists():
        subprocess.run([sys.executable, str(HERE / "make_inputs.py"), str(FIXTURES / f"fx_{n}.loom"), str(d),
                        "--workers", "8"], check=True)
    return d


def run_one(n, image, tag, extra):
    inp = ensure_inputs(n)
    d = BENCH / "runs" / f"{n}_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    for stale in ("output.json", "scvi_latent.h5", "time.txt"):
        if (d / stale).exists():
            (d / stale).unlink()
    cmd = (f"python3 /srv/integration_scvi.v8.py --input {inp}/scvi_input.h5ad --batch {inp}/scvi_batch.txt "
           f"--output {d}/scvi_latent.h5 -o {d} --threads {CPUS} {' '.join(extra)}").strip()
    (d / "cmd.txt").write_text(cmd + "\n")
    env = ["-e", "HOME=/tmp"]
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env += ["-e", f"{v}={CPUS}"]
    name = f"asapscvi_{n}_{tag}"
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    docker = ["docker", "run", "-d", "--name", name, "--cpus", str(CPUS), "--user", f"{os.getuid()}:{os.getgid()}",
              *env, "-v", f"{BENCH}:{BENCH}", "-v", f"{SCRIPT}:/srv/integration_scvi.v8.py:ro", "-w", "/srv", image,
              "/usr/bin/time", "-f", "BENCH_TIME %e %M", "-o", f"{d}/time.txt", "sh", "-c",
              f"{cmd} > {d}/exec.out 2> {d}/exec.err"]
    t0 = time.time()
    cid = subprocess.run(docker, capture_output=True, text=True, check=True).stdout.strip()
    peak_anon, status, min_avail = 0, None, mem_available_gb()
    while True:
        st = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", cid], capture_output=True,
                            text=True).stdout.split()
        if not st or st[0] != "true":
            break
        a = read_anon(cid)
        if a:
            peak_anon = max(peak_anon, a)
        avail = mem_available_gb()
        min_avail = min(min_avail, avail)
        if avail < MIN_AVAIL_GB:
            subprocess.run(["docker", "kill", cid], capture_output=True)
            status = "stopped_low_host_memory"
            break
        if time.time() - t0 > TIMEOUT_S:
            subprocess.run(["docker", "kill", cid], capture_output=True)
            status = "timeout"
            break
        time.sleep(SAMPLE_S)
    host_wall = time.time() - t0
    st = subprocess.run(["docker", "inspect", "-f", "{{.State.ExitCode}}", cid], capture_output=True, text=True).stdout.strip()
    exit_code = int(st) if st.lstrip("-").isdigit() else None
    subprocess.run(["docker", "rm", "-f", cid], capture_output=True)
    elapsed = rss_kb = None
    if (d / "time.txt").exists():
        for line in (d / "time.txt").read_text().splitlines():
            if line.startswith("BENCH_TIME"):
                _, e, r = line.split()
                elapsed, rss_kb = float(e), int(r)
    out = {}
    if (d / "output.json").exists():
        try:
            out = json.loads((d / "output.json").read_text())
        except ValueError:
            pass
    if status is None:
        status = "ok" if exit_code == 0 and not out.get("displayed_error") else "failed"
    m_kb = max(rss_kb or 0, peak_anon // 1024) or None
    rec = dict(n_cells=n, tag=tag, extra=extra, image=image, cmd=cmd, status=status, exit_code=exit_code,
               t=round(elapsed if elapsed is not None else host_wall, 1), host_wall=round(host_wall, 1),
               m_kb=m_kb, rss_kb=rss_kb, anon_peak_kb=peak_anon // 1024 if peak_anon else None,
               min_host_mem_available_gb=round(min_avail), output=out,
               finished=dt.datetime.now().isoformat(timespec="seconds"))
    if status != "ok" and (d / "exec.err").exists():
        rec["error_tail"] = (d / "exec.err").read_text(errors="replace").strip().splitlines()[-5:]
    (d / "bench.json").write_text(json.dumps(rec, indent=1))
    return rec


def collect():
    recs = []
    for f in sorted((BENCH / "runs").glob("*/bench.json")):
        try:
            recs.append(json.loads(f.read_text()))
        except ValueError:
            pass
    recs.sort(key=lambda r: (r["tag"], r["n_cells"]))
    tmp = BENCH / "scvi_benchmarks.json.tmp"
    tmp.write_text(json.dumps({"generated": dt.datetime.now().isoformat(timespec="seconds"), "cpus": CPUS,
                               "records": recs}, indent=1))
    tmp.replace(BENCH / "scvi_benchmarks.json")


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("sizes", nargs="+", type=int)
    ap.add_argument("--image", default="asap_run:scvi-test")
    ap.add_argument("--tag", default="default")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    for n in a.sizes:
        f = BENCH / "runs" / f"{n}_{a.tag}" / "bench.json"
        if f.exists() and not a.force:
            continue
        if mem_available_gb() < MIN_AVAIL_GB:
            print(f"stopping: host MemAvailable {mem_available_gb():.0f} GB < {MIN_AVAIL_GB}", flush=True)
            break
        print(f"[{dt.datetime.now():%H:%M}] {n} {a.tag} ...", flush=True)
        rec = run_one(n, a.image, a.tag, extra)
        o = rec["output"]
        gb = (rec["m_kb"] or 0) / 1024 ** 2
        print(f"[{dt.datetime.now():%H:%M}] {n} {a.tag} {rec['status']} t={rec['t']} s m={gb:.2f} GB "
              f"epochs={o.get('epochs')}/{o.get('max_epochs')} {o.get('displayed_error', '')}", flush=True)
        collect()
        if rec["status"] == "stopped_low_host_memory":
            break
    collect()
    print("done", flush=True)


if __name__ == "__main__":
    main()
