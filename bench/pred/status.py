#!/usr/bin/env python3
"""Print the benchmark table from pred_benchmarks.json (or another path given as argument)."""
import json, os, sys
p = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("ASAP_BENCH_DIR", "/data/gardeux/asap_bench"), "pred_benchmarks.json")
d = json.load(open(p))
print(f"{d['generated']}  {d['image']}  cpus={d['cpus']}  genes={d['genes']}  points={len(d['points'])}")
for r in d["points"]:
    t = "" if r.get("t") is None else f"{r['t']:.1f}"
    mem = "" if not r.get("m_kb") else f"{r['m_kb'] / 1048576:.2f}"
    meth = r["method"] + (f" [{r['variant']}]" if r.get("variant") else "")
    print(f"{r['nber_cols']:>8} {r['step']:16s} {meth:22s} {r['status']:8s} t_s={t:>9} peak_GiB={mem:>6}  {r.get('note','')[:110]}")
