#!/bin/bash
# Builds the benchmark fixtures (one Loom per size) in the current folder, smallest first. 12 workers, BLAS single-threaded.
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
HERE=$(cd "$(dirname "$0")" && pwd)
for n in "$@"; do
  [ -s "fx_${n}.loom" ] && { echo "fx_${n}.loom exists"; continue; }
  echo "== $n $(date -Is)"
  python3 "$HERE/make_fixture.py" "fx_${n}.loom.tmp" "$n" 30000 12 && mv "fx_${n}.loom.tmp" "fx_${n}.loom"
done
echo "done $(date -Is)"
