#!/bin/bash
# Everything jackstraw_bench.Rmd reads, in order and one container at a time (16 CPUs each; the server is shared):
#   1. the benchmark: jackstraw.v8.py (20 and 50 PCs) and Seurat's best case (16 workers) at every size; Seurat stops
#      at its first size above 100 GB or 6 h
#   2. Seurat with its defaults (RunPCA with 50 PCs, future's default options) at the sizes of step 1 it can run
#   3. the agreement checks (PBMC 3k tutorial, fixtures of 5,000 and 10,000 cells), unit tests, exactness check,
#      single-precision check, capacity check (the 1,000,000-cell matrix repeated to 3 and 6 million cells)
#   4. the Seurat probes (one worker, 3 replicates) the notebook extrapolates Seurat's larger sizes from
#   5. Seurat with fewer workers where 16 exceed 100 GB (8 at 100,000 cells, 6 at 200,000), and the replay of its
#      draws by jackstraw.v8.py
# Runs already recorded are skipped (run_bench.py --force repeats them).
#   nohup bench/jackstraw/run_all.sh > /data/gardeux/asap_bench/jackstraw/logs/run_all.log 2>&1 &
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
SIZES="5000 10000 100000 200000 500000 800000 1000000"
python3 -u "$HERE/run_bench.py" $SIZES || exit 1
python3 -u "$HERE/run_bench.py" 5000 10000 100000 --only seurat_mc16_default_d20
"$HERE/run_agreement.sh" pbmc3k fx_5000 fx_10000 tests single_1000000 capacity || echo "agreement checks failed"
python3 -u "$HERE/run_bench.py" $SIZES --only seurat_seq_r3_d20
python3 -u "$HERE/run_bench.py" 100000 --only seurat_mc8_d20 && "$HERE/run_agreement.sh" replay_100000
python3 -u "$HERE/run_bench.py" 200000 --only seurat_mc6_d20 && "$HERE/run_agreement.sh" replay_200000
