#!/bin/bash
# Agreement of jackstraw.v8.py with Seurat's JackStraw, on the same scaled matrix and features:
#   pbmc3k    10x PBMC 3k processed with the code of Seurat's tutorial (positive control: its JackStraw is published)
#   fx_<N>    synthetic fixtures of bench/pred (working copies of run_bench.py; default 5000 and 10000 cells)
# For each: Seurat's JackStraw (16 workers) with its draws exported and two more runs with other seeds, then
# agreement.py (replay of Seurat's draws, and 5 runs of jackstraw.v8.py with its own draws).
# Also the unit tests, exactness_check.py and, with single_<N>, single_precision_check.py on the fixture of N cells.
# Results are copied to results/ next to this script.
# replay_<N>: agreement.py on the Seurat run that run_bench.py made at N cells with its draws exported (seurat_mc<W>_d20).
# capacity:   capacity_check.py, jackstraw.v8.py on the matrix of the 1,000,000-cell fixture repeated over the cells.
#   bench/jackstraw/run_agreement.sh [pbmc3k] [fx_5000] [fx_10000] [tests] [single_1000000] [replay_100000] [capacity]
#   (default: pbmc3k fx_5000 fx_10000 tests single_1000000)
set -eu
JS=${ASAP_JS_DIR:-/data/gardeux/asap_bench/jackstraw}
IMAGE=${BENCH_IMAGE:-asap_run:bench-v8.13}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
RES=$HERE/results
mkdir -p "$RES" "$JS/agreement" "$JS/logs"
[ $# -eq 0 ] && set -- pbmc3k fx_5000 fx_10000 tests single_1000000

run() {   # run NAME command...: one container at a time, 16 CPUs, the working tree's scripts mounted
  local name=$1; shift
  docker rm -f "asapjs_$name" > /dev/null 2>&1 || true
  docker run --rm --name "asapjs_$name" --cpus 16 --memory 100g --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -e OMP_NUM_THREADS=16 -e OPENBLAS_NUM_THREADS=16 -v "$REPO/python:/srv_js:ro" -v "$HERE:/bench:ro" -v "$JS:$JS" \
    -w /srv "$IMAGE" "$@"
}

compare() {   # compare LABEL LOOM SCALED_LAYER HVG_FLAGS
  local label=$1 loom=$2 layer=$3 hvg=$4 d=$JS/agreement/$1
  mkdir -p "$d"
  run "agree_seurat_$label" Rscript --vanilla /bench/seurat_jackstraw.R --loom "$loom" --input_meta "$layer" --features "$hvg" \
    --dims 20 --num_replicate 100 --workers 16 -o "$d" --details "$d/details.h5" --export_shuffles \
    --extra_seed_offsets 0,1000,2000 > "$JS/logs/agree_seurat_$label.log" 2>&1
  run "agree_$label" python3 /bench/agreement.py --loom "$loom" --input_meta "$layer" --features "$hvg" --seurat_dir "$d" \
    --label "$label" -o "$d/agreement.json" --script /srv_js/jackstraw.v8.py --workers 16 > "$JS/logs/agree_$label.log" 2>&1
  cp "$d/agreement.json" "$RES/agreement_$label.json"
  echo "$label done: $(tail -n 22 "$JS/logs/agree_$label.log" | head -n 1)"
}

for what in "$@"; do
  case $what in
    pbmc3k)
      dl=$JS/pbmc3k_download   # the download sits alone in this folder; it is only read (Read10X), never run
      if [ ! -f "$dl/filtered_gene_bc_matrices/hg19/matrix.mtx" ]; then
        mkdir -p "$dl"
        curl -sS -L -o "$dl/pbmc3k_filtered_gene_bc_matrices.tar.gz" \
          https://cf.10xgenomics.com/samples/cell/pbmc3k/pbmc3k_filtered_gene_bc_matrices.tar.gz
        tar -xzf "$dl/pbmc3k_filtered_gene_bc_matrices.tar.gz" -C "$dl"
      fi
      if [ ! -f "$JS/pbmc3k/tutorial.json" ]; then   # the tutorial's own JackStraw (sequential, about 6 minutes)
        run pbmc_tutorial Rscript --vanilla /bench/pbmc3k_tutorial.R "$dl/filtered_gene_bc_matrices/hg19" "$JS/pbmc3k" \
          > "$JS/logs/pbmc_tutorial.log" 2>&1
      fi
      [ -f "$JS/pbmc3k/pbmc3k.loom" ] || run pbmc_loom python3 -I /bench/build_pbmc_loom.py "$JS/pbmc3k/pbmc3k_seurat.h5" "$JS/pbmc3k/pbmc3k.loom"
      cp "$JS/pbmc3k/tutorial.json" "$RES/pbmc3k_tutorial.json"
      compare pbmc3k "$JS/pbmc3k/pbmc3k.loom" /layers/_scale_1_seurat /row_attrs/_hvg_1_vst ;;
    fx_*)
      compare "$what" "$JS/work/${what#fx_}/project.loom" /layers/_scale_js_seurat /row_attrs/_hvg_1_vst ;;
    replay_*)   # Seurat's run of run_bench.py with fewer workers (seurat_mc<W>_d20, draws exported) replayed
      n=${what#replay_}
      d=$(ls -d "$JS/work/$n"/seurat_mc*_d20 | while read -r x; do [ -f "$x/details.h5" ] && echo "$x"; done | head -n 1)
      [ -n "$d" ] || { echo "no Seurat run with exported draws at $n cells"; exit 1; }
      run "agree_replay_$n" python3 /bench/agreement.py --loom "$JS/work/$n/project.loom" --input_meta /layers/_scale_js_seurat \
        --features /row_attrs/_hvg_1_vst --seurat_dir "$d" --label "fx_$n" -o "$JS/agreement/replay_fx_$n.json" \
        --script /srv_js/jackstraw.v8.py --workers 16 > "$JS/logs/agree_replay_$n.log" 2>&1
      cp "$JS/agreement/replay_fx_$n.json" "$RES/replay_fx_$n.json" ;;
    single_*)   # jackstraw.v8.py with the matrix held in single precision (its path above 48 GiB), against double
      n=${what#single_}
      run "single_$n" python3 /bench/single_precision_check.py --loom "$JS/work/$n/project.loom" --input_meta /layers/_scale_js_seurat \
        --features /row_attrs/_hvg_1_vst -o "$JS/agreement/single_precision_$n.json" --script /srv_js/jackstraw.v8.py --workers 16 \
        > "$JS/logs/single_$n.log" 2>&1
      cp "$JS/agreement/single_precision_$n.json" "$RES/single_precision.json" ;;
    capacity)   # the computation at 3 and 6 million cells (double, then single precision), without the reading
      run capacity python3 /bench/capacity_check.py --loom "$JS/work/1000000/project.loom" --input_meta /layers/_scale_js_seurat \
        --features /row_attrs/_hvg_1_vst -o "$JS/agreement/capacity.json" --script /srv_js/jackstraw.v8.py --workers 16 \
        > "$JS/logs/capacity.log" 2>&1
      cp "$JS/agreement/capacity.json" "$RES/capacity.json" ;;
    tests)
      run unit_tests sh -c "cd /srv_js && python3 -m unittest tests.test_jackstraw_exact -v" > "$RES/unit_tests.txt" 2>&1 || true
      tail -n 3 "$RES/unit_tests.txt"
      run exactness python3 /bench/exactness_check.py "$JS/agreement/exactness.json" --python_dir /srv_js > "$JS/logs/exactness.log" 2>&1
      cp "$JS/agreement/exactness.json" "$RES/exactness.json" ;;
    *) echo "unknown target $what"; exit 1 ;;
  esac
done
