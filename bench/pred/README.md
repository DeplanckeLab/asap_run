# Prediction benchmark (asap_web resource predictions)

Wall time and peak RAM of every v8 method on synthetic projects of 5,000 to 1,000,000 cells x 30,000 genes, in
the asap_run image with 16 CPUs. asap_web loads the result (`pred_benchmarks.json`) as points of its prediction
models, so methods have a prediction before real runs exist.

- `make_fixture.py`: one synthetic parsed project Loom (copy of the 11 Dec 2026 scale-test script, plus the three QC
  percentages). `make_all_fixtures.sh N...` builds `fx_<N>.loom` in the current folder.
- `run_bench.py SIZE...`: runs the methods (list and command lines in `specs()`), one container at a time,
  `--cpus 16`, 6 h limit per run. Writes `work/<size>/<step>__<method>/bench.json` and rewrites
  `pred_benchmarks.json` after every run. A recorded run is skipped on restart (`--force` reruns, `--only
  step/method,...` restricts, `--rerun-other-image step/method,...` reruns those methods' records measured with
  another image). Each record keeps the image it was measured with (`image`); the step/method names, `aliases` and
  `match` of the records are refreshed from `specs()` when the JSON is written. The JSON is rebuilt from every
  `work/<size>/<step>__<method>/bench.json`: keep those files when cleaning `work/` (the working copies
  `project.loom` are the large part). A run makes the size's working copy only if it reads it. Data folder: `$ASAP_BENCH_DIR` (default /data/gardeux/asap_bench, regenerable).
- `launch.sh`: builds the image (below), then runs every size in the background, smallest first:
  `nohup bench/pred/launch.sh > $ASAP_BENCH_DIR/logs/bench.log 2>&1 &` (rerun the same line to resume).
- `status.py`: prints the table.
- `bench_scalability.Rmd`: which methods scale, from `pred_benchmarks.json` (`$ASAP_BENCH_DIR`). Renders
  `bench_scalability.html`, the run-time and peak-memory curves per step (`bench_time.png`, `bench_ram.png`, 180 mm,
  colour-blind safe) and `bench_scalability_table.tsv` (per method: prod row, largest size measured, time and RAM
  there, verdict). `Rscript -e 'rmarkdown::render("bench_scalability.Rmd")'` in this folder.

Image: `launch.sh` builds `$BENCH_IMAGE` (local tag only, default `asap_run:bench-v8.13b`) from `git archive
$BENCH_COMMIT` in `$ASAP_BENCH_DIR/src_<commit>`, not from the working tree, and stops if the image's scripts differ
from it. The records of December 2026 come from five images: bench-v8.11 (fa9ee04) for most methods up to 500,000
cells, bench-v8.12 (1ebec5f: filter.v8.py copies on 16 threads) for the filters and 800,000-1,000,000 cells,
bench-v8.13 (a916393, measured as 5e475e0 before a rebase, same pca.v8.py: reads small chunks on 2 threads) for PCA
[Scanpy], bench-v8.13b (2279859) for integration CCA / RPCA / scVI, Find markers and the de.v8.py tests, and
bench-v8.13c (524fd5d) for JackStraw; otherwise these scripts differ only in the Loom locking. When a script
changes, build the new commit and pass its methods in `BENCH_RERUN` (`BENCH_SIZES` picks the sizes and their order).
How asap_web finds the points of a method (lib/pred_benchmarks.rb): by step and method name or `aliases` (e.g.
`seurat_log`, the LogNormalize [Seurat] row of dev and production), or by `match`, conditions on the method's command
(`program`, `filter_mode` / `mode` = the -T option), for methods whose name the harness cannot know (cell filtering is
`qc_plots` on production). FilterRows has no `match`: no production method runs filter.v8.py itself.
Peak RAM: max of GNU time's maximum RSS and the container cgroup's `anon` (sampled every 2 s).
DESeq2, which asap_web closes from 100,000 cells (not flagged large_dataset_ok), is recorded as not run above 99,999
cells. Integration makes a new project and has no size gate in asap_web; from v8.13 `integration.v8.R` runs CCA and
RPCA exactly up to 50,000 cells and on a sketch above (5,000 cells per batch, the other cells projected), so their
points from 100,000 cells are sketch runs (until v8.13 the script refused them above 200,000 cells). Gene enrichment (needs the ASAP Postgres gene sets) and metadata import are not benchmarked.
JackStraw (step from January 2027) runs on the Seurat scaled layer with 50 PCs, the form's default (the PCA's number of
PCs); when the working copy has no scaled layer (scaling recorded in an earlier pass), the harness makes it first with
the scaling command, not timed.
The DE methods (Wilcoxon, the t-tests, Find markers) cache the input layer, chunked by gene, next to the Loom; each
run starts without that cache (moved into its run folder), so its point includes building it, as a first run does
(until 21 Dec 2026 only the approximate t-test did: the t-test points then reused the copy Wilcoxon had built, 3.6 GB
at 1 million cells against 8.2 GB for Wilcoxon). The harness stops when less
than 500 GB are free on the data disk, and replaces the shared working copy with a fresh one if a failed run left it
unreadable (the broken copy is kept as `project.loom.broken_<step>_<method>`).
DESeq2: the fixture has no gene detected in every cell, and pydeseq2 0.5.4 then switches to iterative size factors
(a Powell fit over all cells per iteration) that do not finish even at 5,000 cells. The DESeq2 point therefore runs on
a copy where 10 genes are detected in every cell, as MALAT1 or mitochondrial genes usually are in real data
(median-of-ratios size factors); the fixture as built is measured once at 5,000 cells as the variant
`iterative_size_factors` (1 h limit). Records with a `variant` key are extra measurements, not model points.
