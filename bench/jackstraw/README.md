# JackStraw benchmark

`python/jackstraw.v8.py` against Seurat's `JackStraw` + `ScoreJackStraw`: same result, run time and peak memory from
5,000 to 1,000,000 cells. Results and figures: `jackstraw_bench.Rmd` (rendered `jackstraw_bench.html`).

## Files

| File | Role |
|---|---|
| `run_all.sh` | Runs everything below in order, one container at a time. |
| `run_bench.py` | Benchmark harness: working copy of a fixture, scaled layer (ASAP's `scaling.v8.R`), then each method in a container (`--cpus 16 --memory 100g`), timed by `/usr/bin/time`. Writes `results/jackstraw_bench.json`. |
| `seurat_jackstraw.R` | Seurat's RunPCA, JackStraw and ScoreJackStraw on the scaled layer of a Loom (`future` multicore). Can export Seurat's draws, rerun with other seeds, and time single replicates. |
| `agreement.py` | Compares the two on one Loom: replay of Seurat's draws, then independent runs. |
| `run_agreement.sh` | Agreement on PBMC 3k and on the fixtures of 5,000 and 10,000 cells, replays at 100,000 and 200,000 cells, unit tests, exactness, single-precision and capacity checks. |
| `pbmc3k_tutorial.R`, `build_pbmc_loom.py` | Seurat's PBMC 3k tutorial up to `ScoreJackStraw` (positive control), and its scaled data as a project Loom. |
| `exactness_check.py` | `jackstraw.v8.py` against a naive JackStraw (full SVD per replicate) on random matrices. |
| `single_precision_check.py` | `jackstraw.v8.py` with the matrix held in single precision (its path above 48 GiB) against double precision. |
| `capacity_check.py` | `jackstraw.v8.py` on the matrix of the 1,000,000-cell fixture repeated over the cells (3 and 6 million cells): the computation only, in double then single precision. |
| `results/` | What the notebook reads. `pbmc3k_tutorial_published.tsv` holds the p-values printed in the tutorial's figure. |

## Running

```bash
nohup bench/jackstraw/run_all.sh > /data/gardeux/asap_bench/jackstraw/logs/run_all.log 2>&1 &
cd bench/jackstraw && Rscript -e 'rmarkdown::render("jackstraw_bench.Rmd")'   # host R: the image has no pandoc
```

- Data and working copies go to `/data/gardeux/asap_bench/jackstraw/` (`ASAP_JS_DIR`); the fixtures of `bench/pred`
  (`/data/gardeux/asap_bench/fixtures/fx_<N>.loom`) are only read.
- Image `asap_run:bench-v8.13`, with the working tree's `python/*.py` and `R/*.R` mounted over `/srv`.
- Containers are named `asapjs_*`. A run is stopped at 6 h, at 100 GB (the container's limit), or when the host has
  less than 250 GB of available memory.
- A run already recorded (`work/<size>/<method>/bench.json`) is skipped; `run_bench.py SIZE --only METHOD --force`
  repeats it.

## Seurat runs

- `seurat_mc16_d20`: Seurat's best case, 16 workers, `RunPCA` with 20 PCs, `options(future.globals.method =
  "ordered")`. The series stops at its first size above the limits; larger sizes are recorded as `not_run`.
- `seurat_mc16_default_d20`: Seurat with its defaults (`RunPCA` with 50 PCs, future as installed). With future
  1.70.0 and globals 0.19.1, `future_lapply` converts the whole scaled matrix to character before the first
  replicate (`globals:::findGlobals_dfs_atomic`); the option above skips that.
- `seurat_seq_r3_d20`: probes with one worker (JackStraw with 1 replicate, then 2 timed calls of `JackRandom`).
  The notebook extrapolates Seurat's larger sizes from them.
- `seurat_mc8_d20` (100,000 cells) and `seurat_mc6_d20` (200,000 cells): full Seurat runs of 100 replicates with
  fewer workers, at sizes where 16 workers exceed 100 GB, draws exported. `run_agreement.sh replay_100000
  replay_200000` replays their draws with `jackstraw.v8.py`.

## Unit tests

```bash
docker run --rm -v $PWD/python:/w:ro -w /w asap_run:bench-v8.13 python3 -m unittest tests.test_jackstraw_exact -v
```
