#!/usr/bin/env Rscript
# Seurat's JackStraw + ScoreJackStraw on the scaled layer of a project Loom: the reference that jackstraw.v8.py is
# benchmarked and checked against (bench/jackstraw/run_bench.py, agreement.py).
#
#   Rscript seurat_jackstraw.R --loom project.loom --input_meta /layers/scaled --features /row_attrs/hvg -o out_dir
#           [--dims 20] [--npcs 50] [--num_replicate 100] [--prop_freq 0.01] [--score_thresh 1e-05] [--workers 16]
#           [--details details.h5] [--export_shuffles] [--extra_seed_offsets 0,1000,2000]
#           [--globals_method ordered|default] [--direct_replicates K]
#
# Steps, each timed (output.json, "timings"): read the flagged rows of the layer (forked readers over blocks of cells,
# as pca.v8.R), build a Seurat object holding them as scale.data, RunPCA (npcs, irlba), JackStraw (future multicore
# with --workers > 1, as JackStraw runs its replicates through future_lapply), ScoreJackStraw.
# --globals_method: JackStraw runs its replicates through future_lapply, which first looks for global variables in
# its arguments. With future's default methods ("ordered", then "dfs"), globals 0.19.1 converts every atomic argument
# to character (findGlobals_dfs_atomic: as.character(expr)), so the whole scaled matrix: minutes of one thread before
# the first replicate, growing with the number of cells. "ordered" (the default here: Seurat's best case) sets
# options(future.globals.method = "ordered"), which skips that scan; "default" leaves future as installed.
# --direct_replicates K: after JackStraw, K timed calls of Seurat's JackRandom (one replicate each, seeds 1..K), in
# this process: the cost of one replicate without future ("direct_replicate_s" in output.json).
# --details: HDF5 file with the empirical p-values, the null ("fake") loadings, the PC scores and the PCA loadings.
# --export_shuffles: also the features and permutations Seurat drew in each replicate (JackRandom is seeded with the
# replicate number), so that jackstraw.v8.py can replay the same shuffles.
# --extra_seed_offsets: JackStraw always seeds replicate i with i, so two runs give the same values. For Seurat's own
# run-to-run variation, the body of JackStraw is run again with the seeds offset + i (offset 0 must give JackStraw's
# values; checked by agreement.py).

Sys.setenv(HDF5_USE_FILE_LOCKING = "FALSE")   # read-only here; set before hdf5r loads
suppressPackageStartupMessages({
  library(optparse)
  library(jsonlite)
})

option_list <- list(
  make_option("--loom",            type = "character"),
  make_option("--input_meta",      type = "character"),
  make_option("--features",        type = "character", default = NULL),
  make_option(c("-o", "--output_dir"), type = "character"),
  make_option("--dims",            type = "integer",   default = 20L),
  make_option("--npcs",            type = "integer",   default = 50L),
  make_option("--num_replicate",   type = "integer",   default = 100L),
  make_option("--prop_freq",       type = "double",    default = 0.01),
  make_option("--score_thresh",    type = "double",    default = 1e-5),
  make_option("--workers",         type = "integer",   default = 1L),
  make_option("--details",         type = "character", default = NULL),
  make_option("--export_shuffles", action = "store_true", default = FALSE),
  make_option("--extra_seed_offsets", type = "character", default = NULL),
  make_option("--globals_method",  type = "character", default = "ordered"),
  make_option("--direct_replicates", type = "integer", default = 0L)
)
args <- parse_args(OptionParser(option_list = option_list))
dir.create(args$output_dir, showWarnings = FALSE, recursive = TRUE)
out_json <- file.path(args$output_dir, "output.json")
fail <- function(msg) { writeLines(toJSON(list(displayed_error = msg), auto_unbox = TRUE), out_json); quit(save = "no", status = 1) }

suppressPackageStartupMessages({
  library(hdf5r)
  library(Matrix)
  library(Seurat)
  library(future)
})
options(future.globals.maxSize = Inf)   # the scaled matrix is a global of every replicate
if (args$globals_method != "default") options(future.globals.method = args$globals_method)
timings <- list()
t_start <- proc.time()[["elapsed"]]
tick <- function() proc.time()[["elapsed"]]

## ── Read the flagged rows of the layer (features x cells, double) ─────────────
t0 <- tick()
h5 <- H5File$new(args$loom, mode = "r")
src <- sub("^/", "", args$input_meta)
dims <- h5[[src]]$dims                       # hdf5r order: reversed from h5py
n_genes <- h5[["row_attrs/_StableID"]]$dims
n_cells <- h5[["col_attrs/CellID"]]$dims
cells_dim1 <- dims[1] == n_cells && dims[2] == n_genes   # h5py genes x cells reads as cells x genes here
if (!cells_dim1 && !(dims[1] == n_genes && dims[2] == n_cells)) fail("the layer is not genes x cells")
feat_idx <- if (is.null(args$features)) seq_len(n_genes) else which(as.integer(h5[[sub("^/", "", args$features)]][]) == 1L)
h5$close_all()

READ_BLOCK <- 1024L
starts <- seq.int(1L, n_cells, by = READ_BLOCK)
n_readers <- max(1L, min(16L, length(starts)))
read_group <- function(st) {
  h <- H5File$new(args$loom, mode = "r"); on.exit(h$close_all())
  ds <- h[[src]]
  g1 <- max(feat_idx)
  lapply(st, function(r0) {
    r1 <- min(r0 + READ_BLOCK - 1L, n_cells)
    d <- if (cells_dim1) t(ds[r0:r1, 1:g1, drop = FALSE]) else ds[1:g1, r0:r1, drop = FALSE]
    list(r0 = r0, d = d[feat_idx, , drop = FALSE])                # features x cells of the block
  })
}
X <- matrix(0, nrow = length(feat_idx), ncol = n_cells)
groups <- split(starts, ceiling(seq_along(starts) / 4L))
for (wave in split(groups, ceiling(seq_along(groups) / n_readers))) {
  res <- parallel::mclapply(wave, read_group, mc.cores = n_readers, mc.preschedule = FALSE)
  for (grp in res) {
    if (is.null(grp) || inherits(grp, "try-error")) fail("a reader process stopped")
    for (b in grp) X[, b$r0:(b$r0 + ncol(b$d) - 1L)] <- b$d
  }
  rm(res); invisible(gc(verbose = FALSE))
}
# As RunPCA (and pca.v8.R): features without variance are left out
rng <- matrixStats::rowRanges(X)
keep <- rng[, 2] > rng[, 1]
if (!all(keep)) { X <- X[keep, , drop = FALSE]; feat_idx <- feat_idx[keep] }
rownames(X) <- paste0("f", seq_len(nrow(X)))
colnames(X) <- paste0("c", seq_len(ncol(X)))
timings$read_s <- tick() - t0
message(sprintf("read %d features x %d cells in %.1f s", nrow(X), ncol(X), timings$read_s))

## ── Seurat object with these values as scale.data, RunPCA ─────────────────────
t0 <- tick()
counts <- sparseMatrix(i = integer(0), j = integer(0), x = numeric(0), dims = dim(X), dimnames = dimnames(X))
obj <- CreateSeuratObject(counts = counts)
rm(counts)
LayerData(obj, assay = "RNA", layer = "scale.data") <- X
rm(X); invisible(gc(verbose = FALSE))
timings$object_s <- tick() - t0
t0 <- tick()
npcs <- min(args$npcs, nrow(obj) - 1L, ncol(obj) - 1L)
dims_use <- min(args$dims, npcs)
obj <- RunPCA(obj, features = rownames(obj), npcs = npcs, verbose = FALSE)
timings$pca_s <- tick() - t0
message(sprintf("RunPCA (%d PCs) in %.1f s", npcs, timings$pca_s))

## ── JackStraw + ScoreJackStraw ────────────────────────────────────────────────
if (args$workers > 1L) plan(multicore, workers = args$workers) else plan(sequential)
t0 <- tick()
obj <- suppressWarnings(JackStraw(obj, dims = dims_use, num.replicate = args$num_replicate, prop.freq = args$prop_freq,
                                  verbose = FALSE))
timings$jackstraw_s <- tick() - t0
message(sprintf("JackStraw (%d replicates, %d workers) in %.1f s", args$num_replicate, args$workers, timings$jackstraw_s))
t0 <- tick()
obj <- ScoreJackStraw(obj, dims = 1:dims_use, score.thresh = args$score_thresh)
timings$score_s <- tick() - t0
plan(sequential)

## ── One replicate at a time, without future (cost of a replicate) ─────────────
direct_s <- numeric(0)
if (args$direct_replicates > 0L) {
  loadings_d <- Loadings(obj[["pca"]], projected = FALSE)
  data.use <- GetAssayData(obj, assay = "RNA", layer = "scale.data")[rownames(loadings_d), ]
  cmd <- obj[["RunPCA.RNA"]]
  for (i in seq_len(args$direct_replicates)) {
    t0 <- tick()
    invisible(suppressWarnings(Seurat:::JackRandom(scaled.data = data.use, prop.use = args$prop_freq, r1.use = 1, r2.use = dims_use,
                                                   seed.use = i, rev.pca = cmd$rev.pca, weight.by.var = cmd$weight.by.var, maxit = 1000)))
    direct_s <- c(direct_s, tick() - t0)
    message(sprintf("direct replicate %d in %.1f s", i, direct_s[i]))
  }
  rm(data.use, loadings_d); invisible(gc(verbose = FALSE))
  timings$direct_replicate_s <- mean(direct_s)
}

js <- obj[["pca"]]@jackstraw
emp <- js@empirical.p.values
overall <- js@overall.p.values
pc_p <- as.numeric(overall[, "Score"])

## ── Seurat's JackStraw with other seeds (the body of JackStraw, seeds offset + i) ──
extra <- NULL
if (!is.null(args$extra_seed_offsets)) {
  suppressPackageStartupMessages(library(future.apply))
  offsets <- as.integer(strsplit(args$extra_seed_offsets, ",")[[1]])
  loadings <- Loadings(obj[["pca"]], projected = FALSE)
  data.use <- GetAssayData(obj, assay = "RNA", layer = "scale.data")[rownames(loadings), ]
  cmd <- obj[["RunPCA.RNA"]]
  if (args$workers > 1L) plan(multicore, workers = args$workers)
  extra <- lapply(offsets, function(off) {
    raw <- suppressWarnings(future_lapply(X = off + seq_len(args$num_replicate), FUN = Seurat:::JackRandom, scaled.data = data.use,
                                          prop.use = args$prop_freq, r1.use = 1, r2.use = dims_use, rev.pca = cmd$rev.pca,
                                          weight.by.var = cmd$weight.by.var, maxit = 1000))
    fake.vals <- as.matrix(sapply(seq_len(dims_use), function(x) as.numeric(unlist(lapply(raw, function(m) m[, x])))))
    e <- as.matrix(sapply(seq_len(dims_use), function(x) unlist(lapply(abs(loadings[, x]), Seurat:::EmpiricalP, nullval = abs(fake.vals[, x])))))
    colnames(e) <- paste0("PC", seq_len(ncol(e)))
    jso <- new("JackStrawData", empirical.p.values = e, fake.reduction.scores = fake.vals, empirical.p.values.full = matrix())
    jso <- ScoreJackStraw(jso, dims = 1:dims_use, score.thresh = args$score_thresh)
    list(offset = off, pc_pvalues = as.numeric(jso@overall.p.values[, "Score"]),
         n_sig = as.integer(colSums(e <= args$score_thresh)), emp = e)
  })
  plan(sequential)
}

## ── Details for the agreement checks ──────────────────────────────────────────
if (!is.null(args$details)) {
  t0 <- tick()
  scaled <- LayerData(obj, assay = "RNA", layer = "scale.data")
  d <- H5File$new(args$details, mode = "w")
  if (!is.null(extra)) {
    d[["extra_offsets"]] <- sapply(extra, function(e) e$offset)
    d[["extra_pc_pvalues"]] <- do.call(rbind, lapply(extra, function(e) e$pc_pvalues))     # sets x dims
    d[["extra_n_sig"]] <- do.call(rbind, lapply(extra, function(e) e$n_sig))
    if (0L %in% sapply(extra, function(e) e$offset))
      d[["extra_offset0_emp_identical"]] <- as.integer(identical(unname(extra[[which(sapply(extra, function(e) e$offset) == 0L)]]$emp), unname(emp)))
  }
  d[["empirical_p"]] <- emp                                         # features x dims
  d[["fake"]] <- js@fake.reduction.scores                           # (replicates x shuffled features) x dims
  d[["pc_pvalues"]] <- pc_p
  d[["loadings"]] <- Loadings(obj[["pca"]])[, 1:dims_use, drop = FALSE]
  d[["feature_rows"]] <- as.integer(feat_idx - 1L)                  # 0-based rows of the Loom
  d[["stdev"]] <- Stdev(obj[["pca"]])
  if (args$export_shuffles) {
    # What JackRandom draws in replicate i: set.seed(i); sample() of the features; MatrixRowShuffle(), which orders
    # each feature's cells by fresh uniforms: shuffled row j = row j[order(u_j)].
    n <- ncol(scaled); G <- nrow(scaled)
    s <- length(sample(x = rownames(scaled), size = G * args$prop_freq)); if (s < 3) s <- 3L
    genes <- matrix(0L, args$num_replicate, s)
    perms <- array(0L, dim = c(args$num_replicate, s, n))
    for (i in seq_len(args$num_replicate)) {
      set.seed(i)
      rand.genes <- sample(x = rownames(scaled), size = G * args$prop_freq)
      if (length(rand.genes) < 3) rand.genes <- sample(x = rownames(scaled), size = 3)
      u <- matrix(runif(n * s), nrow = n, ncol = s)
      p <- apply(u, 2, order)                                        # n x s
      genes[i, ] <- match(rand.genes, rownames(scaled)) - 1L
      perms[i, , ] <- t(p) - 1L
      if (i <= 2L) {   # same shuffled rows as Seurat's own code with this seed
        set.seed(i)
        rg <- sample(x = rownames(scaled), size = G * args$prop_freq)
        if (length(rg) < 3) rg <- sample(x = rownames(scaled), size = 3)
        ref <- Seurat:::MatrixRowShuffle(x = as.matrix(scaled[rg, ]))
        mine <- t(sapply(seq_len(s), function(j) scaled[rand.genes[j], p[, j]]))
        stopifnot(identical(rg, rand.genes), identical(unname(ref), unname(mine)))
      }
    }
    d$create_dataset("shuffle_features", robj = genes, gzip_level = 2L)
    d$create_dataset("shuffle_permutations", robj = perms, dtype = h5types$H5T_STD_I32LE, gzip_level = 2L)
  }
  d$close_all()
  timings$details_s <- tick() - t0   # not part of JackStraw: left out of the benchmark's run time
}

timings$total_s <- tick() - t_start
writeLines(toJSON(list(
  tool = "Seurat", seurat_version = as.character(packageVersion("Seurat")), irlba_version = as.character(packageVersion("irlba")),
  n_cells = ncol(obj), n_features = nrow(obj), npcs = npcs, dims = dims_use, num_replicate = args$num_replicate,
  prop_freq = args$prop_freq, score_thresh = args$score_thresh, workers = args$workers,
  globals_method = args$globals_method, future_version = as.character(packageVersion("future")),
  globals_version = as.character(packageVersion("globals")), direct_replicates_s = as.list(round(direct_s, 2)),
  pc_pvalues = pc_p, n_features_below_score_thresh = as.integer(colSums(emp[, 1:dims_use, drop = FALSE] <= args$score_thresh)),
  timings = lapply(timings, function(v) round(v, 2))
), auto_unbox = TRUE, digits = NA), out_json)
