#!/usr/bin/env Rscript
# hvg.R — Highly Variable Gene selection on scRNA-seq data from a LOOM file using Seurat v5.
#
# Reads a LOOM file, identifies HVGs, writes a 0/1 flag per gene into /row_attrs/,
# and writes output.json.
#
# The per-gene statistics of Seurat's FindVariableFeatures (vst: VST.dgCMatrix; disp/mvp: CalcDispersion with
# FastExpMean / FastLogVMR) are summed over blocks of cells read from the Loom, in parallel forked workers, so the
# matrix is never held in memory; the selection steps are Seurat's code applied to these statistics.
#
# Required packages: hdf5r, Seurat (>= 5.0), jsonlite, Matrix, matrixStats, optparse

## ── Phase 0: HELP (no library needed, runs instantly) ────────────────────────

local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE) # loom_lock.R first: it turns the HDF5 lock off before hdf5r loads
  source(file.path(if (length(f)) dirname(sub("^--file=", "", f[1])) else "/srv", "loom_lock.R")) })

HELP_TEXT <- "
HVG Script — Seurat v5 backend

Reads a LOOM file, runs Seurat v5 FindVariableFeatures, writes a 0/1 flag
per gene into /row_attrs/ of the input LOOM file, and writes output.json.

Options:
  -f / --file        Input LOOM file.                                       [required]
  --input_meta       Path to the count/normalized matrix inside the LOOM.   [required]
                       Examples: /matrix   /layers/normalized_ln
  --output_meta      Path in /row_attrs/ where the 0/1 HVG flag is stored.  [required]
                       Example: /row_attrs/highly_variable
  --method           HVG method: vst | mvp | disp                           [required]
  -o / --output_dir  Output folder for output.json. [optional, default: stdout]
  --assay            Seurat assay name.              [default: RNA]

  -- FindVariableFeatures parameters (defaults match Seurat v5) -------------------
  --n_top_genes      Number of top variable genes to select.     [default: 2000]
  --loess_span       Span for loess smoothing (vst only).        [default: 0.3]
  --clip_max         After standardization, values above this
                       are clipped (vst only): a number, Inf (no
                       clipping) or auto = sqrt(number of cells),
                       Seurat's default.                         [default: auto]
  --mean_cutoff      Min and max mean expression cutoffs for
                       mvp/disp, as 'min,max' (e.g. '0.1,8').   [default: 0.1,8]
  --dispersion_cutoff  Min and max dispersion cutoffs for
                       mvp/disp, as 'min,max' (e.g. '1,Inf').   [default: 1,Inf]
  --num_bin          Number of bins for mvp.                     [default: 20]

  vst uses --loess_span and --clip_max (Seurat v5 FindVariableFeatures span / clip; the former script passed them as
  loess.span / clip.max, which Seurat ignored, so it always used span 0.3 and clip auto). As with Seurat v5 on an
  Assay5, mvp uses 20 bins whatever --num_bin says, and disp does not use --mean_cutoff / --dispersion_cutoff.
  The matrix is read in blocks of cells: memory does not grow with the number of cells.

  --help             Show this message and exit.

Output JSON hvg block:
  tool          str  — always 'Seurat'
  tool_version  str  — installed Seurat version
  method        str  — HVG method used
  n_top_genes   int  — number of genes requested
  n_hvg_found   int  — number of HVGs actually selected

Output JSON metadata entry:
  name          str  — LOOM-internal path of the HVG flag (= --output_meta)
  on            str  — always 'GENE'
  type          str  — always 'DISCRETE'
  nber_rows     int  — number of genes
  nber_cols     int  — always 1
  dataset_size  int  — on-disk compressed size in bytes
  imported      int  — always 0

Mandatory parameters: -f/--file, --input_meta, --output_meta, --method
"

argv <- commandArgs(trailingOnly = TRUE)
if (length(argv) == 0 || "--help" %in% argv || "-h" %in% argv) { cat(HELP_TEXT); quit(save = "no", status = 0) }

## ── Phase 1: minimal imports ──────────────────────────────────────────────────

suppressPackageStartupMessages({
  library(optparse)
  library(jsonlite)
})

ErrorJSON <- function(message, output_path = NULL) {
  payload  <- list(displayed_error = message)
  json_str <- toJSON(payload, auto_unbox = TRUE)
  if (!is.null(output_path)) writeLines(json_str, con = output_path) else cat(json_str, "\n")
  quit(save = "no", status = 1)
}

## Constants
LOOM_GZIP_LEVEL  <- 2L
OUTPUT_JSON_NAME <- "output.json"
READ_BLOCK_CELLS <- 1024L   # cells per block read from the Loom (whole 1024-cell chunks)
GROUP_BLOCKS     <- 16L     # blocks per parallel task; tasks are merged in a fixed order (same result for any core count)
MAX_WORKERS      <- 16L     # forked reader processes (about 0.5 GB each for 30,000 genes)

CELL_ID_PATH <- "col_attrs/CellID"
GENE_ID_PATH <- "row_attrs/_StableID"

## CLI
option_list <- list(
  make_option(c("-f", "--file"),       type = "character", default = NULL,    help = "Input LOOM file. [required]"),
  make_option(c("-o", "--output_dir"), type = "character", default = NULL,    help = "Output folder. [optional, default: stdout]"),
  make_option("--input_meta",          type = "character", default = NULL,    help = "Path to the count/normalized matrix. [required]"),
  make_option("--output_meta",         type = "character", default = NULL,    help = "Path in /row_attrs/ for the 0/1 HVG flag (e.g. /row_attrs/highly_variable). [required]"),
  make_option("--method",              type = "character", default = NULL,    help = "HVG method: vst | mvp | disp. [required]"),
  make_option("--assay",               type = "character", default = "RNA",   help = "Seurat assay name. [default: RNA]"),
  make_option("--n_top_genes",         type = "integer",   default = 2000L,   help = "[FindVariableFeatures] Top variable genes. [default: 2000]"),
  make_option("--loess_span",          type = "double",    default = 0.3,     help = "[FindVariableFeatures/vst] Loess span. [default: 0.3]"),
  make_option("--clip_max",            type = "character", default = "auto",  help = "[FindVariableFeatures/vst] Clip max: a number, Inf, or auto = sqrt(n cells). [default: auto]"),
  make_option("--mean_cutoff",         type = "character", default = "0.1,8", help = "[FindVariableFeatures/mvp|disp] Mean cutoff 'min,max'. [default: 0.1,8]"),
  make_option("--dispersion_cutoff",   type = "character", default = "1,Inf", help = "[FindVariableFeatures/mvp|disp] Dispersion cutoff 'min,max'. [default: 1,Inf]"),
  make_option("--num_bin",             type = "integer",   default = 20L,     help = "[FindVariableFeatures/mvp] Number of bins. [default: 20]")
)

parser <- OptionParser(option_list = option_list, add_help_option = FALSE)
args   <- parse_args(parser)

if (is.null(args$file))        ErrorJSON("Missing required argument -f.")
if (is.null(args$input_meta))  ErrorJSON("Missing required argument --input_meta.")
if (is.null(args$output_meta)) ErrorJSON("Missing required argument --output_meta.")
if (is.null(args$method))      ErrorJSON("Missing required argument --method.")

valid_methods <- c("vst", "mvp", "disp")
if (!args$method %in% valid_methods) ErrorJSON(paste0("Unknown method '", args$method, "'. Valid: ", paste(valid_methods, collapse = ", "), "."))
if (!startsWith(args$output_meta, "/row_attrs/")) ErrorJSON(paste0("--output_meta must be under /row_attrs/ (e.g. /row_attrs/highly_variable), got: '", args$output_meta, "'."))

input_path <- normalizePath(args$file, mustWork = FALSE)
if (!file.exists(input_path)) ErrorJSON(paste0("Input LOOM file not found: ", args$file))

# Parse cutoff pairs
parse_cutoff <- function(s, name) {
  parts <- trimws(strsplit(s, ",")[[1]])
  if (length(parts) != 2) ErrorJSON(paste0("--", name, " must be 'min,max', got: '", s, "'."))
  as.numeric(parts)
}
mean_cutoff        <- parse_cutoff(args$mean_cutoff,       "mean_cutoff")
dispersion_cutoff  <- parse_cutoff(args$dispersion_cutoff, "dispersion_cutoff")

out_dir          <- if (!is.null(args$output_dir)) normalizePath(args$output_dir, mustWork = FALSE) else NULL
if (!is.null(out_dir)) dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
output_json_path <- if (!is.null(out_dir)) file.path(out_dir, OUTPUT_JSON_NAME) else NULL
plot_dir         <- if (!is.null(out_dir)) out_dir else dirname(input_path)
plot_png_path    <- file.path(plot_dir, "plot.hvg.png")
plot_json_path   <- file.path(plot_dir, "plot.hvg.json")

## ── Phase 2: heavy imports ────────────────────────────────────────────────────
# Seurat (and its thread pools) is not loaded: the readers below are forked processes.

suppressPackageStartupMessages({
  library(hdf5r)
  library(Matrix)
})

seurat_version <- tryCatch(as.character(packageVersion("Seurat")), error = function(e) "0.0.0")
if (numeric_version(seurat_version) < numeric_version("5.0.0")) ErrorJSON(paste0("Seurat v5 required (found v", seurat_version, ")."))

## ── LOOM helpers ──────────────────────────────────────────────────────────────

write_1d_integer <- function(h5, path, vec) {
  # Write a 1D integer vector (0/1 HVG flags).
  parts <- Filter(nzchar, strsplit(path, "/")[[1]])
  if (length(parts) > 1) {
    grp <- paste(parts[-length(parts)], collapse = "/")
    if (!h5$exists(grp)) h5$create_group(grp)
  }
  if (h5$exists(path)) {
    pg <- if (length(parts) > 1) h5[[paste(parts[-length(parts)], collapse = "/")]] else h5
    pg$link_delete(parts[length(parts)])
  }
  n  <- length(vec)
  ds <- h5$create_dataset(name = path, dtype = h5types$H5T_NATIVE_INT32, dims = n,
                           chunk_dims = min(n, 1024L), gzip_level = LOOM_GZIP_LEVEL)
  ds[1:n] <- as.integer(vec)
  invisible(ds$get_storage_size())
}

## ── Shared warnings + retry helper ───────────────────────────────────────────

warn_env <- new.env(parent = emptyenv())
warn_env$w <- character(0)

open_loom_with_retry <- function(path, mode, max_wait = 14400L, fail = ErrorJSON) {
  # Waits for the lock (loom_lock.R: a read waits while another job writes, a write takes the exclusive lock), then
  # opens the file without the HDF5 lock. Returns list(h5 = H5File, wait_time = seconds waited).
  waited <- loom_lock(path, mode, max_wait, fail)
  h5 <- tryCatch(H5File$new(path, mode = mode), error = function(e) e)
  if (inherits(h5, "error")) fail(paste0("Could not open '", path, "' in mode '", mode, "': ", conditionMessage(h5)))
  list(h5 = h5, wait_time = waited)
}

capture_warnings <- function(expr) {
  withCallingHandlers(expr, warning = function(w) {
    warn_env$w <- c(warn_env$w, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
}

## ── Result skeleton ───────────────────────────────────────────────────────────

result <- list(
  parameters = list(),
  hvg        = list(tool = "Seurat", tool_version = seurat_version,
                    method = args$method, n_top_genes = args$n_top_genes, n_hvg_found = -1L),
  metadata   = list(),
  plots      = list(),
  wait_time  = 0L
)

## ── Read the LOOM layout ──────────────────────────────────────────────────────

ret   <- open_loom_with_retry(input_path, mode = "r")
h5_in <- ret$h5
result$wait_time <- result$wait_time + ret$wait_time

src_path <- sub("^/", "", args$input_meta)
if (!h5_in$exists(src_path)) ErrorJSON(paste0("Source path '", args$input_meta, "' not found in LOOM file."))

dims    <- h5_in[[src_path]]$dims          # hdf5r order (reversed from h5py)
ra_len  <- h5_in[[GENE_ID_PATH]]$dims
ca_len  <- h5_in[[CELL_ID_PATH]]$dims
# Loom layout (h5py genes x cells) reads as cells x genes in hdf5r
cells_dim1 <- length(dims) == 2 && dims[1] == ca_len && dims[2] == ra_len
if (!cells_dim1 && !(length(dims) == 2 && dims[1] == ra_len && dims[2] == ca_len))
  ErrorJSON(paste0("Source path '", args$input_meta, "' is not a genes x cells matrix (", paste(dims, collapse = " x "), ")."))
n_genes <- as.integer(ra_len)
n_cells <- as.integer(ca_len)
gene_ids <- as.character(h5_in[[GENE_ID_PATH]][])
h5_in$close_all()

# Represent Inf as the string "Inf" so JSON doesn't serialize it as null
inf_to_str <- function(v) ifelse(is.infinite(v) & v > 0, "Inf", ifelse(is.infinite(v) & v < 0, "-Inf", v))

# vst clip: "auto" (or empty) = NULL, Seurat's default sqrt(number of cells); otherwise a number (Inf = no clipping)
clip_max <- if (is.null(args$clip_max) || trimws(args$clip_max) %in% c("", "auto")) NULL else suppressWarnings(as.numeric(args$clip_max))
if (args$method == "vst") {
  if (!is.null(clip_max) && (is.na(clip_max) || clip_max <= 0))
    ErrorJSON(paste0("--clip_max must be a positive number, Inf or auto, got: '", args$clip_max, "'."))
  if (is.na(args$loess_span) || args$loess_span <= 0)
    ErrorJSON(paste0("--loess_span must be a positive number, got: ", args$loess_span, "."))
}
clip_eff <- if (is.null(clip_max)) sqrt(n_cells) else clip_max   # VST.dgCMatrix: clip %||% sqrt(ncol(data))

result$parameters <- list(
  loom_path        = input_path,
  input_loom_path  = args$input_meta,
  output_loom_path = args$output_meta,
  method           = args$method,
  n_top_genes      = args$n_top_genes,
  loess_span       = if (args$method == "vst")             args$loess_span              else NULL,
  clip_max         = if (args$method == "vst")             inf_to_str(clip_eff)         else NULL,
  mean_cutoff      = if (args$method %in% c("mvp","disp")) mean_cutoff                  else NULL,
  dispersion_cutoff= if (args$method %in% c("mvp","disp")) inf_to_str(dispersion_cutoff) else NULL,
  num_bin          = if (args$method == "mvp")             args$num_bin                 else NULL
)

## ── Per-gene statistics streamed over cell blocks ────────────────────────────

n_threads <- suppressWarnings(as.integer(Sys.getenv("OMP_NUM_THREADS", "")))
if (is.na(n_threads) || n_threads < 1L) n_threads <- parallel::detectCores()
block_starts <- seq.int(1L, n_cells, by = READ_BLOCK_CELLS)
block_groups <- split(block_starts, ceiling(seq_along(block_starts) / GROUP_BLOCKS))
n_workers    <- max(1L, min(MAX_WORKERS, n_threads, length(block_groups)))

# One block of cells as a cells x genes dgCMatrix (columns = genes), plus the per-gene maximum when asked.
read_block <- function(ds, r0, r1, want_max) {
  slab <- if (cells_dim1) ds[r0:r1, , drop = FALSE] else t(ds[, r0:r1, drop = FALSE])
  list(sp = methods::as(slab, "CsparseMatrix"), max = if (want_max) matrixStats::colMaxs(slab) else NULL)
}

# Sum, mean and sum of squared deviations (M2) of f(x) per gene in one block; with mu/sd: the sum of
# min(vmax, (x - mu) / sd)^2 over the non-zero values (SparseRowVarStd), 0 for genes with sd 0.
block_stats <- function(b, transform = NULL, mu = NULL, sd = NULL, vmax = NULL) {
  sp  <- b$sp
  nb  <- as.numeric(nrow(sp))   # double: a$n * b$n in merge_stats overflows integers beyond ~46,000 cells
  nnz <- diff(sp@p)
  neg <- length(sp@x) > 0L && min(sp@x) < 0   # before the transform: negative input values (see stop_if_negative)
  if (!is.null(transform)) sp@x <- transform(sp@x)
  if (!is.null(mu)) {
    z <- pmin(vmax, (sp@x - rep.int(mu, nnz)) / rep.int(sd, nnz))
    z[rep.int(sd == 0, nnz)] <- 0
    sp@x <- z * z
    return(list(n = nb, Z = Matrix::colSums(sp)))
  }
  s <- Matrix::colSums(sp)
  m <- s / nb
  d <- sp@x - rep.int(m, nnz)
  sp@x <- d * d
  list(n = nb, S = s, mean = m, M2 = Matrix::colSums(sp) + (nb - nnz) * m^2, nnz = nnz, max = b$max, neg = neg)
}

# Pairwise merge (Chan et al.) of block statistics.
merge_stats <- function(a, b) {
  if (is.null(a)) return(b)
  n <- a$n + b$n
  if (!is.null(b$Z)) return(list(n = n, Z = a$Z + b$Z))
  delta <- b$mean - a$mean
  list(n = n, S = a$S + b$S, mean = a$mean + delta * (b$n / n),
       M2 = a$M2 + b$M2 + delta^2 * (a$n * b$n / n), nnz = a$nnz + b$nnz,
       max = if (!is.null(a$max)) pmax(a$max, b$max) else NULL, neg = isTRUE(a$neg) || isTRUE(b$neg))
}

# vst fits log10(variance) on log10(mean), disp / mvp take expm1 of the values: on a matrix with negative values
# (SCTransform residuals, a scaled matrix) log10 gives NaN for the negative means, loess drops those genes and its fit no
# longer lines up with the genes ("NaNs produced", "number of items to replace is not a multiple of replacement length").
stop_if_negative <- function(st) {
  if (isTRUE(st$neg)) ErrorJSON(paste0(args$input_meta, " has negative values: it looks like SCTransform residuals or a scaled ",
    "matrix. HVG methods need counts or log-normalized values: choose the raw counts or a LogNormalize output as input. ",
    "After SCTransform, skip this step: SCTransform has already chosen its variable genes, and PCA on its layer uses only them."))
}

stream_stats <- function(want_max = FALSE, ...) {
  task <- function(starts) tryCatch({
    h5 <- open_loom_with_retry(input_path, mode = "r", fail = stop)$h5   # another process may hold a write lock
    on.exit(h5$close_all())
    ds <- h5[[src_path]]
    acc <- NULL
    for (r0 in starts) acc <- merge_stats(acc, block_stats(read_block(ds, r0, min(r0 + READ_BLOCK_CELLS - 1L, n_cells), want_max), ...))
    acc
  }, error = function(e) structure(list(message = conditionMessage(e)), class = "block_error"))
  res <- parallel::mclapply(block_groups, task, mc.cores = n_workers, mc.preschedule = TRUE)
  for (r in res) {
    if (is.null(r) || inherits(r, "try-error"))
      ErrorJSON(paste0("Reading ", args$input_meta, " failed: a reader process stopped (out of memory?)."))
    if (inherits(r, "block_error")) ErrorJSON(paste0("Reading ", args$input_meta, " failed: ", r$message))
  }
  Reduce(merge_stats, res, NULL)
}

## ── FindVariableFeatures (Seurat v5, Assay5) from the statistics ─────────────

# vst: VST.dgCMatrix with span = --loess_span and clip = --clip_max (FindVariableFeatures.StdAssay's span / clip).
find_vst <- function() {
  st <- stream_stats(want_max = TRUE)
  stop_if_negative(st)
  hvf.info <- data.frame(mean = st$S / n_cells, variance = st$M2 / (n_cells - 1))
  hvf.info$variance.expected <- 0
  not.const <- hvf.info$variance > 0
  fit <- loess(formula = log10(x = variance) ~ log10(x = mean), data = hvf.info[not.const, , drop = TRUE], span = args$loess_span)
  hvf.info$variance.expected[not.const] <- 10^fit$fitted
  mu   <- hvf.info$mean
  sd   <- sqrt(x = hvf.info$variance.expected)
  vmax <- clip_eff
  # Without a clipped value, sum((x - mu) / sd)^2 / (n - 1) is variance / variance.expected: no second read
  if (any(sd > 0 & (st$max - mu) / sd > vmax)) {
    z <- stream_stats(mu = mu, sd = sd, vmax = vmax)
    vs <- (z$Z + (n_cells - st$nnz) * (mu / sd)^2) / (n_cells - 1)
  } else {
    vs <- hvf.info$variance / hvf.info$variance.expected
  }
  vs[sd == 0] <- 0
  hvf.info$variance.standardized <- vs
  hvf.info$variable <- FALSE
  hvf.info$rank <- NA
  vf <- head(x = order(hvf.info$variance.standardized, decreasing = TRUE), n = args$n_top_genes)
  hvf.info$variable[vf] <- TRUE
  hvf.info$rank[vf] <- seq_along(along.with = vf)
  rownames(hvf.info) <- gene_ids
  hvf.info
}

# CalcDispersion with FastExpMean / FastLogVMR: mean and variance of expm1(data).
calc_dispersion <- function(num.bin) {
  st <- stream_stats(transform = expm1)
  stop_if_negative(st)
  rm <- st$S / n_cells
  feature.mean       <- log1p(rm)
  feature.dispersion <- log(x = (st$M2 / (n_cells - 1)) / rm)
  names(x = feature.mean) <- names(x = feature.dispersion) <- gene_ids
  feature.dispersion[is.na(x = feature.dispersion)] <- 0
  feature.mean[is.na(x = feature.mean)] <- 0
  data.x.bin <- cut(x = feature.mean, breaks = num.bin, include.lowest = TRUE)
  names(x = data.x.bin) <- names(x = feature.mean)
  mean.y <- tapply(X = feature.dispersion, INDEX = data.x.bin, FUN = mean)
  sd.y   <- tapply(X = feature.dispersion, INDEX = data.x.bin, FUN = sd)
  feature.dispersion.scaled <- (feature.dispersion - mean.y[as.numeric(x = data.x.bin)])/sd.y[as.numeric(x = data.x.bin)]
  names(x = feature.dispersion.scaled) <- names(x = feature.mean)
  hvf.info <- data.frame(feature.mean, feature.dispersion, feature.dispersion.scaled)
  rownames(x = hvf.info) <- gene_ids
  colnames(x = hvf.info) <- paste0("mvp.", c("mean", "dispersion", "dispersion.scaled"))
  hvf.info
}

# disp: DISP (top genes by dispersion; CalcDispersion gets --num_bin, the cutoffs are not used).
find_disp <- function() {
  hvf.info <- calc_dispersion(num.bin = args$num_bin)
  hvf.info$variable <- FALSE
  hvf.info$rank <- NA
  vf <- head(x = order(hvf.info$mvp.dispersion, decreasing = TRUE), n = args$n_top_genes)
  hvf.info$variable[vf] <- TRUE
  hvf.info$rank[vf] <- seq_along(along.with = vf)
  hvf.info
}

# mvp: MVP (calls DISP without num.bin, so 20 bins; genes within the mean and scaled-dispersion cutoffs, ranked by
# dispersion). FindVariableFeatures.StdAssay then names the rows in assay order.
find_mvp <- function() {
  hvf.info <- calc_dispersion(num.bin = 20)
  hvf.info$variable <- FALSE
  hvf.info$rank <- NA
  hvf.info <- hvf.info[order(hvf.info$mvp.dispersion, decreasing = TRUE), , drop = FALSE]
  means.use <- (hvf.info[, 1] > mean_cutoff[1]) & (hvf.info[, 1] < mean_cutoff[2])
  dispersions.use <- (hvf.info[, 3] > dispersion_cutoff[1]) & (hvf.info[, 3] < dispersion_cutoff[2])
  hvf.info[which(x = means.use & dispersions.use), "variable"] <- TRUE
  rank.rows <- rownames(x = hvf.info)[which(x = means.use & dispersions.use)]
  selected.indices <- which(rownames(x = hvf.info) %in% rank.rows)
  hvf.info$rank[selected.indices] <- seq_along(selected.indices)
  hvf.info <- hvf.info[order(as.numeric(row.names(hvf.info))), ]
  rownames(hvf.info) <- gene_ids
  hvf.info
}

hvf_full <- capture_warnings(switch(args$method, vst = find_vst(), disp = find_disp(), mvp = find_mvp()))

# VariableFeatures(nfeatures = n_top_genes): ranked genes, best first
ranked    <- !is.na(hvf_full$rank)
hvg_names <- head(rownames(hvf_full)[ranked][order(hvf_full$rank[ranked])], args$n_top_genes)
hvg_flags   <- as.integer(gene_ids %in% hvg_names)
n_hvg_found <- sum(hvg_flags)

result$hvg$n_hvg_found <- as.integer(n_hvg_found)

## ── Write HVG flags into the LOOM ────────────────────────────────────────────

ret     <- open_loom_with_retry(input_path, mode = "a")
h5_loom <- ret$h5
result$wait_time <- result$wait_time + ret$wait_time

out_path_h5 <- sub("^/", "", args$output_meta)
if (h5_loom$exists(out_path_h5)) {
  warn_env$w <- c(warn_env$w, paste0("Path '", args$output_meta, "' already exists and will be overwritten."))
}
size_hvg <- write_1d_integer(h5_loom, out_path_h5, hvg_flags)
h5_loom$close_all()

## ── Metadata + JSON ──────────────────────────────────────────────────────────

result$metadata <- list(list(
  name         = args$output_meta,
  on           = "GENE",
  type         = "DISCRETE",
  nber_rows    = as.integer(n_genes),
  nber_cols    = 1L,
  dataset_size = as.integer(size_hvg),
  imported     = 0L
))

if (length(warn_env$w) > 0) result$warnings <- as.list(warn_env$w)

## ── Generate plots ───────────────────────────────────────────────────────────

tryCatch({
  suppressPackageStartupMessages({
    library(ggplot2)
    library(plotly)
  })
  # Per-gene statistics as HVFInfo returns them (without the variable / rank columns)
  hvf      <- hvf_full[, setdiff(colnames(hvf_full), c("variable", "rank")), drop = FALSE]
  hvf$gene <- rownames(hvf)
  hvf$hvg  <- hvf$gene %in% hvg_names

  # Determine axes based on method — detect column names dynamically since
  # Seurat v5 StdAssay may prefix them (e.g. vst.variance.standardized, mvp.dispersion.scaled)
  hvf$x_val <- hvf[[names(hvf)[grepl("^mean$|[.]mean$", names(hvf))][1]]]
  x_label   <- "Mean expression"
  if (args$method == "vst") {
    y_col   <- names(hvf)[grepl("standardized", names(hvf))][1]
    y_label <- "Standardized variance"
  } else {
    y_col   <- names(hvf)[grepl("normalized|scaled", names(hvf))][1]
    y_label <- "Normalized dispersion"
  }
  if (is.na(y_col)) stop(paste0("Cannot find y-axis column in HVFInfo. Available: ", paste(names(hvf), collapse = ", ")))
  hvf$y_val <- hvf[[y_col]]

  # Build ggplot
  p <- ggplot(hvf, aes(x = x_val, y = y_val, text = gene)) +
    geom_point(data = hvf[!hvf$hvg, ], color = "#CCCCCC", size = 0.4, alpha = 0.6) +
    geom_point(data = hvf[ hvf$hvg, ], color = "#E87C3E", size = 0.8, alpha = 0.9) +
    labs(title   = paste0("Highly Variable Genes — ", args$method,
                          " (", n_hvg_found, "/", n_genes, " selected)"),
         x = x_label, y = y_label) +
    theme_bw(base_size = 11) +
    theme(panel.grid.minor = element_blank())

  # Save PNG. Rscript --vanilla skips the site profile, so the default bitmap type is Xlib, which needs an X display
  # ("unable to start device PNG"): use cairo.
  options(bitmapType = "cairo")
  ggsave(plot_png_path, plot = p, width = 8, height = 6, dpi = 150)

  # Save plotly JSON — plotly:::to_JSON is plotly's own serializer and correctly
  # handles all internal plotly classes (plotly_eval etc.) that jsonlite cannot.
  pl       <- ggplotly(p, tooltip = "text")
  fig_json <- plotly:::to_JSON(plotly::plotly_build(pl)$x)
  writeLines(fig_json, plot_json_path)

  result$plots <- list(
    list(path = plot_png_path,  type = "png"),
    list(path = plot_json_path, type = "plotly_json")
  )
}, error = function(e) {
  warn_env$w <- c(warn_env$w, paste0("Plot generation failed: ", conditionMessage(e)))
})

## ── Emit output.json ─────────────────────────────────────────────────────────

if (length(warn_env$w) > 0) result$warnings <- as.list(warn_env$w)

json_str <- toJSON(result, auto_unbox = TRUE, null = "null", na = "null", pretty = FALSE, digits = 7)
if (!is.null(output_json_path)) writeLines(json_str, con = output_json_path) else cat(json_str, "\n")
