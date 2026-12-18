#!/usr/bin/env Rscript
# normalize.R — Normalize scRNA-seq data from a LOOM file using Seurat v5.
#
# Reads a LOOM file (from parse.py), applies the selected Seurat v5 normalization
# method, appends the normalized layer directly into the input LOOM, and writes output.json.
# The matrix is never held whole: per-cell methods run on blocks of cells, per-gene ones on blocks of genes (all cells),
# calling the same Seurat functions on each block, so the values equal a whole-matrix run.
#
# Required packages: hdf5r, Seurat (>= 5.0), jsonlite, Matrix, optparse

## ── Phase 0: HELP (no library needed, runs instantly) ────────────────────────

local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE) # loom_lock.R first: it turns the HDF5 lock off before hdf5r loads
  source(file.path(if (length(f)) dirname(sub("^--file=", "", f[1])) else "/srv", "loom_lock.R")) })

HELP_TEXT <- "
Normalization Script — Seurat v5 backend

Reads a LOOM file (from parse.py), applies Seurat v5 normalization, appends the
normalized layer directly into the input LOOM file, and writes output.json.

Options:
  -f / --file        Input LOOM file (from parse.py).                       [required]
  --input_meta       Path to the matrix to normalize inside the LOOM file.  [required]
                       Examples: /matrix   /layers/spliced   /layers/toto
  --output_meta      Path where the normalized matrix will be appended in   [required]
                     the LOOM file. Must be under /layers/.
                       Examples: /layers/normalized   /layers/normalized_1_toto
  --method           Normalization method: LogNormalize | CLR | RC | SCTransform
                                                                             [required]
  -o / --output_dir  Output folder for output.json. [optional, default: input dir]
  --assay            Seurat assay name.             [default: RNA]

  -- NormalizeData parameters (defaults match Seurat v5 NormalizeData) ---------------
  --scale_factor     Scale factor applied before log1p.           [default: 10000]
  --margin           For CLR: 1 = across features, 2 = across cells. [default: 1]

  -- SCTransform parameters (defaults match Seurat v5 SCTransform) --------------------
  --vst_flavor              VST flavour: v1 | v2.                        [default: v2]
  --vars_to_regress         Comma-separated variables to regress
                              (e.g. 'percent.mt,nCount_RNA').            [default: NULL]
  --n_cells                 Cells the NB model is fitted on (Seurat
                              ncells). Not given: all cells below
                              100,000 cells, 5,000 (Seurat's default)
                              from 100,000 on.                          [default: NULL]
  --variable_features_n     Top variable features to select.             [default: 3000]
  --variable_features_rv_th Residual-variance threshold for variable
                              feature selection.                          [default: 1.3]
  --residual_features       Comma-separated genes to compute residuals
                              for (NULL = all variable genes).            [default: NULL]
  --do_correct_umi          Correct UMI counts before modelling.         [default: TRUE]
  --do_scale                Scale Pearson residuals.                      [default: FALSE]
  --do_center               Center Pearson residuals.                     [default: TRUE]
  --conserve_memory         Reduce memory usage (slower).                 [default: FALSE]
  --return_only_var_genes   Return residuals only for variable genes.    [default: TRUE]
  --new_assay_name          Name for the new SCT assay.                  [default: SCT]
  --seed_use                Random seed.                                  [default: 1448145]

  --help             Show this message and exit.

Output JSON normalization block:
  is_log_transformed  bool — whether log was applied
  log_type            str  — e.g. 'ln (natural log, log1p)' or 'ln (natural log) — inside CLR'
  log_base            always null for Seurat (natural log only)

Output JSON metadata entry (mirrors parse_v8.py Metadata dataclass):
  name            str  — LOOM-internal path of the normalized layer (= --output_meta)
  on              str  — always 'EXPRESSION_MATRIX'
  type            str  — always 'NUMERIC'
  dataset_size    int  — on-disk compressed size in bytes
  is_count_table  int  — 1 if all values are integers, 0 otherwise
  imported        int  — always 0 (generated, not imported from source)

Mandatory parameters: -f/--file, --input_meta, --output_meta, --method
"

argv <- commandArgs(trailingOnly = TRUE)
if (length(argv) == 0 || "--help" %in% argv || "-h" %in% argv) { cat(HELP_TEXT); quit(save = "no", status = 0) }

## ── Phase 1: minimal imports for argument parsing and error handling ──────────

suppressPackageStartupMessages({
  library(optparse)
  library(jsonlite)
})

## Error handling (same pattern as parse_v8.py / normalize.py)
cleanup_env <- new.env(parent = emptyenv())
cleanup_env$files <- character(0)   # scratch files removed on exit, also on error
# an unexpected R error (not reported through ErrorJSON) also removes them; errors in forked workers stay try-errors
options(error = function() { unlink(cleanup_env$files); quit(save = "no", status = 1) })
ErrorJSON <- function(message, output_path = NULL) {
  payload  <- list(displayed_error = message)
  json_str <- toJSON(payload, auto_unbox = TRUE)
  if (!is.null(output_path)) writeLines(json_str, con = output_path) else cat(json_str, "\n")
  unlink(cleanup_env$files)
  quit(save = "no", status = 1)
}

## Constants (matching parse_v8 / normalize.py conventions)
LOOM_CHUNK_GENES <- 64L
LOOM_CHUNK_CELLS <- 64L
LOOM_GZIP_LEVEL  <- 2L
LOOM_DTYPE       <- "float64"  # on-disk precision: "float32" or "float64"
OUTPUT_JSON_NAME <- "output.json"
BLOCK_BYTES      <- 256 * 1024^2  # target size of one dense double block: the matrix is read and written block by block
SCT_SUBSAMPLE_MIN_CELLS <- 100000L  # SCTransform without --n_cells: model fitted on all cells below this many cells, on SCT_SUBSAMPLE_CELLS from it on
SCT_SUBSAMPLE_CELLS     <- 5000L    # Seurat's default ncells
SCT_STREAM_MIN_CELLS <- 100000L   # SCTransform options the block-wise path lacks (v1, residual features, conserve.memory, non-count input) run in memory below this many cells only
MAX_WORKERS      <- 16L           # forked workers computing blocks in parallel
WORKER_MEM_BYTES <- 24 * 1024^3   # RAM for the dense blocks of one batch of workers (about 5 block copies per worker)

CELL_ID_PATH <- "col_attrs/CellID"
GENE_ID_PATH <- "row_attrs/_StableID"

## CLI option list
option_list <- list(
  # Core I/O — -f, --input_meta, --output_meta, --method are mandatory (validated below)
  make_option(c("-f", "--file"),            type = "character", default = NULL, help = "Input LOOM file (from parse.py). [required]"),
  make_option(c("-o", "--output_dir"),          type = "character", default = NULL, help = "Output folder. [optional, default: input dir]"),
  make_option("--input_meta",               type = "character", default = NULL, help = "Path to normalize inside the LOOM (e.g. /matrix or /layers/toto). [required]"),
  make_option("--output_meta",              type = "character", default = NULL, help = "Path for normalized output inside the LOOM (must be under /layers/). [required]"),
  make_option("--method",                   type = "character", default = NULL, help = "Normalization method: LogNormalize | CLR | RC | SCTransform. [required]"),
  make_option("--assay",                    type = "character", default = "RNA", help = "Seurat assay name. [default: RNA]"),

  # ── NormalizeData parameters (defaults match Seurat v5 NormalizeData) ─────────────────
  make_option("--scale_factor",             type = "double",    default = 10000,     help = "[NormalizeData] Scale factor. [default: 10000]"),
  make_option("--margin",                   type = "integer",   default = 1L,        help = "[NormalizeData/CLR] 1 = across features, 2 = across cells. [default: 1]"),

  # ── SCTransform parameters (defaults match Seurat v5 SCTransform) ────────────────────
  make_option("--vst_flavor",               type = "character", default = "v2",      help = "[SCTransform] VST flavour: v1 | v2. [default: v2]"),
  make_option("--vars_to_regress",          type = "character", default = NULL,      help = "[SCTransform] Comma-separated /col_attrs/ LOOM paths to regress out. [default: NULL]"),
  make_option("--n_cells",                  type = "integer",   default = NULL,      help = "[SCTransform] Cells the NB model is fitted on (Seurat ncells). Not given: all cells below 100,000 cells, 5,000 (Seurat's default) from 100,000 on. [default: NULL]"),
  make_option("--variable_features_n",      type = "integer",   default = 3000L,     help = "[SCTransform] Top variable features to select. [default: 3000]"),
  make_option("--variable_features_rv_th",  type = "double",    default = 1.3,       help = "[SCTransform] Residual-variance threshold for variable feature selection. [default: 1.3]"),
  make_option("--residual_features",        type = "character", default = NULL,      help = "[SCTransform] /row_attrs/ LOOM path with 0/1 flags (NULL = all variable). [default: NULL]"),
  make_option("--do_correct_umi",           type = "logical",   default = TRUE,      help = "[SCTransform] Correct UMI counts before modelling. [default: TRUE]"),
  make_option("--do_scale",                 type = "logical",   default = FALSE,     help = "[SCTransform] Scale Pearson residuals. [default: FALSE]"),
  make_option("--do_center",                type = "logical",   default = TRUE,      help = "[SCTransform] Center Pearson residuals. [default: TRUE]"),
  make_option("--conserve_memory",          type = "logical",   default = FALSE,     help = "[SCTransform] Reduce memory usage (slower). [default: FALSE]"),
  make_option("--return_only_var_genes",    type = "logical",   default = TRUE,      help = "[SCTransform] Return residuals only for variable genes. [default: TRUE]"),
  make_option("--new_assay_name",           type = "character", default = "SCT",     help = "[SCTransform] Name for the new SCT assay. [default: SCT]"),
  make_option("--seed_use",                 type = "integer",   default = 1448145L,  help = "[SCTransform] Random seed. [default: 1448145]")
)

parser <- OptionParser(option_list = option_list, add_help_option = FALSE, description = "Normalize a scRNA-seq LOOM file using Seurat v5.")
args   <- parse_args(parser)

## Validate mandatory arguments
if (is.null(args$file))        ErrorJSON("Missing required argument -f (input LOOM file).")
if (is.null(args$input_meta))  ErrorJSON("Missing required argument --input_meta (LOOM-internal path, e.g. /matrix or /layers/toto).")
if (is.null(args$output_meta)) ErrorJSON("Missing required argument --output_meta (LOOM-internal output path, e.g. /layers/normalized_1_toto).")
if (is.null(args$method))      ErrorJSON("Missing required argument --method.")

valid_methods <- c("LogNormalize", "CLR", "RC", "SCTransform")
if (!args$method %in% valid_methods) ErrorJSON(paste0("Unknown method '", args$method, "'. Valid: ", paste(valid_methods, collapse = ", "), "."))
if (!startsWith(args$output_meta, "/layers/")) ErrorJSON(paste0("--output_meta must be a path under /layers/ (e.g. /layers/normalized_1_toto), got: '", args$output_meta, "'."))

input_path <- normalizePath(args$file, mustWork = FALSE)
if (!file.exists(input_path)) ErrorJSON(paste0("Input LOOM file not found: ", args$file))

out_dir          <- if (!is.null(args$output_dir)) normalizePath(args$output_dir, mustWork = FALSE) else dirname(input_path)
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
output_json_path <- file.path(out_dir, OUTPUT_JSON_NAME)

## ── Phase 2: heavy imports (only reached when arguments are valid) ────────────

suppressPackageStartupMessages({
  library(hdf5r)
  library(Matrix)
  library(Seurat)
})

## Validate Seurat version
seurat_version <- tryCatch(as.character(packageVersion("Seurat")), error = function(e) "0.0.0")
if (numeric_version(seurat_version) < numeric_version("5.0.0")) ErrorJSON(paste0("Seurat v5 required (found v", seurat_version, "). Update with: install.packages('Seurat')"))

## ── LOOM helpers (need hdf5r) ─────────────────────────────────────────────────

# Block I/O. hdf5r reverses dims: a Python/loompy (genes x cells) dataset reads as (cells x genes) ("cells_first").
# Blocks are whole input chunks along the read axis and whole output chunks along the written axis, so every chunk is
# decompressed once per pass and written once.
lcm_int <- function(a, b) { x <- a; y <- b; while (y > 0) { r <- x %% y; x <- y; y <- r }; a %/% x * b }

chunk_len <- function(ds, k) {
  # Chunk length along hdf5r axis k; LOOM_CHUNK_CELLS for contiguous storage
  cd <- tryCatch(ds$chunk_dims, error = function(e) NA)
  if (length(cd) < k || is.na(cd[k])) LOOM_CHUNK_CELLS else as.integer(cd[k])
}

block_unit <- function(in_chunk, out_chunk) {
  # Smallest block aligned to both the input and the output chunks (input chunks only, when that gets too large)
  u <- lcm_int(in_chunk, out_chunk)
  if (u > 8192L) max(in_chunk, out_chunk) else u
}

block_ranges <- function(n, unit, width) {
  # [from, to] rows (1-based) covering 1..n: multiples of unit, each about BLOCK_BYTES as doubles across `width`
  step <- unit * max(1, floor(BLOCK_BYTES / (8 * max(1, width) * unit)))
  s    <- seq(1, n, by = step)
  cbind(s, pmin(s + step - 1, n))
}

open_input_matrix <- function(h5, path, n_genes_ids, n_cells_ids) {
  # Orientation as before: hdf5r dims (n_cells, n_genes) is the Python/loompy layout, anything else is read as R-written
  ds <- h5[[path]]
  d  <- ds$dims
  if (length(d) != 2) ErrorJSON(paste0("Source path '", args$input_meta, "' is not a 2-D matrix."))
  cells_first <- !is.na(n_genes_ids) && !is.na(n_cells_ids) && d[1] == n_cells_ids && d[2] == n_genes_ids
  n_genes <- if (cells_first) d[2] else d[1]
  n_cells <- if (cells_first) d[1] else d[2]
  if (n_genes != n_genes_ids || n_cells != n_cells_ids) ErrorJSON(paste0("Source path '", args$input_meta, "' has dimensions ", d[1], " x ", d[2], ", which do not match the ", n_genes_ids, " genes and ", n_cells_ids, " cells of the LOOM file."))
  k_cells <- if (cells_first) 1L else 2L
  list(ds = ds, cells_first = cells_first, n_genes = as.integer(n_genes), n_cells = as.integer(n_cells),
       cell_unit = block_unit(chunk_len(ds, k_cells), LOOM_CHUNK_CELLS),
       gene_unit = block_unit(chunk_len(ds, 3L - k_cells), LOOM_CHUNK_GENES))
}

# Blocks go through sparse matrices: transposing a sparse block is cheap, a dense one is not.
as_sparse_gxc <- function(x, cells_first) {
  # Dense block as read by hdf5r -> genes x cells dgCMatrix
  if (cells_first) Matrix::t(methods::as(x, "CsparseMatrix")) else methods::as(x, "CsparseMatrix")
}

read_cells <- function(m, c0, c1) {
  # genes x cells (sparse) for cells c0..c1, every gene
  as_sparse_gxc(if (m$cells_first) m$ds[c0:c1, , drop = FALSE] else m$ds[, c0:c1, drop = FALSE], m$cells_first)
}

read_gene_slab <- function(m, g0, g1) {
  # genes g0..g1 x all cells (sparse), read in blocks of cells
  rs    <- block_ranges(m$n_cells, m$cell_unit, g1 - g0 + 1)
  parts <- vector("list", nrow(rs))
  for (k in seq_len(nrow(rs))) {
    x <- if (m$cells_first) m$ds[rs[k, 1]:rs[k, 2], g0:g1, drop = FALSE] else m$ds[g0:g1, rs[k, 1]:rs[k, 2], drop = FALSE]
    parts[[k]] <- as_sparse_gxc(x, m$cells_first)
  }
  if (length(parts) == 1L) parts[[1]] else do.call(cbind, parts)
}

read_sparse_counts <- function(m) {
  # Whole matrix as a genes x cells dgCMatrix, read in blocks of cells (in-memory SCTransform)
  rs    <- block_ranges(m$n_cells, m$cell_unit, m$n_genes)
  parts <- vector("list", nrow(rs))
  for (k in seq_len(nrow(rs))) parts[[k]] <- read_cells(m, rs[k, 1], rs[k, 2])
  if (length(parts) == 1L) parts[[1]] else do.call(cbind, parts)
}

# Output layer: written block by block into a scratch HDF5 file next to output.json, then copied into the LOOM, so the
# LOOM is locked for writing only during the copy and a failure never leaves a half-written layer in it.
open_output <- function(path, n_genes, n_cells) {
  cleanup_env$files <- c(cleanup_env$files, path)
  h5 <- H5File$new(path, mode = "w")
  ds <- h5$create_dataset(
    name       = "layer",
    dtype      = if (LOOM_DTYPE == "float64") h5types$H5T_IEEE_F64LE else h5types$H5T_IEEE_F32LE,
    dims       = c(n_cells, n_genes),   # hdf5r order: same on-disk layout as Python/h5py (genes x cells)
    chunk_dims = c(min(n_cells, LOOM_CHUNK_CELLS), min(n_genes, LOOM_CHUNK_GENES)),
    gzip_level = LOOM_GZIP_LEVEL
  )
  out <- new.env(parent = emptyenv())
  out$h5 <- h5; out$ds <- ds; out$path <- path; out$n_genes <- n_genes; out$n_cells <- n_cells
  out$is_count <- TRUE   # all(values %% 1 == 0) over every written block
  out
}

write_block <- function(out, blk_gxc, g0, g1, c0, c1) {
  # blk_gxc: genes g0..g1 x cells c0..c1, dense or sparse
  if (methods::is(blk_gxc, "sparseMatrix")) {
    blk_gxc <- methods::as(blk_gxc, "dMatrix")
    out$is_count <- out$is_count && all(blk_gxc@x %% 1 == 0)
    out$ds[c0:c1, g0:g1] <- as.matrix(Matrix::t(blk_gxc))
  } else {
    storage.mode(blk_gxc) <- "double"
    out$is_count <- out$is_count && all(blk_gxc %% 1 == 0)
    out$ds[c0:c1, g0:g1] <- t(blk_gxc)
  }
}

output_close <- function(out) {
  # Close the scratch file before forking workers (a forked process must not hold an HDF5 file open for writing)
  if (out$h5$is_valid) out$h5$close_all()
}

output_open <- function(out) {
  if (!out$h5$is_valid) { out$h5 <- H5File$new(out$path, mode = "r+"); out$ds <- out$h5[["layer"]] }
}

n_workers <- function() {
  omp <- suppressWarnings(as.integer(Sys.getenv("OMP_NUM_THREADS")))
  max(1L, min(MAX_WORKERS, parallelly::availableCores(), if (is.na(omp)) MAX_WORKERS else omp))
}

# Runs compute(m, i) on blocks i of the matrix in forked workers, n_par at a time, and write_one(i, result) in the parent,
# in block order. Each worker opens the LOOM itself (read-only). A batch is forked only while the parent holds no HDF5
# file open; the parent then writes the previous batch while the new one computes.
run_blocks <- function(out, n_blocks, n_par, compute, write_one) {
  run_one <- function(i) {
    h5 <- H5File$new(input_path, mode = "r"); on.exit(h5$close_all())
    warn_env$w <- character(0)
    r <- compute(open_input_matrix(h5, src_path, length(gene_ids), length(cell_ids)), i)
    list(r = r, w = warn_env$w)
  }
  launch  <- function(batch) lapply(batch, function(i) parallel::mcparallel(run_one(i)))
  batches <- split(seq_len(n_blocks), ceiling(seq_len(n_blocks) / n_par))
  jobs    <- if (length(batches) > 0L) launch(batches[[1L]]) else NULL
  for (b in seq_along(batches)) {
    res  <- parallel::mccollect(jobs, wait = TRUE)
    jobs <- if (b < length(batches)) launch(batches[[b + 1L]]) else NULL
    bad  <- vapply(seq_along(batches[[b]]), function(j) j > length(res) || is.null(res[[j]]) || inherits(res[[j]], "try-error"), logical(1))
    if (any(bad)) {
      if (!is.null(jobs)) tools::pskill(vapply(jobs, function(j) j$pid, integer(1)))
      ErrorJSON(paste0(args$method, " failed on a block of the matrix: ", paste(unique(vapply(res[bad], function(r) if (is.null(r)) "worker ended without a result (out of memory?)" else as.character(r), character(1))), collapse = "; ")))
    }
    output_open(out)
    for (j in seq_along(batches[[b]])) {
      warn_env$w <- c(warn_env$w, res[[j]]$w)
      write_one(batches[[b]][j], res[[j]]$r)
      res[j] <- list(NULL)
    }
    output_close(out)
    rm(res)
  }
}

finish_output <- function(out, h5_loom, out_path_h5) {
  # Copy the finished layer into the LOOM (raw chunks, no recompression); returns its on-disk size in bytes
  output_close(out)
  src <- H5File$new(out$path, mode = "r")
  parts <- Filter(nzchar, strsplit(out_path_h5, "/")[[1]])
  if (length(parts) > 1) {
    grp_path <- paste(parts[-length(parts)], collapse = "/")
    if (!h5_loom$exists(grp_path)) h5_loom$create_group(grp_path)
  }
  h5_loom$obj_copy_from(src_loc = src, src_name = "layer", dst_name = out_path_h5)
  src$close_all()
  as.numeric(h5_loom[[out_path_h5]]$get_storage_size())
}

## Log-type label helpers
seurat_log_info <- function(method) {
  # Returns list(is_log_transformed, log_type, log_base) for each Seurat method.
  # NormalizeData (LogNormalize, CLR) and SCTransform all use natural log internally.
  switch(method,
    LogNormalize = list(is_log_transformed = TRUE,  log_type = "ln (natural log, log1p) — applied by LogNormalize", log_base = NULL),
    CLR          = list(is_log_transformed = TRUE,  log_type = "ln (natural log) — used inside Centered Log-Ratio (CLR)", log_base = NULL),
    RC           = list(is_log_transformed = FALSE, log_type = NULL, log_base = NULL),
    SCTransform  = list(is_log_transformed = TRUE,  log_type = "ln (natural log) — Pearson residuals via regularised NB regression (SCTransform)", log_base = NULL),
    list(is_log_transformed = FALSE, log_type = NULL, log_base = NULL)
  )
}

## ── Shared warnings environment ───────────────────────────────────────────────

warn_env <- new.env(parent = emptyenv())
warn_env$w <- character(0)

## ── LOOM file lock retry helper ─────────────────────────────────────────────

open_loom_with_retry <- function(path, mode, max_wait = 14400L, fail = ErrorJSON) {
  # Waits for the lock (loom_lock.R: a read waits while another job writes, a write takes the exclusive lock), then
  # opens the file without the HDF5 lock. Returns list(h5 = H5File, wait_time = seconds waited).
  waited <- loom_lock(path, mode, max_wait, fail)
  h5 <- tryCatch(H5File$new(path, mode = mode), error = function(e) e)
  if (inherits(h5, "error")) fail(paste0("Could not open '", path, "' in mode '", mode, "': ", conditionMessage(h5)))
  list(h5 = h5, wait_time = waited)
}

## ── Result skeleton ───────────────────────────────────────────────────────────

result <- list(
  parameters       = list(),
  normalization    = list(tool = "Seurat", tool_version = seurat_version, is_log_transformed = FALSE, log_type = NULL, log_base = NULL),
  metadata         = list(),
  wait_time        = 0L
)


## ── Read the LOOM header (the matrix itself is read block by block) ──────────────

ret   <- open_loom_with_retry(input_path, mode = "r")
h5_in <- ret$h5
result$wait_time <- result$wait_time + ret$wait_time

# --input_meta is the full LOOM-internal path; hdf5r does not use a leading slash
src_path <- sub("^/", "", args$input_meta)
if (!h5_in$exists(src_path)) ErrorJSON(paste0("Source path '", args$input_meta, "' not found in LOOM file."))

cell_ids <- as.character(h5_in[[CELL_ID_PATH]][])
gene_ids <- as.character(h5_in[[GENE_ID_PATH]][])
in_mat   <- open_input_matrix(h5_in, src_path, length(gene_ids), length(cell_ids))
n_genes  <- in_mat$n_genes
n_cells  <- in_mat$n_cells

# Values of one --vars_to_regress cell metadata, as Seurat's regression needs them: numbers stay numeric, text (batch,
# sample, condition, ...) becomes a factor. as.numeric() on text gave only NA, and the regression failed.
# Returns NULL, with a warning, for a variable holding one value in every cell: there is nothing to regress.
regress_values <- function(raw, path, n_cells) {
  d <- dim(raw)
  if (!is.null(d) && sum(d > 1) > 1) ErrorJSON(paste0("--vars_to_regress '", path, "' holds several values per cell (", paste(d, collapse = " x "), "): choose a single cell metadata column."))
  raw <- as.vector(raw)
  if (length(raw) != n_cells) ErrorJSON(paste0("--vars_to_regress '", path, "' has ", length(raw), " values, for ", n_cells, " cells."))
  if (is.character(raw) || is.factor(raw)) {
    txt <- trimws(as.character(raw))
    txt[is.na(txt) | txt == "" | toupper(txt) %in% c("NA", "NAN")] <- NA
    num <- suppressWarnings(as.numeric(txt))
    if (any(!is.na(txt)) && all(is.na(txt) | !is.na(num))) {
      raw <- num  # numbers stored as text
    } else {
      txt[is.na(txt)] <- "(missing)"
      f <- factor(txt)
      if (nlevels(f) < 2L) {
        warn_env$w <- c(warn_env$w, paste0("--vars_to_regress '", path, "' has the same value in every cell: nothing to regress, ignored."))
        return(NULL)
      }
      if (nlevels(f) == n_cells) ErrorJSON(paste0("--vars_to_regress '", path, "' has a different value in every cell (e.g. cell names): it cannot be regressed out. Choose a variable that groups cells, such as a batch or a sample."))
      return(f)
    }
  }
  vals <- as.numeric(raw)
  n_missing <- sum(!is.finite(vals))
  if (n_missing > 0L) ErrorJSON(paste0("--vars_to_regress '", path, "' has no value for ", n_missing, " of ", n_cells, " cells: Seurat cannot regress a variable with missing values."))
  if (length(unique(vals)) < 2L) {
    warn_env$w <- c(warn_env$w, paste0("--vars_to_regress '", path, "' has the same value in every cell: nothing to regress, ignored."))
    return(NULL)
  }
  vals
}

# Read vars_to_regress from LOOM (SCTransform only, comma-separated /col_attrs/ paths)
vars_meta <- NULL
if (!is.null(args$vars_to_regress)) {
  vtr_paths <- trimws(strsplit(args$vars_to_regress, ",")[[1]])
  vars_meta <- list()
  for (vp in vtr_paths) {
    vp_h5 <- sub("^/", "", vp)
    if (!h5_in$exists(vp_h5)) ErrorJSON(paste0("--vars_to_regress path '", vp, "' not found in LOOM file."))
    vals <- regress_values(h5_in[[vp_h5]]$read(), vp, n_cells)
    if (is.null(vals)) next
    # Internal syntactic name: Seurat writes the names unquoted into a formula ("GENE ~ <vars>"), so a loom column such as
    # "_Depth", "percent.mt-2" or "1st_batch" fails to parse. Also avoids clashes with Seurat's own meta columns.
    vname <- paste0("asap_regress_", length(vars_meta) + 1L)
    vars_meta[[vname]] <- vals
  }
  if (length(vars_meta) == 0L) vars_meta <- NULL
}

# Read residual_features from LOOM (SCTransform only, /row_attrs/ 0/1 path)
residual_from_loom <- NULL
if (!is.null(args$residual_features)) {
  rf_h5 <- sub("^/", "", args$residual_features)
  if (!h5_in$exists(rf_h5)) ErrorJSON(paste0("--residual_features path '", args$residual_features, "' not found in LOOM file."))
  rf_flags <- as.integer(h5_in[[rf_h5]][])
  if (length(rf_flags) != n_genes) ErrorJSON(paste0("--residual_features dataset length (", length(rf_flags), ") does not match number of genes (", n_genes, ")."))
  residual_from_loom <- gene_ids[rf_flags == 1L]
  if (length(residual_from_loom) == 0L) ErrorJSON("No genes selected by --residual_features (all flags are 0).")
}

## ── SCTransform ───────────────────────────────────────────────────────────────

# Note for the genes the SCTransform layer leaves at 0: by default (Seurat's return.only.var.genes) every gene but the
# variable ones; otherwise, or when fewer genes than --variable_features_n are kept, the genes SCTransform drops
# (detected in fewer than 5 cells).
sct_missing_genes_note <- function(n_written) {
  n_zero <- n_genes - n_written
  all_kept <- !is.null(args$variable_features_n) && n_written < args$variable_features_n
  if (isTRUE(args$return_only_var_genes) && !all_kept) {
    paste0("Residuals are written for the ", format(n_written, big.mark = ","), " most variable genes, as Seurat does; the other ",
           format(n_zero, big.mark = ","), " genes are 0 in this layer. Use it for PCA; for gene plots or DE, use a log-normalized matrix.")
  } else {
    paste0("Residuals are written for ", format(n_written, big.mark = ","), " genes; the other ", format(n_zero, big.mark = ","),
           " genes, detected in fewer than 5 cells, are 0 in this layer.")
  }
}

# SCTransform requires all cells to have at least 1 count (log_umi covariate = log(total) must be finite).
# Zero-count cells are dropped before SCTransform and filled with 0 in the output.
sct_zero_cells <- function(cell_totals) {
  zero_cells <- which(cell_totals == 0)
  if (length(zero_cells) > 0) warn_env$w <- c(warn_env$w, paste0(length(zero_cells), " cell(s) with zero total counts excluded before SCTransform and filled with 0 in ", args$output_meta, "."))
  zero_cells
}

# Seurat's SCTransform on the whole count matrix held in memory (sparse): for the options sct_streamed does not cover,
# below SCT_STREAM_MIN_CELLS. Returns list(residuals = features x kept cells matrix with dimnames).
sct_in_memory <- function() {
  sparse_counts <- read_sparse_counts(in_mat)
  dimnames(sparse_counts) <- list(gene_ids, cell_ids)
  zero_cells <- sct_zero_cells(colSums(sparse_counts))
  if (length(zero_cells) > 0) sparse_counts <- sparse_counts[, -zero_cells, drop = FALSE]
  seurat_obj <- suppressWarnings(CreateSeuratObject(counts = sparse_counts, assay = args$assay, project = "normalize_r"))
  rm(sparse_counts)

  # Inject regression variables as cell metadata (vars_meta has one value per input cell: drop the excluded zero-count cells)
  if (!is.null(vars_meta)) {
    for (vname in names(vars_meta)) {
      vals <- vars_meta[[vname]]
      if (length(zero_cells) > 0) vals <- vals[-zero_cells]
      if (is.factor(vals)) vals <- droplevels(vals)
      seurat_obj[[vname]] <- vals
    }
  }
  vars_to_regress_vec   <- if (!is.null(vars_meta)) names(vars_meta) else NULL
  residual_features_vec <- residual_from_loom   # NULL if not provided

  options(future.globals.maxSize = Inf)
  seurat_obj <- capture_warnings(suppressMessages(SCTransform(seurat_obj, assay = args$assay, new.assay.name = args$new_assay_name, vst.flavor = args$vst_flavor, vars.to.regress = vars_to_regress_vec, ncells = args$n_cells, variable.features.n = args$variable_features_n, variable.features.rv.th = args$variable_features_rv_th, residual.features = residual_features_vec, do.correct.umi = args$do_correct_umi, do.scale = args$do_scale, do.center = args$do_center, conserve.memory = args$conserve_memory, return.only.var.genes = args$return_only_var_genes, seed.use = args$seed_use, verbose = FALSE)))
  sct_assay <- args$new_assay_name
  if (!sct_assay %in% Assays(seurat_obj)) ErrorJSON(paste0("SCTransform assay '", sct_assay, "' not found after SCTransform."))
  normalized_data <- GetAssayData(seurat_obj, assay = sct_assay, layer = "scale.data")
  if (nrow(normalized_data) == 0) normalized_data <- GetAssayData(seurat_obj, assay = sct_assay, layer = "data")
  list(residuals = normalized_data)
}


# Default path, any number of cells: the same computation as Seurat's SCTransform (SCTransform.Seurat -> .StdAssay -> .Assay ->
# .default -> sctransform::vst, vst.flavor v2, sct.method "default"), with the count matrix read in blocks instead of held
# whole. Every per-gene statistic is computed by the same sctransform/Matrix/Seurat function on a block of genes x all
# cells, which gives the whole-matrix values (each runs gene by gene, over the cells in order); the model is fitted by
# sctransform's own get_model_pars / reg_model_pars. Passes over the matrix:
#   0. cells: totals (zero-count cells, log_umi), genes detected in >= min_cells cells;
#   1. genes: geometric mean, mean, variance, non-zero values (median), totals of the kept genes;
#   2. genes: the step-1 genes, fitted by get_model_pars;
#   3. genes: Pearson residual variance of every gene (variable features);
#   4. genes: residuals of the variable features -> clip -> ScaleData -> layer.
SCT_MIN_CELLS <- 5L   # sctransform::vst min_cells
SCT_N_GENES   <- 2000L  # sctransform::vst n_genes
SCT_BIN_SIZE  <- 500L   # sctransform::vst bin_size

# Runs fun(slab_index) over gene slabs in forked workers (n_par at a time); each opens the LOOM itself (the parent holds
# no HDF5 handle while forking). Results come back in slab order.
over_slabs <- function(n_slabs, fun, n_par = n_workers()) {
  res <- parallel::mclapply(seq_len(n_slabs), function(s) {
    h5 <- H5File$new(input_path, mode = "r"); on.exit(h5$close_all())
    m  <- open_input_matrix(h5, src_path, length(gene_ids), length(cell_ids))
    fun(m, s)
  }, mc.cores = n_par)
  bad <- vapply(res, function(r) inherits(r, "try-error") || is.null(r), logical(1))
  if (any(bad)) ErrorJSON(paste0("SCTransform failed on a block of genes: ", paste(unique(as.character(res[bad])), collapse = "; ")))
  res
}

sct_streamed <- function(out) {
  if (args$vst_flavor != "v2") ErrorJSON(paste0("SCTransform with --vst_flavor ", args$vst_flavor, " is not available above ", format(SCT_STREAM_MIN_CELLS, big.mark = ","), " cells: use v2."))
  if (!is.null(residual_from_loom)) ErrorJSON(paste0("SCTransform with --residual_features is not available above ", format(SCT_STREAM_MIN_CELLS, big.mark = ","), " cells."))
  if (isTRUE(args$conserve_memory)) ErrorJSON(paste0("SCTransform with --conserve_memory TRUE is not available above ", format(SCT_STREAM_MIN_CELLS, big.mark = ","), " cells (it is not needed: the matrix is processed in blocks)."))
  ns <- asNamespace("sctransform")
  options(future.globals.maxSize = Inf)
  h5_in$close_all()   # no HDF5 file is open while workers are forked
  output_close(out)

  ## Pass 0 (blocks of cells): cell totals, genes detected (vst: rowSums(umi >= 0.01))
  cs <- block_ranges(n_cells, in_mat$cell_unit, n_genes)
  p0 <- parallel::mclapply(seq_len(nrow(cs)), function(k) {
    h5 <- H5File$new(input_path, mode = "r"); on.exit(h5$close_all())
    m   <- open_input_matrix(h5, src_path, length(gene_ids), length(cell_ids))
    blk <- read_cells(m, cs[k, 1], cs[k, 2])
    list(umi = Matrix::colSums(blk), det = Matrix::rowSums(blk >= 0.01),
         counts = length(blk@x) == 0L || (min(blk@x) >= 0 && max(blk@x) < 2^31 && all(blk@x == round(blk@x))))
  }, mc.cores = n_workers())
  if (any(vapply(p0, function(r) inherits(r, "try-error"), logical(1)))) ErrorJSON("SCTransform failed while reading the count matrix.")
  if (!all(vapply(p0, `[[`, logical(1), "counts")) && n_cells < SCT_STREAM_MIN_CELLS) {
    # Not a count matrix: Seurat's own SCTransform, in memory (as before)
    h5_in  <<- H5File$new(input_path, mode = "r")
    in_mat <<- open_input_matrix(h5_in, src_path, length(gene_ids), length(cell_ids))
    output_open(out)
    return(FALSE)
  }
  if (!all(vapply(p0, `[[`, logical(1), "counts"))) ErrorJSON(paste0("SCTransform above ", format(SCT_STREAM_MIN_CELLS, big.mark = ","), " cells needs a count matrix (whole, non-negative numbers): choose the raw counts as input."))
  cell_umi   <- unlist(lapply(p0, `[[`, "umi"), use.names = FALSE)
  det        <- Reduce(`+`, lapply(p0, `[[`, "det"))
  rm(p0)
  zero_cells <- sct_zero_cells(cell_umi)
  kept       <- which(cell_umi != 0)
  N          <- length(kept)
  kept_names <- cell_ids[kept]
  keep_gene  <- det >= SCT_MIN_CELLS
  genes      <- gene_ids[keep_gene]

  ## Seed and step-1 cells, as SCTransform.default (set.seed) then vst (sample) draw them
  set.seed(seed = args$seed_use)
  n_cells_fit <- min(args$n_cells, N)
  subsample   <- n_cells_fit < N
  cells_step1 <- if (subsample) sample(x = kept_names, size = n_cells_fit) else kept_names
  step1_col   <- if (subsample) match(cells_step1, kept_names) else NULL

  ## Pass 1 (blocks of genes, kept cells): per-gene statistics of the kept genes
  gs <- block_ranges(n_genes, in_mat$gene_unit, N)
  # workers per slab pass: a slab is held sparse (12 bytes per non-zero, det counts them) with about 4 copies
  slab_nnz <- vapply(seq_len(nrow(gs)), function(s) sum(det[gs[s, 1]:gs[s, 2]]), numeric(1))
  slab_par <- max(1L, min(n_workers(), floor(WORKER_MEM_BYTES / (4 * 12 * max(slab_nnz, 1)))))
  p1 <- over_slabs(nrow(gs), n_par = slab_par, fun = function(m, s) {
    g0 <- gs[s, 1]; g1 <- gs[s, 2]
    rows <- which(keep_gene[g0:g1])
    if (length(rows) == 0L) return(list(idx = integer(0)))
    slab <- read_gene_slab(m, g0, g1)[rows, kept, drop = FALSE]
    list(idx = g0 + rows - 1L,
         gmean = ns$row_gmean(slab, eps = 1), amean = rowMeans(slab), var = ns$row_var(slab),
         det1 = if (subsample) Matrix::rowSums(slab[, step1_col, drop = FALSE] > 0) else NULL,
         tab = tabulate(as.integer(slab@x)), colsum = Matrix::colSums(slab))
  })
  gmean <- amean <- gvar <- det1 <- rep(NA_real_, n_genes)
  tab <- integer(0); colsum_kept <- numeric(N)
  for (r in p1) {
    if (length(r$idx) == 0L) next
    gmean[r$idx] <- r$gmean; amean[r$idx] <- r$amean; gvar[r$idx] <- r$var
    if (subsample) det1[r$idx] <- r$det1
    if (length(r$tab) > length(tab)) tab <- c(tab, integer(length(r$tab) - length(tab)))
    tab[seq_along(r$tab)] <- tab[seq_along(r$tab)] + r$tab
    colsum_kept <- colsum_kept + r$colsum   # whole numbers: exact in any order
  }
  rm(p1)
  genes_log_gmean <- setNames(log10(gmean[keep_gene]), genes)
  genes_amean     <- setNames(amean[keep_gene], genes)
  genes_var       <- setNames(gvar[keep_gene], genes)

  ## Step-1 genes (vst)
  if (subsample) {
    genes_step1 <- genes[det1[keep_gene] >= SCT_MIN_CELLS]
    genes_log_gmean_step1 <- genes_log_gmean[genes_step1]
  } else {
    genes_step1 <- genes
    genes_log_gmean_step1 <- genes_log_gmean
  }
  overdispersion_factor <- genes_var - genes_amean
  genes_step1 <- genes_step1[overdispersion_factor[genes_step1] > 0]
  genes_log_gmean_step1 <- genes_log_gmean[genes_step1]
  if (SCT_N_GENES < length(genes_step1)) {
    log_gmean_dens <- density(x = genes_log_gmean_step1, bw = "nrd", adjust = 1)
    sampling_prob  <- 1 / (approx(x = log_gmean_dens$x, y = log_gmean_dens$y, xout = genes_log_gmean_step1)$y + .Machine$double.eps)
    genes_step1    <- sample(x = genes_step1, size = SCT_N_GENES, prob = sampling_prob)
    genes_log_gmean_step1 <- genes_log_gmean[genes_step1]
  }

  ## Pass 2 (blocks of genes): the step-1 genes x kept cells, then the model (sctransform's own functions)
  step1_idx <- match(genes_step1, gene_ids)
  p2 <- over_slabs(nrow(gs), n_par = slab_par, fun = function(m, s) {
    g0 <- gs[s, 1]; g1 <- gs[s, 2]
    idx <- sort(step1_idx[step1_idx >= g0 & step1_idx <= g1])
    if (length(idx) == 0L) return(list(idx = integer(0)))
    list(idx = idx, mat = read_gene_slab(m, g0, g1)[idx - g0 + 1L, kept, drop = FALSE])
  })
  p2 <- Filter(function(r) length(r$idx) > 0L, p2)
  umi_step1 <- do.call(rbind, lapply(p2, `[[`, "mat"))
  dimnames(umi_step1) <- list(gene_ids[unlist(lapply(p2, `[[`, "idx"))], kept_names)
  rm(p2)

  cell_attr <- data.frame(umi = cell_umi[kept], row.names = kept_names)
  cell_attr$log_umi <- log10(cell_attr$umi)
  model_str  <- "y ~ log_umi"
  method     <- if (requireNamespace("glmGamPoi", quietly = TRUE)) "glmGamPoi_offset" else "nb_offset"
  data_step1 <- cell_attr[cells_step1, , drop = FALSE]
  # sctransform 0.4.3 get_model_pars, for the offset methods vst v2 uses: for each bin of genes,
  # fit_<method>(as.matrix(umi[genes, cells_step1]), allow_inf_theta = exclude_poisson), which fits each gene on its own
  # (glm.nb per gene), so groups of genes fitted in forked workers give the same per-gene parameters. Its last step
  # (exclude_poisson: theta set to Inf where theta_mm / theta_mle < 1e-3) looks at all the step-1 genes at once, so it
  # runs here, once, on the joined parameters, as get_model_pars writes it.
  # Memory: a forked worker collects garbage only past the parent's R heap trigger (about 3x the parent's live data),
  # so the groups go to scratch files and the parent frees its matrices before forking. At 1.07M cells, 4 workers
  # fitting 2 genes each used 3.5 GB each when forked from a parent holding the step-1 matrix, 1.3 GB this way.
  n_step1  <- length(genes_step1)
  fit_size <- max(1L, min(ceiling(n_step1 / (4 * n_workers())), floor(BLOCK_BYTES / (16 * as.numeric(n_cells_fit)))))
  fit_groups <- split(seq_len(n_step1), ceiling(seq_len(n_step1) / fit_size))
  fit_files  <- vapply(seq_along(fit_groups), function(k) tempfile(pattern = ".sct_fit_", tmpdir = out_dir, fileext = ".rds"), character(1))
  cleanup_env$files <- c(cleanup_env$files, fit_files)
  tu <- Matrix::t(umi_step1)   # kept cells x step-1 genes: a group of genes is a cheap column slice
  rm(umi_step1)
  for (k in seq_along(fit_groups)) {
    g <- genes_step1[fit_groups[[k]]]
    u <- Matrix::t(tu[, g, drop = FALSE])
    dimnames(u) <- list(g, NULL)   # the worker restores the cell names
    saveRDS(u, fit_files[k], compress = FALSE)
  }
  rm(tu, u)
  for (k in 1:10) invisible(gc())   # each full collection lowers the heap trigger the workers inherit by up to 20%
  # per worker: ~1,200 bytes per fitted cell for glm.nb (measured: 1.3 GB at 1.07M cells), plus 2 dense copies of the group
  n_fit <- max(1L, min(n_workers(), floor(WORKER_MEM_BYTES / (as.numeric(n_cells_fit) * (1200 + 16 * fit_size)))))
  fit_fun <- if (method == "glmGamPoi_offset") ns$fit_glmGamPoi_offset else ns$fit_nb_offset
  fits <- parallel::mclapply(seq_along(fit_groups), function(k) {
    warn_env$w <- character(0)
    u <- readRDS(fit_files[k])
    g <- rownames(u)
    y <- as.matrix(if (subsample) u[, step1_col, drop = FALSE] else u)
    dimnames(y) <- list(g, cells_step1)   # get_model_pars: as.matrix(umi[genes, cells_step1])
    pars <- capture_warnings(suppressMessages(fit_fun(umi = y, model_str = model_str, data = data_step1, allow_inf_theta = TRUE)))
    list(pars = pars, amean = setNames(rowMeans(u), g), var = setNames(ns$row_var(u), g), w = warn_env$w)
  }, mc.cores = n_fit, mc.preschedule = FALSE)
  unlink(fit_files)
  bad <- vapply(fits, function(r) inherits(r, "try-error") || is.null(r), logical(1))
  if (any(bad)) ErrorJSON(paste0("SCTransform failed while fitting the model: ", paste(unique(vapply(fits[bad], function(r) if (is.null(r)) "worker ended without a result (out of memory?)" else as.character(r), character(1))), collapse = "; ")))
  model_pars <- do.call(rbind, lapply(fits, `[[`, "pars"))
  rownames(model_pars) <- genes_step1
  colnames(model_pars)[1] <- "theta"
  genes_amean_step1 <- unlist(lapply(fits, `[[`, "amean"))[genes_step1]
  genes_var_step1   <- unlist(lapply(fits, `[[`, "var"))[genes_step1]
  for (r in fits) warn_env$w <- c(warn_env$w, r$w)
  rm(fits)
  predicted_theta <- genes_amean_step1^2 / (genes_var_step1 - genes_amean_step1)
  actual_theta <- model_pars[genes_step1, "theta"]
  diff_theta <- predicted_theta / actual_theta
  model_pars <- cbind(model_pars, diff_theta)
  diff_theta_index <- rownames(model_pars[model_pars[genes_step1, "diff_theta"] < 0.001, ])
  model_pars[diff_theta_index, 1] <- Inf
  model_pars <- model_pars[, -dim(model_pars)[2]]
  min_theta <- 1e-07
  if (any(model_pars[, "theta"] < min_theta)) model_pars[, "theta"] <- pmax(model_pars[, "theta"], min_theta)
  # reg_model_pars reads the count matrix only for mean(colSums(umi)): a 1 x cells matrix of the kept-gene totals
  model_pars_fit <- capture_warnings(suppressMessages(ns$reg_model_pars(model_pars, genes_log_gmean_step1, genes_log_gmean, cell_attr, NULL, cells_step1, genes_step1, matrix(colsum_kept, nrow = 1L), 3, 1, "od_factor", genes_amean, genes_var, TRUE, FALSE, FALSE, TRUE, FALSE, 0)))
  regressor_data <- model.matrix(ns$get_model_formula(model_str), cell_attr)

  # vst min_variance "umi_median": median of the non-zero counts of the kept genes
  n_nz <- sum(as.numeric(tab))
  kth  <- function(k) which(cumsum(as.numeric(tab)) >= k)[1]
  nz_median <- if (n_nz %% 2 == 1) kth((n_nz + 1) / 2) else mean(c(kth(n_nz / 2), kth(n_nz / 2 + 1)))
  min_var   <- (nz_median / 5)^2
  res_clip  <- c(-sqrt(N), sqrt(N))           # vst res_clip_range
  clip_range <- c(-sqrt(N / 30), sqrt(N / 30)) # SCTransform clip.range

  # Pearson residuals of genes (indices into gene_ids) of one slab, as vst computes them, clipped to res_clip
  residuals_of <- function(slab_rows, idx) {
    g   <- gene_ids[idx]
    mu  <- exp(tcrossprod(model_pars_fit[g, -1, drop = FALSE], regressor_data))
    y   <- as.matrix(slab_rows)
    res <- ns$pearson_residual(y, mu, model_pars_fit[g, "theta"], min_var = min_var)
    ns$clip_matrix_values(res, res_clip)
  }
  sub_rows <- max(1L, as.integer(floor(BLOCK_BYTES / (8 * N * 8))))   # rows per residual block (~8 dense copies)

  ## Pass 3 (blocks of genes): residual variance of every kept gene
  p3 <- over_slabs(nrow(gs), n_par = slab_par, fun = function(m, s) {
    g0 <- gs[s, 1]; g1 <- gs[s, 2]
    rows <- which(keep_gene[g0:g1])
    if (length(rows) == 0L) return(list(idx = integer(0)))
    slab <- read_gene_slab(m, g0, g1)[rows, kept, drop = FALSE]
    idx  <- g0 + rows - 1L
    rv   <- numeric(length(idx))
    for (a in seq(1L, length(idx), by = sub_rows)) {
      b <- min(a + sub_rows - 1L, length(idx))
      rv[a:b] <- ns$row_var(residuals_of(slab[a:b, , drop = FALSE], idx[a:b]))
    }
    list(idx = idx, rv = rv)
  })
  resid_var <- rep(NA_real_, n_genes)
  for (r in p3) if (length(r$idx) > 0L) resid_var[r$idx] <- r$rv
  rm(p3)
  feature_variance <- sort(setNames(resid_var[keep_gene], genes), decreasing = TRUE)
  top_features <- names(feature_variance)[1:min(args$variable_features_n, length(feature_variance))]
  out_genes <- if (isTRUE(args$return_only_var_genes)) top_features else genes
  if (length(out_genes) != n_genes) warn_env$w <- c(warn_env$w, sct_missing_genes_note(length(out_genes)))

  ## Pass 4 (blocks of 64 genes holding output genes): residuals, clipped, ScaleData (center / scale / regress), written.
  ## Only the output genes are written: the other genes read as 0 (the fill value), as do the zero-count cells.
  latent_data <- NULL
  if (!is.null(vars_meta)) {
    latent_data <- data.frame(lapply(vars_meta, function(v) { v <- v[kept]; if (is.factor(v)) droplevels(v) else v }), row.names = kept_names, check.names = FALSE)
  }
  vars_to_regress_vec <- if (!is.null(vars_meta)) names(vars_meta) else NULL
  is_out <- gene_ids %in% out_genes
  gb <- seq(1L, n_genes, by = LOOM_CHUNK_GENES)
  gb <- cbind(gb, pmin(gb + LOOM_CHUNK_GENES - 1L, n_genes))   # 64-gene blocks (output chunk rows)
  gb <- gb[vapply(seq_len(nrow(gb)), function(i) any(is_out[gb[i, 1]:gb[i, 2]]), logical(1)), , drop = FALSE]
  n_par    <- max(1L, min(n_workers(), floor(WORKER_MEM_BYTES / (5 * 8 * as.numeric(N) * LOOM_CHUNK_GENES))))
  out_rows <- if (N == n_cells) seq_len(n_cells) else kept
  run_blocks(out, nrow(gb), n_par, function(m, i) {
    g0  <- gb[i, 1]; g1 <- gb[i, 2]
    idx <- (g0:g1)[is_out[g0:g1]]
    res <- residuals_of(read_gene_slab(m, g0, g1)[idx - g0 + 1L, kept, drop = FALSE], idx)
    res[res < clip_range[1]] <- clip_range[1]
    res[res > clip_range[2]] <- clip_range[2]
    dimnames(res) <- list(gene_ids[idx], kept_names)
    res <- capture_warnings(suppressMessages(ScaleData(res, features = NULL, vars.to.regress = vars_to_regress_vec, latent.data = latent_data, model.use = "linear", use.umi = FALSE, do.scale = args$do_scale, do.center = args$do_center, scale.max = Inf, block.size = 750, min.cells.to.block = 3000, verbose = FALSE)))
    dimnames(res) <- NULL
    list(idx = idx, whole = all(res %% 1 == 0), x = t(res))
  }, function(i, r) {
    out$is_count <- out$is_count && r$whole
    cols <- r$idx; x <- r$x   # hdf5r evaluates the index expressions itself: plain local names only
    out$ds[out_rows, cols] <- x
  })
  TRUE
}

## ── Apply normalization (capture Seurat warnings into warn_env) ───────────────

capture_warnings <- function(expr) {
  withCallingHandlers(expr, warning = function(w) {
    warn_env$w <- c(warn_env$w, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
}

tmp_path <- tempfile(pattern = ".normalization_", tmpdir = out_dir, fileext = ".h5")
out      <- open_output(tmp_path, n_genes, n_cells)

if (args$method %in% c("LogNormalize", "CLR", "RC")) {
  if (args$method %in% c("LogNormalize", "RC")) {
    result$parameters <- list(loom_path = input_path, input_loom_path = args$input_meta, output_loom_path = args$output_meta, method = args$method, scale_factor = args$scale_factor)
  } else { # CLR
    result$parameters <- list(loom_path = input_path, input_loom_path = args$input_meta, output_loom_path = args$output_meta, method = args$method, margin = args$margin)
    if (!args$margin %in% c(1L, 2L)) ErrorJSON(paste0("--margin must be 1 (across features) or 2 (across cells), got: ", args$margin, "."))
  }
  # Seurat's NormalizeData on one block, as NormalizeData.StdAssay calls it on the counts layer
  normalize_block <- function(blk) {
    capture_warnings(suppressMessages(NormalizeData(object = blk, normalization.method = args$method, scale.factor = args$scale_factor, margin = args$margin, verbose = FALSE)))
  }
  # Blocks run in parallel forked workers, which return them sparse (NormalizeData keeps zeros at 0)
  h5_in$close_all()
  output_close(out)
  if (args$method == "CLR" && args$margin == 1L) {
    # CLR across cells of each gene: blocks of 64 genes (one output chunk row), every cell
    gb <- seq(1L, n_genes, by = LOOM_CHUNK_GENES)
    gb <- cbind(gb, pmin(gb + LOOM_CHUNK_GENES - 1L, n_genes))
    n_par <- max(1L, min(n_workers(), floor(WORKER_MEM_BYTES / (5 * 8 * as.numeric(n_cells) * LOOM_CHUNK_GENES))))
    run_blocks(out, nrow(gb), n_par,
               function(m, i) methods::as(normalize_block(read_gene_slab(m, gb[i, 1], gb[i, 2])), "CsparseMatrix"),
               function(i, r) write_block(out, r, gb[i, 1], gb[i, 2], 1, n_cells))
  } else {
    # LogNormalize, RC, CLR within each cell: blocks of cells, every gene
    cs <- block_ranges(n_cells, in_mat$cell_unit, n_genes)
    n_par <- max(1L, min(n_workers(), floor(WORKER_MEM_BYTES / (5 * 8 * as.numeric(n_genes) * (cs[1, 2] - cs[1, 1] + 1)))))
    run_blocks(out, nrow(cs), n_par,
               function(m, k) methods::as(normalize_block(read_cells(m, cs[k, 1], cs[k, 2])), "CsparseMatrix"),
               function(k, r) write_block(out, r, 1, n_genes, cs[k, 1], cs[k, 2]))
  }

} else if (args$method == "SCTransform") {
  if (is.null(args$n_cells) && n_cells >= SCT_SUBSAMPLE_MIN_CELLS) {   # an explicit --n_cells is always obeyed
    args$n_cells <- SCT_SUBSAMPLE_CELLS   # Seurat's default; recorded in the run parameters (n_cells)
  }
  result$parameters <- list(loom_path = input_path, input_loom_path = args$input_meta, output_loom_path = args$output_meta, method = args$method, vst_flavor = args$vst_flavor, new_assay_name = args$new_assay_name, vars_to_regress = args$vars_to_regress, n_cells = args$n_cells, variable_features_n = args$variable_features_n, variable_features_rv_th = args$variable_features_rv_th, residual_features = args$residual_features, do_correct_umi = args$do_correct_umi, do_scale = args$do_scale, do_center = args$do_center, conserve_memory = args$conserve_memory, return_only_var_genes = args$return_only_var_genes, seed_use = args$seed_use)
  sct_streamable <- args$vst_flavor == "v2" && is.null(residual_from_loom) && !isTRUE(args$conserve_memory)
  if ((sct_streamable || n_cells >= SCT_STREAM_MIN_CELLS) && sct_streamed(out)) {
    # written by sct_streamed (block-wise: same values as Seurat's SCTransform in memory)
  } else {
    sct <- sct_in_memory()
    # Re-insert the zero-count cells dropped before SCTransform and the genes without residuals, as 0:
    # written in blocks of genes, every cell
    normalized_data <- sct$residuals
    if (nrow(normalized_data) != n_genes) warn_env$w <- c(warn_env$w, sct_missing_genes_note(nrow(normalized_data)))
    row_idx <- if (nrow(normalized_data) == n_genes) seq_len(n_genes) else match(gene_ids, rownames(normalized_data))
    col_idx <- match(cell_ids, colnames(normalized_data))
    have_c  <- which(!is.na(col_idx))
    gs <- block_ranges(n_genes, LOOM_CHUNK_GENES, n_cells)
    for (s in seq_len(nrow(gs))) {
      g0  <- gs[s, 1]; g1 <- gs[s, 2]
      blk <- matrix(0, nrow = g1 - g0 + 1, ncol = n_cells)
      ri  <- row_idx[g0:g1]
      have_r <- which(!is.na(ri))
      if (length(have_r) > 0 && length(have_c) > 0) blk[have_r, have_c] <- as.matrix(normalized_data[ri[have_r], col_idx[have_c], drop = FALSE])
      write_block(out, blk, g0, g1, 1, n_cells)
    }
    rm(sct, normalized_data)
  }
}
if (h5_in$is_valid) h5_in$close_all()

## ── Log transformation info ───────────────────────────────────────────────────

log_info <- seurat_log_info(args$method)
result$normalization$is_log_transformed <- log_info$is_log_transformed
result$normalization$log_type           <- log_info$log_type
result$normalization$log_base           <- log_info$log_base


## ── Append normalized layer into the input LOOM ──────────────────────────────

ret     <- open_loom_with_retry(input_path, mode = "a")
h5_loom <- ret$h5
result$wait_time <- result$wait_time + ret$wait_time

out_path_h5 <- sub("^/", "", args$output_meta)   # hdf5r does not use a leading slash
if (h5_loom$exists(out_path_h5)) {
  warn_env$w <- c(warn_env$w, paste0("Path '", args$output_meta, "' already exists in the LOOM file and will be overwritten."))
  # Split into parent group + dataset name and delete via the parent
  parts      <- Filter(nzchar, strsplit(out_path_h5, "/")[[1]])
  parent_grp <- if (length(parts) > 1) h5_loom[[paste(parts[-length(parts)], collapse = "/")]] else h5_loom
  parent_grp$link_delete(parts[length(parts)])
}
if (!h5_loom$exists("layers")) h5_loom$create_group("layers")

norm_size <- finish_output(out, h5_loom, out_path_h5)
h5_loom$close_all()
unlink(tmp_path)

# Metadata entry — mirrors the Metadata dataclass from parse_v8.py
result$metadata   <- c(result$metadata, list(list(
  name            = args$output_meta,
  on              = "EXPRESSION_MATRIX",
  type            = "NUMERIC",
  nber_cols       = as.integer(n_cells),
  nber_rows       = as.integer(n_genes),
  dataset_size    = norm_size,
  is_count_table  = as.integer(out$is_count),
  imported        = 0L
)))

## ── Emit output.json ─────────────────────────────────────────────────────────

if (length(warn_env$w) > 0) result$warnings <- as.list(unique(warn_env$w))

json_str <- toJSON(result, auto_unbox = TRUE, null = "null", na = "null", pretty = FALSE, digits = 7)
if (!is.null(args$output_dir)) writeLines(json_str, con = output_json_path) else cat(json_str, "\n")
