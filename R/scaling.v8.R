#!/usr/bin/env Rscript
# scaling.R — Scale scRNA-seq data from a LOOM file using Seurat v5.
#
# Reads a LOOM file (from parse.py or normalize.py), applies Seurat's ScaleData,
# appends the scaled layer directly into the input LOOM, and writes output.json.
# ScaleData works gene by gene, so it runs on blocks of genes (every cell), in parallel forked workers, and the
# matrix is never held whole: the values equal a whole-matrix run.
#
# Required packages: hdf5r, Seurat (>= 5.0), jsonlite, Matrix, optparse

## ── Phase 0: HELP (no library needed, runs instantly) ────────────────────────

local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE) # loom_lock.R first: it turns the HDF5 lock off before hdf5r loads
  source(file.path(if (length(f)) dirname(sub("^--file=", "", f[1])) else "/srv", "loom_lock.R")) })

HELP_TEXT <- "
Scaling Script — Seurat v5 backend

Reads a LOOM file, applies Seurat v5 ScaleData, appends the scaled layer
directly into the input LOOM file, and writes output.json.

Options:
  -f / --file        Input LOOM file.                                       [required]
  --input_meta       Path to the matrix to scale inside the LOOM file.      [required]
                       Examples: /layers/normalized   /layers/normalized_ln
  --output_meta      Path where the scaled matrix will be appended in        [required]
                     the LOOM file. Must be under /layers/.
                       Examples: /layers/scaled   /layers/scaled_1_toto
  --method           Scaling method: ScaleData                               [required]
  -o / --output_dir  Output folder for output.json. [optional, default: input dir]
  --assay            Seurat assay name.              [default: RNA]

  ── ScaleData parameters (defaults match Seurat v5 ScaleData) ────────────────────
  --do_scale         Divide each gene by its standard deviation.            [default: TRUE]
  --do_center        Center each gene to mean zero.                         [default: TRUE]
  --scale_max        Max value after scaling (clips values above this).     [default: 10]
  --vars_to_regress  Comma-separated /col_attrs/ LOOM paths to regress out
                       (e.g. '/col_attrs/percent_mt,/col_attrs/nCount_RNA'). [default: NULL]
  --features         Path to a LOOM /row_attrs/ dataset with 0/1 flags
                       identifying which genes to scale (NULL = all genes).  [default: NULL]
                       Example: /row_attrs/hvg_norm_ln_vst
  --block_size       Number of genes processed per block (memory control).  [default: 1000]

  --help             Show this message and exit.

Output JSON scaling block:
  tool          str  — always 'Seurat'
  tool_version  str  — installed Seurat version
  do_scale      bool — whether standard-deviation scaling was applied
  do_center     bool — whether mean-centering was applied
  scale_max     num  — clip threshold (null if do_scale is FALSE)

Output JSON metadata entry (mirrors parse_v8.py Metadata dataclass):
  name            str  — LOOM-internal path of the scaled layer (= --output_meta)
  on              str  — always 'EXPRESSION_MATRIX'
  type            str  — always 'NUMERIC'
  nber_cols       int  — number of cells
  nber_rows       int  — number of genes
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

## Constants (matching parse_v8 / normalize conventions)
LOOM_CHUNK_GENES <- 64L
LOOM_CHUNK_CELLS <- 64L
LOOM_GZIP_LEVEL  <- 2L
LOOM_DTYPE       <- "float64"  # on-disk precision: "float32" or "float64"
OUTPUT_JSON_NAME <- "output.json"
BLOCK_BYTES      <- 256 * 1024^2  # target size of one dense double block: the matrix is read and written block by block
MAX_WORKERS      <- 16L           # forked workers scaling blocks of genes in parallel
WORKER_MEM_BYTES <- 24 * 1024^3   # RAM for the dense blocks of one batch (about 5 block copies per worker)

CELL_ID_PATH <- "col_attrs/CellID"
GENE_ID_PATH <- "row_attrs/_StableID"

## CLI option list
option_list <- list(
  # Core I/O — -f, --input_meta, --output_meta, --method are mandatory (validated below)
  make_option(c("-f", "--file"),         type = "character", default = NULL,   help = "Input LOOM file. [required]"),
  make_option(c("-o", "--output_dir"),   type = "character", default = NULL,   help = "Output folder. [optional, default: input dir]"),
  make_option("--input_meta",            type = "character", default = NULL,   help = "Path to scale inside the LOOM (e.g. /layers/normalized). [required]"),
  make_option("--output_meta",           type = "character", default = NULL,   help = "Path for scaled output inside the LOOM (must be under /layers/). [required]"),
  make_option("--method",                type = "character", default = NULL,   help = "Scaling method: ScaleData. [required]"),
  make_option("--assay",                 type = "character", default = "RNA",  help = "Seurat assay name. [default: RNA]"),

  # ── ScaleData parameters (defaults match Seurat v5 ScaleData) ────────────────────────
  make_option("--do_scale",        type = "logical",   default = TRUE,   help = "[ScaleData] Divide by standard deviation. [default: TRUE]"),
  make_option("--do_center",       type = "logical",   default = TRUE,   help = "[ScaleData] Center to mean zero. [default: TRUE]"),
  make_option("--scale_max",       type = "double",    default = 10.0,   help = "[ScaleData] Clip values above this threshold after scaling. [default: 10]"),
  make_option("--vars_to_regress", type = "character", default = NULL,   help = "[ScaleData] Comma-separated /col_attrs/ LOOM paths to regress out. [default: NULL]"),
  make_option("--features",        type = "character", default = NULL,   help = "[ScaleData] /row_attrs/ LOOM path with 0/1 flags (NULL = all genes). [default: NULL]"),
  make_option("--block_size",      type = "integer",   default = 1000L,  help = "[ScaleData] Genes processed per block. [default: 1000]")
)

parser <- OptionParser(option_list = option_list, add_help_option = FALSE, description = "Scale a scRNA-seq LOOM file using Seurat v5.")
args   <- parse_args(parser)

## Validate mandatory arguments
if (is.null(args$file))        ErrorJSON("Missing required argument -f (input LOOM file).")
if (is.null(args$input_meta))  ErrorJSON("Missing required argument --input_meta (LOOM-internal path, e.g. /layers/normalized).")
if (is.null(args$output_meta)) ErrorJSON("Missing required argument --output_meta (LOOM-internal output path, e.g. /layers/scaled_1_toto).")
if (is.null(args$method))      ErrorJSON("Missing required argument --method.")

valid_methods <- c("ScaleData")
if (!args$method %in% valid_methods) ErrorJSON(paste0("Unknown method '", args$method, "'. Valid: ", paste(valid_methods, collapse = ", "), "."))
if (!startsWith(args$output_meta, "/layers/")) ErrorJSON(paste0("--output_meta must be a path under /layers/ (e.g. /layers/scaled_1_toto), got: '", args$output_meta, "'."))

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

output_close <- function(out) {
  # Close the scratch file before forking workers (a forked process must not hold an HDF5 file open for writing)
  if (out$h5$is_valid) out$h5$close_all()
}

output_open <- function(out) {
  if (!out$h5$is_valid) { out$h5 <- H5File$new(out$path, mode = "r+"); out$ds <- out$h5[["layer"]] }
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
  parameters = list(),
  scaling    = list(tool = "Seurat", tool_version = seurat_version, do_scale = args$do_scale, do_center = args$do_center, scale_max = if (args$do_scale) args$scale_max else NULL),
  metadata   = list(),
  wait_time  = 0L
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

# Values of one --vars_to_regress cell metadata, as Seurat's regression (lm) needs them: numbers stay numeric, text (batch,
# sample, condition, ...) becomes a factor. as.numeric() on text gave only NA, and lm failed with "0 (non-NA) cases".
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

# Read vars_to_regress metadata from LOOM (comma-separated /col_attrs/ paths)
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

# Read features flags from LOOM (/row_attrs/ 0/1 path, same interface as PCA)
features_from_loom <- NULL
if (!is.null(args$features)) {
  feat_h5 <- sub("^/", "", args$features)
  if (!h5_in$exists(feat_h5)) ErrorJSON(paste0("--features path '", args$features, "' not found in LOOM file."))
  feat_flags <- as.integer(h5_in[[feat_h5]][])
  if (length(feat_flags) != n_genes) ErrorJSON(paste0("--features dataset length (", length(feat_flags), ") does not match number of genes (", n_genes, ")."))
  features_from_loom <- gene_ids[feat_flags == 1L]
  if (length(features_from_loom) == 0L) ErrorJSON("No genes selected by --features (all flags are 0).")
}

## ── Apply scaling block by block (capture Seurat warnings into warn_env) ─────

capture_warnings <- function(expr) {
  withCallingHandlers(expr, warning = function(w) {
    warn_env$w <- c(warn_env$w, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
}

vars_to_regress_vec <- if (!is.null(vars_meta)) names(vars_meta) else NULL
features_vec        <- if (!is.null(features_from_loom)) features_from_loom else gene_ids
# Regression variables as ScaleData.Seurat passes them (object[[vars]]): one column per variable, cell names as row names
latent_data         <- if (!is.null(vars_meta)) data.frame(vars_meta, row.names = cell_ids, check.names = FALSE) else NULL

result$parameters <- list(
  loom_path        = input_path,
  input_loom_path  = args$input_meta,
  output_loom_path = args$output_meta,
  method           = args$method,
  do_scale         = args$do_scale,
  do_center        = args$do_center,
  scale_max        = if (args$do_scale) args$scale_max else NULL,
  vars_to_regress  = args$vars_to_regress,
  features         = args$features,
  block_size       = args$block_size
)

# Seurat's ScaleData on one block of genes x every cell (ScaleData.default, as ScaleData.StdAssay calls it on the data
# layer): centering, scaling, clipping and the regression are per gene, so each block gives the whole-matrix values.
# Blocks are one output chunk row (64 genes). Forked workers each read and scale one block (run_blocks); the parent
# writes the blocks in order, one batch while the next batch is computed.
# Genes outside --features are not written: they read as 0, the layer's fill value.
n_workers <- function() {
  omp <- suppressWarnings(as.integer(Sys.getenv("OMP_NUM_THREADS")))
  max(1L, min(MAX_WORKERS, parallelly::availableCores(), if (is.na(omp)) MAX_WORKERS else omp))
}

scale_block <- function(m, g0, g1) {
  # Scaled genes g0..g1 (every cell) as a dense cells x genes matrix, genes outside --features left 0
  rows <- which(scaled_gene[g0:g1])
  blk  <- as.matrix(read_gene_slab(m, g0, g1)[rows, , drop = FALSE])
  dimnames(blk) <- list(gene_ids[g0 + rows - 1], cell_ids)
  scaled <- capture_warnings(suppressMessages(ScaleData(
    object          = blk,
    features        = rownames(blk),
    vars.to.regress = vars_to_regress_vec,
    latent.data     = latent_data,
    do.scale        = args$do_scale,
    do.center       = args$do_center,
    scale.max       = args$scale_max,
    block.size      = args$block_size,
    verbose         = FALSE
  )))
  rm(blk)
  if (length(rows) < g1 - g0 + 1) {
    full <- matrix(0, nrow = g1 - g0 + 1, ncol = n_cells)
    full[rows, ] <- scaled
    scaled <- full
  }
  dimnames(scaled) <- NULL
  storage.mode(scaled) <- "double"
  list(is_count = all(scaled %% 1 == 0), x = t(scaled))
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

scaled_gene <- gene_ids %in% features_vec
tmp_path    <- tempfile(pattern = ".scaling_", tmpdir = out_dir, fileext = ".h5")
out         <- open_output(tmp_path, n_genes, n_cells)
h5_in$close_all()
output_close(out)
gb <- seq(1L, n_genes, by = LOOM_CHUNK_GENES)
gb <- cbind(gb, pmin(gb + LOOM_CHUNK_GENES - 1L, n_genes))   # 64-gene blocks (output chunk rows)
gb <- gb[vapply(seq_len(nrow(gb)), function(i) any(scaled_gene[gb[i, 1]:gb[i, 2]]), logical(1)), , drop = FALSE]
n_par <- max(1L, min(n_workers(), floor(WORKER_MEM_BYTES / (5 * 8 * as.numeric(n_cells) * LOOM_CHUNK_GENES))))
run_blocks(out, nrow(gb), n_par,
           function(m, i) scale_block(m, gb[i, 1], gb[i, 2]),
           function(i, r) {
             out$is_count <- out$is_count && r$is_count
             out$ds[1:n_cells, gb[i, 1]:gb[i, 2]] <- r$x
           })

n_scaled <- sum(scaled_gene)
if (n_scaled != n_genes) {
  warn_env$w <- c(warn_env$w, paste0("Scaled values are written for the ", format(n_scaled, big.mark = ","), " genes of ", args$features,
                                     ", as Seurat does; the other ", format(n_genes - n_scaled, big.mark = ","), " genes are 0 in this layer. ",
                                     "Use it for PCA; for gene plots, heatmaps or module scores, use a log-normalized matrix."))
  result$scaling$n_features <- as.integer(n_scaled)
}

## ── Append scaled layer into the input LOOM ──────────────────────────────────

ret     <- open_loom_with_retry(input_path, mode = "a")
h5_loom <- ret$h5
result$wait_time <- result$wait_time + ret$wait_time

out_path_h5 <- sub("^/", "", args$output_meta)   # hdf5r does not use a leading slash
if (h5_loom$exists(out_path_h5)) {
  warn_env$w <- c(warn_env$w, paste0("Path '", args$output_meta, "' already exists in the LOOM file and will be overwritten."))
  parts      <- Filter(nzchar, strsplit(out_path_h5, "/")[[1]])
  parent_grp <- if (length(parts) > 1) h5_loom[[paste(parts[-length(parts)], collapse = "/")]] else h5_loom
  parent_grp$link_delete(parts[length(parts)])
}
if (!h5_loom$exists("layers")) h5_loom$create_group("layers")

scaled_size <- finish_output(out, h5_loom, out_path_h5)
h5_loom$close_all()
unlink(tmp_path)

# Metadata entry — mirrors the Metadata dataclass from parse_v8.py
result$metadata <- c(result$metadata, list(list(
  name           = args$output_meta,
  on             = "EXPRESSION_MATRIX",
  type           = "NUMERIC",
  nber_cols      = as.integer(n_cells),
  nber_rows      = as.integer(n_genes),
  dataset_size   = scaled_size,
  is_count_table = as.integer(out$is_count),
  imported       = 0L
)))

## ── Emit output.json ─────────────────────────────────────────────────────────

if (length(warn_env$w) > 0) result$warnings <- as.list(unique(warn_env$w))

json_str <- toJSON(result, auto_unbox = TRUE, null = "null", na = "null", pretty = FALSE, digits = 7)
if (!is.null(args$output_dir)) writeLines(json_str, con = output_json_path) else cat(json_str, "\n")
