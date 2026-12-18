#!/usr/bin/env Rscript
# tsne.R — t-SNE on scRNA-seq data from a LOOM file using Seurat v5.
#
# Reads PCA cell embeddings from a LOOM file, runs t-SNE, appends the t-SNE
# cell embeddings into the input LOOM, and writes output.json.
#
# Required packages: hdf5r, Seurat (>= 5.0), jsonlite, Matrix, optparse

## ── Phase 0: HELP (no library needed, runs instantly) ────────────────────────

local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE) # loom_lock.R first: it turns the HDF5 lock off before hdf5r loads
  source(file.path(if (length(f)) dirname(sub("^--file=", "", f[1])) else "/srv", "loom_lock.R")) })

HELP_TEXT <- "
t-SNE Script — Seurat v5 backend

Reads PCA cell embeddings from a LOOM file, runs Seurat v5 RunTSNE, appends
t-SNE embeddings directly into the input LOOM file, and writes output.json.
From 100,000 cells on, runs FFT-accelerated t-SNE (openTSNE, FIt-SNE algorithm,
through tsne_fft.py next to this script) instead, which computes at most 2 dimensions.

Options:
  -f / --file        Input LOOM file.                                       [required]
  --input_meta       Path to the PCA cell embeddings inside the LOOM.       [required]
                       Example: /col_attrs/pca_R_scaled_ln
  --output_meta      Path where t-SNE embeddings (cells x n_components) are [required]
                     stored in the LOOM file.
                       Example: /col_attrs/tsne_R_scaled_ln
  --method           t-SNE method: RunTSNE                                  [required]
  -o / --output_dir  Output folder for output.json.
                     [optional, default: stdout]
  --assay            Seurat assay name.              [default: RNA]

  -- RunTSNE parameters (defaults match Seurat v5 RunTSNE) ────────────────────────
  --n_dims           Number of PCA dimensions to use.   [default: all available]
  --n_components     Number of t-SNE dimensions.        [default: 2]
  --perplexity       t-SNE perplexity.                  [default: 30]
  --seed_use         Random seed.                        [default: 42]

  --help             Show this message and exit.

Output JSON tsne block:
  tool          str  — always 'Seurat'
  tool_version  str  — installed Seurat version
  n_components  int  — number of t-SNE dimensions
  n_dims        int  — number of PCA dimensions used
  perplexity    num  — perplexity parameter

Output JSON metadata entry:
  name          str  — LOOM-internal path of t-SNE embeddings (= --output_meta)
  on            str  — always 'CELL'
  type          str  — always 'NUMERIC'
  nber_rows     int  — number of t-SNE dimensions
  nber_cols     int  — number of cells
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
LOOM_CHUNK_GENES <- 64L
LOOM_CHUNK_CELLS <- 64L
LOOM_GZIP_LEVEL  <- 2L
LOOM_DTYPE       <- "float64"  # on-disk precision: "float32" or "float64"
OUTPUT_JSON_NAME <- "output.json"

CELL_ID_PATH <- "col_attrs/CellID"
GENE_ID_PATH <- "row_attrs/_StableID"

TSNE_FFT_MIN_CELLS      <- 100000L  # from this many cells on, FFT-accelerated t-SNE (tsne_fft.py), as in tsne.v8.py
TSNE_FFT_MAX_COMPONENTS <- 2L       # the FFT gradient exists for 1 or 2 dimensions
# tsne_fft.py sits next to this script (/srv in the image).
SCRIPT_FILE     <- sub("^--file=", "", grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)[1])
TSNE_FFT_HELPER <- file.path(dirname(normalizePath(SCRIPT_FILE, mustWork = FALSE)), "tsne_fft.py")

## CLI
option_list <- list(
  make_option(c("-f", "--file"),       type = "character", default = NULL,  help = "Input LOOM file. [required]"),
  make_option(c("-o", "--output_dir"), type = "character", default = NULL,  help = "Output folder. [optional, default: stdout]"),
  make_option("--input_meta",          type = "character", default = NULL,  help = "Path to PCA cell embeddings (e.g. /col_attrs/pca_R_scaled_ln). [required]"),
  make_option("--output_meta",         type = "character", default = NULL,  help = "Path for t-SNE embeddings (e.g. /col_attrs/tsne_R_scaled_ln). [required]"),
  make_option("--method",              type = "character", default = NULL,  help = "t-SNE method: RunTSNE. [required]"),
  make_option("--assay",               type = "character", default = "RNA", help = "Seurat assay name. [default: RNA]"),
  make_option("--n_dims",              type = "integer",   default = NULL,  help = "[RunTSNE] PCA dims to use (NULL = all). [default: NULL]"),
  make_option("--n_components",        type = "integer",   default = 2L,    help = "[RunTSNE] t-SNE dimensions. [default: 2]"),
  make_option("--perplexity",          type = "double",    default = 30.0,  help = "[RunTSNE] Perplexity. [default: 30]"),
  make_option("--seed_use",            type = "integer",   default = 42L,   help = "[RunTSNE] Random seed. [default: 42]")
)

parser <- OptionParser(option_list = option_list, add_help_option = FALSE)
args   <- parse_args(parser)

if (is.null(args$file))        ErrorJSON("Missing required argument -f.")
if (is.null(args$input_meta))  ErrorJSON("Missing required argument --input_meta.")
if (is.null(args$output_meta)) ErrorJSON("Missing required argument --output_meta.")
if (is.null(args$method))      ErrorJSON("Missing required argument --method.")

valid_methods <- c("RunTSNE")
if (!args$method %in% valid_methods) ErrorJSON(paste0("Unknown method '", args$method, "'. Valid: ", paste(valid_methods, collapse = ", "), "."))
if (!startsWith(args$output_meta, "/")) ErrorJSON(paste0("--output_meta must start with / (e.g. /col_attrs/tsne), got: '", args$output_meta, "'."))

input_path <- normalizePath(args$file, mustWork = FALSE)
if (!file.exists(input_path)) ErrorJSON(paste0("Input LOOM file not found: ", args$file))

out_dir          <- if (!is.null(args$output_dir)) normalizePath(args$output_dir, mustWork = FALSE) else NULL
if (!is.null(out_dir)) dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
output_json_path <- if (!is.null(out_dir)) file.path(out_dir, OUTPUT_JSON_NAME) else NULL

## ── Phase 2: heavy imports ────────────────────────────────────────────────────

suppressPackageStartupMessages({
  library(hdf5r)
  library(Matrix)
  library(Seurat)
})

seurat_version <- tryCatch(as.character(packageVersion("Seurat")), error = function(e) "0.0.0")
if (numeric_version(seurat_version) < numeric_version("5.0.0")) ErrorJSON(paste0("Seurat v5 required (found v", seurat_version, ")."))

## ── LOOM helpers ──────────────────────────────────────────────────────────────

write_2d_dataset <- function(h5, path, mat, dim1, dim2) {
  chunk1 <- min(dim1, LOOM_CHUNK_CELLS)
  chunk2 <- min(dim2, LOOM_CHUNK_GENES)
  dtype  <- if (LOOM_DTYPE == "float64") h5types$H5T_IEEE_F64LE else h5types$H5T_IEEE_F32LE
  parts  <- Filter(nzchar, strsplit(path, "/")[[1]])
  if (length(parts) > 1) {
    grp <- paste(parts[-length(parts)], collapse = "/")
    if (!h5$exists(grp)) h5$create_group(grp)
  }
  if (h5$exists(path)) {
    pg <- if (length(parts) > 1) h5[[paste(parts[-length(parts)], collapse = "/")]] else h5
    pg$link_delete(parts[length(parts)])
  }
  ds <- h5$create_dataset(name = path, dtype = dtype, dims = c(dim2, dim1),
                           chunk_dims = c(chunk2, chunk1), gzip_level = LOOM_GZIP_LEVEL)
  ds[1:dim2, 1:dim1] <- matrix(as.numeric(t(mat)), nrow = dim2, ncol = dim1)
  invisible(ds$get_storage_size())
}

## ── FFT-accelerated t-SNE helper ─────────────────────────────────────────────
# Runs tsne_fft.py (openTSNE) on a float64 file of the embedding (column-major), reads the result back the same way.
run_fft_tsne <- function(emb, n_components, perplexity, seed, tmp_dir) {
  in_f  <- tempfile("tsne_fft_in_",  tmpdir = tmp_dir, fileext = ".f64")
  out_f <- tempfile("tsne_fft_out_", tmpdir = tmp_dir, fileext = ".f64")
  err_f <- tempfile("tsne_fft_err_", tmpdir = tmp_dir, fileext = ".txt")
  writeBin(as.vector(emb), in_f, size = 8L, endian = "little")
  out <- suppressWarnings(system2("python3", c(
    shQuote(TSNE_FFT_HELPER), "--input", shQuote(in_f), "--n_cells", nrow(emb), "--n_dims", ncol(emb),
    "--output", shQuote(out_f), "--n_components", n_components, "--perplexity", perplexity,
    "--random_state", seed, "--learning_rate", "auto", "--initialization", "pca"), stdout = TRUE, stderr = err_f))
  status <- attr(out, "status")
  err    <- if (file.exists(err_f)) readLines(err_f, warn = FALSE) else character(0)
  if (!is.null(status) && status != 0) {
    unlink(c(in_f, out_f, err_f))
    ErrorJSON(paste0("FFT-accelerated t-SNE (openTSNE) failed: ", if (length(err)) tail(err, 1) else paste("exit status", status)))
  }
  vals <- readBin(out_f, what = "double", n = nrow(emb) * n_components, size = 8L, endian = "little")
  unlink(c(in_f, out_f, err_f))
  if (length(vals) != nrow(emb) * n_components)
    ErrorJSON(paste0("FFT-accelerated t-SNE (openTSNE) returned ", length(vals), " values, expected ", nrow(emb) * n_components, "."))
  list(embedding      = matrix(vals, nrow = nrow(emb), ncol = n_components),
       implementation = if (length(out)) tail(out, 1) else "openTSNE")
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
  tsne       = list(tool = "Seurat", tool_version = seurat_version,
                    n_components = args$n_components, n_dims = -1L,
                    perplexity = args$perplexity),
  metadata   = list(),
  wait_time  = 0L
)

## ── Read PCA cell embeddings from LOOM ───────────────────────────────────────

ret   <- open_loom_with_retry(input_path, mode = "r")
h5_in <- ret$h5
result$wait_time <- result$wait_time + ret$wait_time

src_path <- sub("^/", "", args$input_meta)
if (!h5_in$exists(src_path)) ErrorJSON(paste0("Source path '", args$input_meta, "' not found in LOOM file."))

src_ds   <- h5_in[[src_path]]
# A 1-D dataset (one value per cell, e.g. a numeric cell annotation) is not a dimension reduction; [,] on it
# fails with hdf5r's "Number of arguments not equal to number of dimensions: 2 vs. 1".
if (length(src_ds$dims) != 2L)
  ErrorJSON(paste0("Input '", args$input_meta, "' holds one value per cell, not a dimension reduction. t-SNE needs ",
                   "cells x components, such as a PCA output: run PCA and select its output as input."))
raw_emb  <- src_ds[,]
ca_len   <- h5_in[[CELL_ID_PATH]]$dims
cell_ids <- as.character(h5_in[[CELL_ID_PATH]][])
h5_in$close_all()

# Orientation: v8 writers store embeddings as (n_cells x k) on disk, which hdf5r reads as (k x n_cells).
# Test that layout first so a square embedding (k == n_cells) is not used transposed.
if (ncol(raw_emb) == ca_len) {
  emb_cxp <- t(raw_emb)       # standard layout: transpose to cells x pcs
} else if (nrow(raw_emb) == ca_len) {
  emb_cxp <- raw_emb          # legacy layout: already cells x pcs
} else {
  ErrorJSON(paste0("Embedding dims (", nrow(raw_emb), " x ", ncol(raw_emb), ") do not match the number of cells (", ca_len, ")."))
}
n_cells <- nrow(emb_cxp)
n_pcs   <- ncol(emb_cxp)
rownames(emb_cxp) <- cell_ids
colnames(emb_cxp) <- paste0("PC_", seq_len(n_pcs))

# Resolve n_dims
n_dims <- if (!is.null(args$n_dims)) min(args$n_dims, n_pcs) else n_pcs
if (!is.null(args$n_dims) && args$n_dims > n_pcs) {
  warn_env$w <- c(warn_env$w, paste0("--n_dims (", args$n_dims, ") exceeds available PCs (", n_pcs, "); using all ", n_pcs, "."))
}

# Perplexity must be less than n_cells / 3
max_perplexity <- floor((n_cells - 1) / 3)
if (args$perplexity >= max_perplexity) {
  warn_env$w   <- c(warn_env$w, paste0("perplexity (", args$perplexity, ") capped to ", max_perplexity, " (must be < n_cells/3)."))
  args$perplexity <- as.double(max_perplexity)
}

result$parameters <- list(
  loom_path        = input_path,
  input_loom_path  = args$input_meta,
  output_loom_path = args$output_meta,
  method           = args$method,
  n_dims           = n_dims,
  n_components     = args$n_components,
  perplexity       = args$perplexity,
  seed_use         = args$seed_use
)
result$tsne$n_dims     <- n_dims
result$tsne$perplexity <- args$perplexity

if (n_cells >= TSNE_FFT_MIN_CELLS) {

  ## ── FFT-accelerated t-SNE (openTSNE) ──────────────────────────────────────
  # Rtsne (Barnes-Hut, one thread) takes too long here. Same perplexity, seed and 1,000 iterations; learning rate
  # n / 12 and PCA initialisation (FIt-SNE's defaults, as RunTSNE(tsne.method = "FIt-SNE") uses them) instead of
  # Rtsne's fixed eta = 200 and random start, which converge poorly on large datasets (Belkina et al. 2019,
  # Kobak & Berens 2019).
  if (args$n_components > TSNE_FFT_MAX_COMPONENTS)
    ErrorJSON(paste0("From ", format(TSNE_FFT_MIN_CELLS, big.mark = ","), " cells on, t-SNE runs FFT-accelerated, which ",
                     "computes at most ", TSNE_FFT_MAX_COMPONENTS, " dimensions; this dataset has ",
                     format(n_cells, big.mark = ","), " cells. Set the number of dimensions to ", TSNE_FFT_MAX_COMPONENTS,
                     ", or use UMAP for more."))
  fft <- run_fft_tsne(emb_cxp[, seq_len(n_dims), drop = FALSE], args$n_components, args$perplexity, args$seed_use,
                      tmp_dir = if (!is.null(out_dir)) out_dir else tempdir())
  tsne_embeddings <- fft$embedding
  result$tsne$implementation <- fft$implementation
  warn_env$w <- c(warn_env$w, paste0(format(n_cells, big.mark = ","), " cells: t-SNE ran FFT-accelerated (openTSNE, ",
                                     "FIt-SNE algorithm) instead of Barnes-Hut (Rtsne), as for every dataset from ",
                                     format(TSNE_FFT_MIN_CELLS, big.mark = ","), " cells on."))

} else {

  ## ── Create Seurat object with PCA reduction and run t-SNE ──────────────────

  fake_counts <- Matrix::Matrix(0, nrow = 1L, ncol = n_cells, sparse = TRUE,
                                 dimnames = list("dummy_gene", cell_ids))
  seurat_obj  <- suppressWarnings(CreateSeuratObject(counts = fake_counts, assay = args$assay, project = "tsne_r"))

  seurat_obj[["pca"]] <- CreateDimReducObject(
    embeddings = emb_cxp,
    key        = "PC_",
    assay      = args$assay
  )

  seurat_obj <- capture_warnings(suppressMessages(RunTSNE(
    seurat_obj,
    reduction    = "pca",
    dims         = seq_len(n_dims),
    dim.embed    = args$n_components,
    perplexity   = args$perplexity,
    seed.use     = args$seed_use,
    verbose      = FALSE
  )))

  tsne_embeddings <- Embeddings(seurat_obj, reduction = "tsne")   # (n_cells x n_components)
}

## ── Append t-SNE embeddings into the LOOM ────────────────────────────────────

ret     <- open_loom_with_retry(input_path, mode = "a")
h5_loom <- ret$h5
result$wait_time <- result$wait_time + ret$wait_time

out_path_h5 <- sub("^/", "", args$output_meta)
if (h5_loom$exists(out_path_h5)) {
  warn_env$w <- c(warn_env$w, paste0("Path '", args$output_meta, "' already exists and will be overwritten."))
}
size_tsne <- write_2d_dataset(h5_loom, out_path_h5, tsne_embeddings, n_cells, args$n_components)
h5_loom$close_all()

## ── Metadata + JSON ──────────────────────────────────────────────────────────

result$metadata <- list(list(
  name         = args$output_meta,
  on           = "CELL",
  type         = "NUMERIC",
  nber_rows    = as.integer(args$n_components),
  nber_cols    = as.integer(n_cells),
  dataset_size = as.integer(size_tsne),
  imported     = 0L
))

if (length(warn_env$w) > 0) result$warnings <- as.list(warn_env$w)

json_str <- toJSON(result, auto_unbox = TRUE, null = "null", na = "null", pretty = FALSE, digits = 7)
if (!is.null(output_json_path)) writeLines(json_str, con = output_json_path) else cat(json_str, "\n")