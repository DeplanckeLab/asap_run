#!/usr/bin/env Rscript
# integration.v8.R — Integrate N LOOM files into a single LOOM (v8 pipeline).
#
# Self-contained except for loom_lock.R (file locks shared by the v8 R scripts). R counterpart to
# integration.v8.py.
#
# Workflow:
#   1. Read N input LOOM files (each produced by parse.v8.py).
#   2. Restrict to common genes, matched on /row_attrs/Accession (Ensembl IDs) or, for genes not in the DB
#      (Accession "__unknown"), on /row_attrs/Original_Gene. Rows of one input that share a gene are summed.
#   3. Concatenate cells across files.
#   4. Transfer/merge metadata:
#        - per-cell /col_attrs/* from the UNION of inputs are concatenated across cells;
#          absent values in any input are filled with typed missing values
#        - per-gene /row_attrs/* are taken from the first input carrying that key,
#          at the first row of each common gene
#        - metadata that parse.v8.py recomputes is omitted to avoid stale fields
#   5. Run the integration method; for corrected methods store the embedding under /col_attrs/.
#   6. Write a new LOOM file and emit a minimal output.json.
#
# Memory: harmony and uncorrected keep the merged counts on disk (BPCells matrix in a temporary folder of the run
# directory) and hold only the log-normalized variable genes in RAM, so they scale to about a million cells (harmony on
# synthetic data, 30,000 genes: 2 x 100k cells in 18 min and 4 GB, against 59 min and 37 GB with the whole matrix in RAM;
# 1.07 million cells in 79 min and 12 GB, half of it writing the output matrix). The result is the same (same matrix and
# variable genes; PCs equal up to sign, harmony components correlated at 0.99 or more). Exact cca and rpca need every cell
# in memory and their anchor search is single-threaded (CCA compares every cell of one batch with every cell of the
# other): up to ANCHOR_EXACT_MAX_CELLS cells they run exactly; above, on a sketch (Seurat v5: SketchData by leverage score,
# SKETCH_CELLS_PER_BATCH cells per batch, IntegrateLayers on the sketch, ProjectIntegration of every cell; Hao et al.
# 2024, Nat Biotechnol 42:293), with the counts on disk. scvi keeps the counts on disk as harmony, exports the raw counts
# of the variable genes and trains scVI in integration_scvi.v8.py (its own Python environment in the image).
#
# The output LOOM is meant to be re-parsed by parse.v8.py, which recomputes all
# heavy statistics and transfers the metadata we wrote. This script does NOT
# compute those stats.
#
# Required packages: hdf5r, optparse, jsonlite, Matrix, Seurat
#   + BPCells (harmony, uncorrected, scvi, sketched cca / rpca) + harmony (for --method harmony)
# Seurat v5 IntegrateLayers is used for --method cca / rpca; integration_scvi.v8.py (next to this script) for scvi.

## ── Phase 0: HELP ─────────────────────────────────────────────────────────────

local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE) # loom_lock.R first: it turns the HDF5 lock off before hdf5r loads
  source(file.path(if (length(f)) dirname(sub("^--file=", "", f[1])) else "/srv", "loom_lock.R")) })
# Folder of this script (/srv in the image, or a mounted copy): integration_scvi.v8.py sits next to it.
script_dir <- local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(f)) dirname(normalizePath(sub("^--file=", "", f[1]))) else "/srv" })

HELP_TEXT <- "
Integration Script (single-cell) — Seurat backend

Reads N LOOM files (parsed via parse.v8.py), restricts to common genes (Ensembl
ID, or original identifier for genes not in the database; rows of one file that
share a gene are summed), concatenates cells, transfers metadata, runs
integration, and writes a new LOOM intended to be re-parsed by parse.v8.py
(which recomputes all heavy statistics).

Options:
  --input_looms       Comma-separated list of input LOOM file paths.        [required]
  --batch_paths       Comma-separated list of /col_attrs/<batch> paths,     [optional]
                        or 'null' per loom (then each loom becomes its own batch).
  --output_path       Output LOOM file path.                                [required]
  -o / --output_dir   Output folder for output.json. [optional, default: stdout]
  --method            Integration method: harmony | cca | rpca | uncorrected. [required]
                        harmony     : harmony batch correction in PCA space
                        cca         : Seurat v5 CCAIntegration (via IntegrateLayers)
                        rpca        : Seurat v5 RPCAIntegration (via IntegrateLayers)
                        uncorrected : naive concatenation (no batch correction)
                        scvi        : scVI latent space (scvi-tools, CPU; integration_scvi.v8.py)
                      cca / rpca above ANCHOR_EXACT_MAX_CELLS cells run on a sketch of the cells (see Memory above).
  --n_pcs             Number of principal components.                       [default: 50]
                        Used by: harmony, cca, rpca, scvi (its PCA). Ignored for 'uncorrected'.
  --n_top_genes       Number of highly variable genes.                      [default: 2000]
                        Used by: harmony, cca, rpca, scvi. Ignored for 'uncorrected'.
  --seed              Random seed.                                          [default: 42]
  --convergence_plot  Path for the Harmony convergence PNG (harmony only).  [optional]

  --help              Show this message and exit.

Mandatory parameters: --input_looms, --output_path, --method
"

argv <- commandArgs(trailingOnly = TRUE)
if (length(argv) == 0 || "--help" %in% argv || "-h" %in% argv) { cat(HELP_TEXT); quit(save = "no", status = 0) }

## ── Phase 1: minimal imports ─────────────────────────────────────────────────

suppressPackageStartupMessages({ library(optparse); library(jsonlite) })

# Temporary folders (on-disk BPCells matrices) removed on exit, including on error.
tmp_dirs <- new.env(parent = emptyenv()); tmp_dirs$paths <- character(0)
cleanup_tmp_dirs <- function() { for (d in tmp_dirs$paths) unlink(d, recursive = TRUE); tmp_dirs$paths <- character(0) }
# An unexpected R error (message already printed) must not leave the temporary matrices behind.
options(error = function() { cleanup_tmp_dirs(); quit(save = "no", status = 1) })

ErrorJSON <- function(message, output_path = NULL) {
  cleanup_tmp_dirs()
  payload  <- list(displayed_error = message)
  json_str <- toJSON(payload, auto_unbox = TRUE)
  if (!is.null(output_path)) writeLines(json_str, con = output_path) else cat(json_str, "\n")
  quit(save = "no", status = 1)
}

OUTPUT_JSON_NAME <- "output.json"
LOOM_CHUNK_GENES <- 1024L
LOOM_CHUNK_CELLS <- 1024L
LOOM_GZIP_LEVEL  <- 4L
VALID_METHODS    <- c("harmony", "cca", "rpca", "uncorrected", "scvi")
# harmony, uncorrected and scvi keep the merged counts on disk (BPCells); exact cca and rpca need them in RAM.
ON_DISK_METHODS  <- c("harmony", "uncorrected", "scvi")
# cca / rpca above this many cells: sketch-based (counts on disk), SKETCH_CELLS_PER_BATCH cells per batch. At 50,000
# cells (2 batches, 16 CPUs) exact CCA took 57 min / 13.3 GB and exact RPCA 12.5 min / 11.8 GB; the sketch 9 min /
# 3.0 GB and 8 min / 3.3 GB, with the same cell-type separation and as good or better batch mixing.
ANCHOR_EXACT_MAX_CELLS <- local({ v <- suppressWarnings(as.integer(Sys.getenv("ASAP_ANCHOR_EXACT_MAX_CELLS", "")))
  if (is.na(v) || v < 1L) 50000L else v })   # env override for tests and benchmarks
SKETCH_CELLS_PER_BATCH <- 5000L
# scVI latent dimensions (scvi-tools atlas integration setting)
SCVI_N_LATENT <- 30L
# Cells read per block from an input Loom, and blocks written per temporary BPCells part.
READ_BLOCK_CELLS     <- 2048L
BLOCKS_PER_BP_PART   <- 8L

# Canonical paths this script writes itself; never auto-transferred from inputs.
CANONICAL_COL <- c("CellID", "_StableID", "_OrigFile", "_Batch")
CANONICAL_ROW <- c("Accession", "Gene", "Name", "Original_Gene", "_StableID")

# Metadata that parse.v8.py recomputes after integration. Do not propagate old
# values from the input LOOMs: they either become stale after concatenation/gene
# intersection, or parse.v8.py will write fresh equivalents from the matrix/DB.
# Keep this list conservative: user annotations, batches, doublet calls, clusters,
# embeddings, etc. are NOT included here and will be merged below.
PARSER_RECOMPUTED_COL <- c(
  "_Depth", "_Detected_Genes", "_Mitochondrial_Content",
  "_Ribosomal_Content", "_Protein_Coding_Content",
  # Common Scanpy/Seurat-style QC aliases of the vectors above.
  "total_counts", "log1p_total_counts", "n_counts", "nCount_RNA",
  "nCount_RNA_Log", "n_genes_by_counts", "log1p_n_genes_by_counts",
  "nFeature_RNA", "nFeature_RNA_Log", "mito_frac", "mt_frac",
  "percent.mt", "pct_counts_mt", "pct_counts_mito", "RP_frac", "RR_frac"
)
PARSER_RECOMPUTED_ROW <- c(
  "_Sum",
  "feature_biotype", "feature_type", "feature_reference",
  "feature_chromosome", "feature_length",
  # Legacy ASAP names for the same DB-derived feature fields.
  "_Biotypes", "_Chromosomes", "_SumExonLength"
)

# Redundant per-gene ID aliases that must NOT be carried into the output LOOM.
# The canonical gene identifiers are Accession / Gene / Name / Original_Gene
# (written by this script and/or recomputed by parse.v8.py). Anything below is a
# duplicate of those, typically leaked in from an upstream AnnData '.var' column
# ('gene_ids') and its per-batch concatenation variants ('gene_ids-0',
# 'gene_ids-1', ...). They are never consumed by parse.v8.py's _infer_gene_names,
# become meaningless after the common-gene intersection, and just clutter the LOOM.
DROP_ROW <- c("gene_ids", "gene_id", "gene_ids_collapsed", "gene_names", "var_names")
# AnnData/Scanpy concat-collision suffix (e.g. 'gene_ids-0', 'gene_ids-1'): the base
# name is one of DROP_ROW followed by '-<integer>'.
DROP_ROW_SUFFIX_RE <- paste0("^(", paste(DROP_ROW, collapse = "|"), ")-[0-9]+$")

is_parser_recomputed_col <- function(k) {
  k %in% c(CANONICAL_COL, PARSER_RECOMPUTED_COL) || grepl("^pct_counts_in_top_[0-9]+_genes$", k)
}
is_parser_recomputed_row <- function(k) {
  k %in% c(CANONICAL_ROW, PARSER_RECOMPUTED_ROW)
}
# Row attrs to actively discard (redundant gene-ID aliases), separate from the
# "parser recomputes this" logic above.
is_dropped_row <- function(k) {
  k %in% DROP_ROW || grepl(DROP_ROW_SUFFIX_RE, k)
}

option_list <- list(
  make_option("--input_looms",      type = "character", default = NULL, help = "Comma-separated input LOOM paths. [required]"),
  make_option("--batch_paths",      type = "character", default = NULL, help = "Comma-separated /col_attrs/<batch> paths or 'null'. [optional]"),
  make_option("--output_path",      type = "character", default = NULL, help = "Output LOOM file path. [required]"),
  make_option(c("-o", "--output_dir"), type = "character", default = NULL, help = "Output folder for output.json. [optional]"),
  make_option("--method",           type = "character", default = NULL, help = "harmony | cca | rpca | uncorrected | scvi. [required]"),
  make_option("--n_pcs",            type = "integer",   default = 50L,  help = "Number of PCs. [default: 50]"),
  make_option("--n_top_genes",      type = "integer",   default = 2000L,help = "Number of HVGs. [default: 2000]"),
  make_option("--seed",             type = "integer",   default = 42L,  help = "Random seed. [default: 42]"),
  make_option("--convergence_plot", type = "character", default = NULL, help = "Harmony convergence PNG path. [optional]")
)

parser <- OptionParser(option_list = option_list, add_help_option = FALSE)
args   <- parse_args(parser)

if (is.null(args$input_looms)) ErrorJSON("Missing required argument --input_looms.")
if (is.null(args$output_path)) ErrorJSON("Missing required argument --output_path.")
if (is.null(args$method))      ErrorJSON("Missing required argument --method.")
if (!args$method %in% VALID_METHODS) ErrorJSON(paste0("Unknown --method '", args$method, "'. Valid: ", paste(VALID_METHODS, collapse = ", "), "."))

input_loom_list <- trimws(strsplit(args$input_looms, ",")[[1]])
input_loom_list <- input_loom_list[nzchar(input_loom_list)]
if (length(input_loom_list) == 0) ErrorJSON("--input_looms is empty.")
for (p in input_loom_list) if (!file.exists(p)) ErrorJSON(paste0("Input LOOM file not found: ", p))

if (!is.null(args$batch_paths)) {
  batch_list <- trimws(strsplit(args$batch_paths, ",")[[1]])
  if (length(batch_list) != length(input_loom_list))
    ErrorJSON(paste0("--batch_paths length (", length(batch_list), ") != --input_looms length (", length(input_loom_list), ")."))
} else {
  batch_list <- rep("null", length(input_loom_list))
}

out_dir          <- if (!is.null(args$output_dir)) normalizePath(args$output_dir, mustWork = FALSE) else NULL
if (!is.null(out_dir)) dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
output_json_path <- if (!is.null(out_dir)) file.path(out_dir, OUTPUT_JSON_NAME) else NULL

## ── Phase 2: heavy imports ────────────────────────────────────────────────────

warn_env    <- new.env(parent = emptyenv()); warn_env$w <- character(0)
add_warning <- function(msg) warn_env$w <- c(warn_env$w, msg)

# Record warnings from Seurat/harmony calls without redirecting stdout. The calls
# pass verbose=FALSE to stay silent; sink()/capture.output() are deliberately
# avoided as they can deadlock CreateSeuratObject and related functions.
capture_warnings <- function(expr) {
  withCallingHandlers(
    expr,
    warning = function(w) { warn_env$w <- c(warn_env$w, conditionMessage(w)); invokeRestart("muffleWarning") }
  )
}

suppressPackageStartupMessages({ library(hdf5r); library(Matrix); library(Seurat) })
seurat_version <- tryCatch(as.character(packageVersion("Seurat")), error = function(e) "unknown")
# Seurat v5 IntegrateLayers (cca/rpca) exports data objects to future workers; the
# default 500 MiB cap is easily exceeded on real datasets. Lift it generously.
options(future.globals.maxSize = 16 * 1024^3)   # 16 GiB
use_on_disk <- args$method %in% ON_DISK_METHODS
if (use_on_disk) {
  if (!requireNamespace("BPCells", quietly = TRUE)) ErrorJSON("BPCells not installed (needed by --method harmony / uncorrected / scvi).")
  suppressPackageStartupMessages(library(BPCells))
}
if (args$method == "harmony") {
  if (!requireNamespace("harmony", quietly = TRUE)) ErrorJSON("harmony not installed. Use: install.packages('harmony')")
  suppressPackageStartupMessages(library(harmony))
}

## ── Helpers ───────────────────────────────────────────────────────────────────

decode_strings <- function(x) {
  if (is.character(x)) return(x)
  if (is.raw(x))       return(rawToChar(x))
  vapply(x, function(v) if (is.raw(v)) rawToChar(v) else as.character(v), character(1))
}

read_str_dataset <- function(h5, path) {
  if (!h5$exists(path)) return(NULL)
  decode_strings(h5[[path]][])
}

# List 1D col/row_attrs keys with correct length (returns character vector of names)
list_attr_keys <- function(h5, group, expected_len) {
  if (!h5$exists(group)) return(character(0))
  keys <- names(h5[[group]])
  out  <- character(0)
  for (k in keys) {
    node <- h5[[paste0(group, "/", k)]]
    d <- tryCatch(node$dims, error = function(e) NULL)
    if (!is.null(d) && length(d) == 1 && d[1] == expected_len) out <- c(out, k)
  }
  out
}

## ── Read header/metadata from each input LOOM ────────────────────────────────

# An input Loom opened for reading once no job writes to it (loom_lock.R), without holding the lock.
h5_read <- function(loom_path) {
  loom_lock(loom_path, "r", 14400L, ErrorJSON)
  H5File$new(loom_path, mode = "r")
}

read_loom_header <- function(loom_path) {
  h5 <- tryCatch(h5_read(loom_path), error = function(e) ErrorJSON(paste0("Could not open '", loom_path, "': ", conditionMessage(e))))
  on.exit({ try(h5$close_all(), silent = TRUE) })
  if (!h5$exists("matrix")) ErrorJSON(paste0("'", loom_path, "': /matrix not found."))
  d         <- h5[["matrix"]]$dims     # hdf5r reverses: dims[1]=n_cells, dims[2]=n_genes
  n_cells   <- as.integer(d[1]); n_genes <- as.integer(d[2])
  accession <- read_str_dataset(h5, "row_attrs/Accession")
  if (is.null(accession)) ErrorJSON(paste0("'", loom_path, "': /row_attrs/Accession not found (run parse.v8.py first)."))
  cell_ids       <- read_str_dataset(h5, "col_attrs/CellID");        if (is.null(cell_ids))       cell_ids       <- paste0("Cell_", seq_len(n_cells))
  original_genes <- read_str_dataset(h5, "row_attrs/Original_Gene"); has_original_gene <- !is.null(original_genes)
  if (!has_original_gene) original_genes <- accession
  col_keys <- list_attr_keys(h5, "col_attrs", n_cells)
  row_keys <- list_attr_keys(h5, "row_attrs", n_genes)
  list(loom_path = loom_path, n_genes = n_genes, n_cells = n_cells,
       accession = accession, cell_ids = cell_ids, original_genes = original_genes,
       has_original_gene = has_original_gene, col_keys = col_keys, row_keys = row_keys)
}

read_attr_vec <- function(loom_path, path) {
  h5 <- h5_read(loom_path); on.exit({ try(h5$close_all(), silent = TRUE) })
  v <- h5[[path]][]
  if (is.raw(v) || is.character(v)) decode_strings(v) else v
}

# Merge a /col_attrs/<key> vector over all inputs, even when the key is absent
# from some files. Missing values are encoded using values that parse.v8.py's
# count_missing() recognizes:
#   - numeric metadata: NaN (keeps the vector numeric; integers promote to double)
#   - character/logical/mixed metadata: "nan" (HDF5 has no per-element NULL)
# We deliberately avoid 0 because zero can be a real biological/technical value.
merge_col_attr_with_missing <- function(parts, headers, key) {
  present <- parts[!vapply(parts, is.null, logical(1))]
  if (length(present) == 0) return(NULL)

  is_num <- vapply(present, function(x) is.numeric(x) || is.integer(x), logical(1))
  is_log <- vapply(present, is.logical, logical(1))
  is_chr <- vapply(present, is.character, logical(1))

  if (all(is_num) && !any(is_log) && !any(is_chr)) {
    out <- vector("list", length(parts))
    for (i in seq_along(parts)) {
      if (is.null(parts[[i]])) {
        out[[i]] <- rep(NaN, headers[[i]]$n_cells)
      } else {
        x <- as.numeric(parts[[i]])
        x[is.na(x)] <- NaN
        out[[i]] <- x
      }
    }
    return(do.call(c, out))
  }

  out <- vector("list", length(parts))
  for (i in seq_along(parts)) {
    if (is.null(parts[[i]])) {
      out[[i]] <- rep("nan", headers[[i]]$n_cells)
    } else {
      x <- as.character(parts[[i]])
      x[is.na(x)] <- "nan"
      out[[i]] <- x
    }
  }
  do.call(c, out)
}

# R sparse matrices (Matrix dgCMatrix) index their non-zero values with 32-bit integers: the merged matrix cannot hold
# more than 2^31 - 1. Count them while reading and stop early with a clear message, instead of a cryptic Matrix error
# or the process being killed after filling the memory.
R_SPARSE_MAX_NNZ <- .Machine$integer.max
nnz_read <- new.env(parent = emptyenv()); nnz_read$n <- 0; nnz_read$cells <- 0

# keep_idx: the gene columns to read. sum_map (optional): sparse length(keep_idx) x n_out 0/1 matrix that adds the
# columns of one gene together; applied per cell block so that only the summed, sparse block is kept.
read_matrix_subset <- function(loom_path, keep_idx, sum_map = NULL) {
  h5 <- h5_read(loom_path); on.exit({ try(h5$close_all(), silent = TRUE) })
  ds <- h5[["matrix"]]
  nc <- as.integer(ds$dims[1])           # reversed dims: [1]=n_cells, [2]=n_genes_total
  # Read in contiguous cell-blocks, subsetting genes in memory. hdf5r scattered
  # column indexing (ds[, keep_idx]) issues a hyperslab read per index on gzipped
  # chunks and is pathologically slow; contiguous block reads avoid that.
  block_sz <- 2048L
  n_blk    <- ceiling(nc / block_sz)
  parts    <- vector("list", n_blk)
  for (b in seq_len(n_blk)) {
    r0 <- (b - 1L) * block_sz + 1L
    r1 <- min(b * block_sz, nc)
    slab <- ds[r0:r1, ]                   # (block_cells x n_genes_total), contiguous
    parts[[b]] <- Matrix::Matrix(slab[, keep_idx, drop = FALSE], sparse = TRUE)
    if (!is.null(sum_map)) parts[[b]] <- parts[[b]] %*% sum_map
    nnz_read$n     <- nnz_read$n + Matrix::nnzero(parts[[b]])
    nnz_read$cells <- nnz_read$cells + (r1 - r0 + 1L)
    if (nnz_read$n > R_SPARSE_MAX_NNZ) {
      ErrorJSON(paste0("The selected projects hold more than ", format(R_SPARSE_MAX_NNZ, big.mark = ","),
                       " non-zero values (reached after ", format(nnz_read$cells, big.mark = ","), " of ",
                       format(n_cells, big.mark = ","), " cells): more than R can hold in one sparse matrix. ",
                       "Integrate fewer cells, for example by filtering the projects first or integrating fewer of them."))
    }
  }
  do.call(rbind, parts)
}

# Same reading as read_matrix_subset (cell blocks, keep_idx, sum_map), written as genes x cells BPCells matrices on disk
# instead of kept in RAM: one part folder per BLOCKS_PER_BP_PART blocks. A part holding only whole non-negative values is
# stored as uint32 (bit-packed, about 1.4 bytes per non-zero), any other as float. Returns the part folders.
count_state <- new.env(parent = emptyenv()); count_state$all_counts <- TRUE
read_matrix_to_bpcells <- function(loom_path, keep_idx, sum_map, gene_names, cell_names, part_prefix) {
  h5 <- h5_read(loom_path); on.exit({ try(h5$close_all(), silent = TRUE) })
  ds <- h5[["matrix"]]
  nc <- as.integer(ds$dims[1])
  n_blk <- ceiling(nc / READ_BLOCK_CELLS)
  pending <- list(); part_dirs <- character(0)
  flush_part <- function(b) {
    m <- do.call(cbind, pending)
    is_count <- length(m@x) == 0L || (all(m@x >= 0) && all(m@x == round(m@x)))
    if (!is_count) count_state$all_counts <- FALSE
    d <- paste0(part_prefix, sprintf("_%05d", b))
    BPCells::write_matrix_dir(BPCells::convert_matrix_type(methods::as(m, "IterableMatrix"), if (is_count) "uint32_t" else "float"),
                              d, overwrite = TRUE)
    part_dirs <<- c(part_dirs, d)
    pending <<- list()
  }
  for (b in seq_len(n_blk)) {
    r0 <- (b - 1L) * READ_BLOCK_CELLS + 1L
    r1 <- min(b * READ_BLOCK_CELLS, nc)
    x <- Matrix::Matrix(ds[r0:r1, ][, keep_idx, drop = FALSE], sparse = TRUE)   # cells x genes
    if (!is.null(sum_map)) x <- x %*% sum_map
    x <- methods::as(Matrix::t(x), "CsparseMatrix")                             # genes x cells
    dimnames(x) <- list(gene_names, cell_names[r0:r1])
    pending[[length(pending) + 1L]] <- x
    if (length(pending) == BLOCKS_PER_BP_PART || b == n_blk) flush_part(b)
  }
  part_dirs
}

headers <- lapply(input_loom_list, read_loom_header)

## ── Common-gene intersection ────────────────────────────────────────────────

# Accession is not unique within an input: R copies (Flg, Flg.1, Flg.2) and a symbol with its alias are parsed to one
# Ensembl ID, and every gene not in the DB has Accession "__unknown". So a gene is keyed by its Ensembl ID ("A:..."),
# or, when not in the DB, by its original identifier in lower case ("U:..."); rows without either key are dropped.
# All rows of one input with the same key are summed into one gene row (nothing is lost), and keys present in every
# input are kept, in the first input's row order.
gene_keys <- function(h) {
  acc   <- h$accession
  known <- !is.na(acc) & acc != "" & acc != "__unknown"
  key   <- rep(NA_character_, length(acc))
  key[known] <- paste0("A:", acc[known])
  if (h$has_original_gene) {
    og     <- trimws(h$original_genes)
    usable <- !known & !is.na(og) & og != "" & og != "__unknown"
    key[usable] <- paste0("U:", tolower(og[usable]))
  }
  key
}
for (i in seq_along(headers)) headers[[i]]$key <- gene_keys(headers[[i]])

common <- NULL
for (h in headers) {
  valid <- unique(h$key[!is.na(h$key)])
  common <- if (is.null(common)) valid else intersect(common, valid)
}
if (length(common) == 0) ErrorJSON("No common Ensembl gene IDs across input LOOM files.")
n_genes <- length(common)
n_cells <- sum(vapply(headers, function(h) h$n_cells, integer(1)))
# cca / rpca above ANCHOR_EXACT_MAX_CELLS: sketch-based, counts on disk
use_sketch <- args$method %in% c("cca", "rpca") && n_cells > ANCHOR_EXACT_MAX_CELLS
if (use_sketch) {
  if (!requireNamespace("BPCells", quietly = TRUE)) ErrorJSON("BPCells not installed (needed by sketched --method cca / rpca).")
  suppressPackageStartupMessages(library(BPCells))
  use_on_disk <- TRUE
}
common_unknown   <- startsWith(common, "U:")
common_accession <- ifelse(common_unknown, "__unknown", substring(common, 3L))

# Per input: first_idx = first row of each common gene (names, per-gene attributes); read_idx = the rows to read;
# sum_map = sparse rows x genes 0/1 matrix adding up the rows of one gene, only when some gene has several rows (an
# input without repeats is read exactly as before).
n_summed <- integer(length(headers))
for (i in seq_along(headers)) {
  pos  <- match(headers[[i]]$key, common)
  rows <- which(!is.na(pos))
  headers[[i]]$first_idx <- match(seq_len(n_genes), pos)
  n_summed[i] <- length(rows) - n_genes
  if (n_summed[i] > 0L) {
    headers[[i]]$read_idx <- rows
    headers[[i]]$sum_map  <- Matrix::sparseMatrix(i = seq_along(rows), j = pos[rows], x = 1, dims = c(length(rows), n_genes))
  } else {
    headers[[i]]$read_idx <- headers[[i]]$first_idx
  }
}
if (sum(n_summed) > 0L) {
  where <- vapply(which(n_summed > 0L), function(i) paste0(n_summed[i], " in '", headers[[i]]$loom_path, "'"), character(1))
  add_warning(paste0("Summed ", sum(n_summed), " gene rows into another row of the same gene in the same file (same Ensembl ID, ",
                     "e.g. R copies such as Flg.1, or same original identifier for genes not in the database), so no counts ",
                     "are lost: ", paste(where, collapse = ", "), "."))
}
unknown_keys <- unique(unlist(lapply(headers, function(h) h$key[!is.na(h$key) & startsWith(h$key, "U:")])))
n_unkeyed    <- sum(vapply(headers, function(h) sum(is.na(h$key)), integer(1)))
if (length(unknown_keys) > 0L || n_unkeyed > 0L) {
  msg <- paste0("Genes not found in the gene database (Accession __unknown) were matched across files by their original ",
                "identifier (case-insensitive): ", sum(common_unknown), " kept (present in every file), ",
                length(unknown_keys) - sum(common_unknown), " dropped (missing from at least one file).")
  if (n_unkeyed > 0L) msg <- paste0(msg, " Gene rows with neither an Ensembl ID nor an original identifier dropped: ", n_unkeyed, ".")
  add_warning(msg)
}

## ── col_attrs keys to merge ─────────────────────────────────────────────────

# Use the UNION of input /col_attrs keys instead of the intersection. For inputs
# where a key is absent, merge_col_attr_with_missing() fills a typed missing value.
# Parser-recomputed/QC/canonical columns are intentionally omitted.
all_col_keys <- character(0)
for (h in headers) all_col_keys <- union(all_col_keys, h$col_keys)
transfer_col_keys <- all_col_keys[!vapply(all_col_keys, is_parser_recomputed_col, logical(1))]

## ── Read matrices + build merged structures ──────────────────────────────────

cell_offsets    <- integer(length(headers) + 1L); cell_offsets[1] <- 0L
orig_ident      <- character(n_cells)
cell_ids_all    <- character(n_cells)
batch_labels    <- character(n_cells)
orig_genes_kept <- NULL
keep_idx_first  <- NULL
blocks_cxg      <- vector("list", length(headers))
bp_part_dirs    <- character(0)
# Seurat rewrites underscores in feature/cell names to '-' and would warn on each.
# Pre-sanitize to avoid the warning flood. Cell IDs are made unique (suffixed
# with _ASAP_<i>); make.unique on genes tells the kept "__unknown" genes apart.
safe_genes <- make.unique(gsub("_", "-", as.character(common_accession)))
bp_root <- NULL
if (use_on_disk) {
  # Temporary on-disk matrices next to output.json (the run folder), removed at the end or on error.
  bp_root <- file.path(if (!is.null(out_dir)) out_dir else dirname(normalizePath(args$output_path, mustWork = FALSE)),
                       paste0("_integration_bpcells_", Sys.getpid()))
  unlink(bp_root, recursive = TRUE); dir.create(bp_root, recursive = TRUE)
  tmp_dirs$paths <- c(tmp_dirs$paths, bp_root)
}

for (i in seq_along(headers)) {
  h   <- headers[[i]]
  bp  <- batch_list[i]
  keep_idx <- h$first_idx
  if (any(is.na(keep_idx))) ErrorJSON(paste0("Gene reordering mismatch in '", h$loom_path, "'."))
  if (is.null(keep_idx_first)) keep_idx_first <- keep_idx

  if (use_on_disk) {
    bp_part_dirs <- c(bp_part_dirs, tryCatch(
      read_matrix_to_bpcells(h$loom_path, h$read_idx, h$sum_map, safe_genes,
                             gsub("_", "-", paste0(h$cell_ids, "_ASAP_", i)), file.path(bp_root, sprintf("part_%03d", i))),
      error = function(e) ErrorJSON(paste0("Failed to read /matrix from '", h$loom_path, "': ", conditionMessage(e)))))
  } else {
    blocks_cxg[[i]] <- tryCatch(read_matrix_subset(h$loom_path, h$read_idx, h$sum_map),
                                error = function(e) ErrorJSON(paste0("Failed to read /matrix from '", h$loom_path, "': ", conditionMessage(e))))
  }
  cell_offsets[i + 1L] <- cell_offsets[i] + h$n_cells
  if (is.null(orig_genes_kept)) orig_genes_kept <- h$original_genes[keep_idx]

  rng <- (cell_offsets[i] + 1L):cell_offsets[i + 1L]
  orig_ident[rng]   <- h$loom_path
  cell_ids_all[rng] <- paste0(h$cell_ids, "_ASAP_", i)

  if (!is.na(bp) && bp != "null" && nzchar(bp)) {
    bpath <- sub("^/", "", bp)
    h5 <- h5_read(h$loom_path)
    if (!h5$exists(bpath)) { h5$close_all(); ErrorJSON(paste0("Batch path '", bp, "' not found in '", h$loom_path, "'.")) }
    b_vec <- decode_strings(h5[[bpath]][]); h5$close_all()
    if (length(b_vec) != h$n_cells) ErrorJSON(paste0("Batch '", bp, "' length ", length(b_vec), " != ", h$n_cells, " cells in '", h$loom_path, "'."))
    batch_labels[rng] <- paste0("ASAP_I_", b_vec)
  } else {
    batch_labels[rng] <- paste0("ASAP_C_", i)
  }
}

safe_cells <- gsub("_", "-", cell_ids_all)
counts_gxc <- NULL   # genes x cells counts in RAM (cca / rpca)
counts_bp  <- NULL   # genes x cells counts on disk (harmony / uncorrected)
if (use_on_disk) {
  # One on-disk matrix for all cells. Parts are uint32 when they hold counts; if any part does not, all are read as float.
  parts <- lapply(bp_part_dirs, BPCells::open_matrix_dir)
  target_type <- if (count_state$all_counts) "uint32_t" else "float"
  parts <- lapply(parts, function(m) if (BPCells::matrix_type(m) == target_type) m else BPCells::convert_matrix_type(m, target_type))
  merged_dir <- file.path(bp_root, "merged")
  BPCells::write_matrix_dir(do.call(cbind, parts), merged_dir, overwrite = TRUE)
  rm(parts); unlink(bp_part_dirs, recursive = TRUE); invisible(gc(verbose = FALSE))
  counts_bp <- BPCells::open_matrix_dir(merged_dir)
  if (nrow(counts_bp) != n_genes || ncol(counts_bp) != n_cells || !identical(colnames(counts_bp), safe_cells))
    ErrorJSON(paste0("Concatenation shape mismatch: ", nrow(counts_bp), " x ", ncol(counts_bp), " vs ", n_genes, " x ", n_cells, "."))
} else {
  X_cxg <- do.call(rbind, blocks_cxg)
  if (nrow(X_cxg) != n_cells || ncol(X_cxg) != n_genes)
    ErrorJSON(paste0("Concatenation shape mismatch: ", nrow(X_cxg), " x ", ncol(X_cxg), " vs ", n_cells, " x ", n_genes, "."))
  rm(blocks_cxg); invisible(gc(verbose = FALSE))
  counts_gxc <- methods::as(Matrix::t(X_cxg), "CsparseMatrix")   # genes x cells, dgCMatrix (Seurat expects CSC)
  rownames(counts_gxc) <- safe_genes
  colnames(counts_gxc) <- safe_cells
  # counts_gxc holds the same values: free the cells x genes copy (one full sparse matrix, ~12 bytes per non-zero)
  rm(X_cxg); invisible(gc(verbose = FALSE))
}

## ── Run integration ──────────────────────────────────────────────────────────

set.seed(args$seed)
embedding      <- NULL
embedding_path <- NULL
pca_emb        <- NULL

build_seurat <- function(counts, batch) {
  # names.delim="|" (a char absent from all names) disables Seurat's name-based
  # identity parsing, which otherwise splits cell names on "_" and can hang.
  obj <- capture_warnings(CreateSeuratObject(counts = counts, min.cells = 0, min.features = 0,
                                             names.field = 1, names.delim = "|"))
  obj$orig.ident <- batch
  Idents(obj) <- "orig.ident"
  obj
}

# RunPCA fails when npcs >= min(n_features, n_cells): cap it (like pca.v8.R), and use that many PCs downstream
n_pcs_used <- args$n_pcs
capped_npcs <- function(obj) {
  n <- min(args$n_pcs, ncol(obj) - 1L, length(VariableFeatures(obj)) - 1L)
  if (n < 2L) ErrorJSON(paste0("Too few cells (", ncol(obj), ") or variable genes (", length(VariableFeatures(obj)), ") to run PCA for integration."))
  if (n < args$n_pcs) add_warning(paste0("--n_pcs capped from ", args$n_pcs, " to ", n, " (min(n_variable_genes, n_cells) - 1)."))
  n
}

# Counts stay on disk: NormalizeData is lazy and FindVariableFeatures (vst) streams over them. Only the log-normalized
# variable genes are then held in RAM (genes x cells, about 4 GB for 2,000 genes x 1 million cells), so that the PCA
# does not re-read the disk at each iteration (BPCells advice). ScaleData only the genes RunPCA uses (scaling all
# genes would be a dense genes x cells matrix); ScaleData and RunPCA (BPCells svds) work on that matrix lazily.
# Returns the Seurat object of the variable genes with its PCA (harmony, scvi); the gene names are in VariableFeatures.
hvg_pca_on_disk <- function() {
  full <- build_seurat(counts_bp, batch_labels)
  full <- capture_warnings(NormalizeData(full, normalization.method = "LogNormalize", scale.factor = 1e4, verbose = FALSE))
  full <- capture_warnings(FindVariableFeatures(full, selection.method = "vst", nfeatures = args$n_top_genes, verbose = FALSE))
  hvg  <- VariableFeatures(full)
  hvg_data <- BPCells::write_matrix_memory(LayerData(full, layer = "data")[hvg, ], compress = FALSE)
  rm(full); invisible(gc(verbose = FALSE))
  obj <- build_seurat(hvg_data, batch_labels)
  LayerData(obj, layer = "data") <- hvg_data
  VariableFeatures(obj) <- hvg
  obj <- capture_warnings(ScaleData(obj, features = hvg, verbose = FALSE))
  n_pcs_used <<- capped_npcs(obj)
  capture_warnings(RunPCA(obj, features = VariableFeatures(obj), npcs = n_pcs_used, verbose = FALSE))
}

# Cores this job may use (cgroup / SLURM aware), at most 16.
job_cores <- function() {
  n <- suppressWarnings(as.integer(Sys.getenv("OMP_NUM_THREADS", "")))
  if (is.na(n) || n < 1L) n <- tryCatch(as.integer(parallelly::availableCores()), error = function(e) parallel::detectCores())
  max(1L, min(16L, n))
}

# scVI: raw counts of the variable genes go to an AnnData file, integration_scvi.v8.py trains the model in its own
# Python environment and writes the latent space (n_cells x SCVI_N_LATENT) to scvi_latent.h5. Returns that matrix, rows
# in counts_bp's cell order, and the script's output.json.
run_scvi <- function(hvg) {
  scvi_dir <- file.path(bp_root, "scvi")
  dir.create(scvi_dir, showWarnings = FALSE)
  input_h5ad <- file.path(scvi_dir, "scvi_input.h5ad")
  BPCells::write_matrix_anndata_hdf5(counts_bp[hvg, ], input_h5ad)
  writeLines(batch_labels, file.path(scvi_dir, "scvi_batch.txt"))
  latent_h5 <- file.path(scvi_dir, "scvi_latent.h5")
  script <- file.path(script_dir, "integration_scvi.v8.py")
  if (!file.exists(script)) ErrorJSON(paste0("scVI integration script not found: ", script, "."))
  status <- system2("python3", c(script, "--input", input_h5ad, "--batch", file.path(scvi_dir, "scvi_batch.txt"),
                                 "--output", latent_h5, "-o", scvi_dir, "--n_latent", SCVI_N_LATENT,
                                 "--seed", args$seed, "--threads", job_cores()),
                    stdout = file.path(scvi_dir, "scvi.out"), stderr = file.path(scvi_dir, "scvi.err"))
  out_json <- file.path(scvi_dir, OUTPUT_JSON_NAME)
  res <- if (file.exists(out_json)) tryCatch(jsonlite::fromJSON(out_json, simplifyVector = TRUE), error = function(e) list()) else list()
  if (!is.null(res$displayed_error)) ErrorJSON(paste0("scVI integration failed: ", res$displayed_error))
  if (!identical(as.integer(status), 0L) || !file.exists(latent_h5)) {
    err_tail <- tryCatch(paste(utils::tail(readLines(file.path(scvi_dir, "scvi.err"), warn = FALSE), 5), collapse = " "),
                         error = function(e) "")
    ErrorJSON(paste0("scVI integration failed (exit status ", status, "). ", err_tail))
  }
  for (w in res$warnings) add_warning(paste0("scVI: ", w))
  h5 <- H5File$new(latent_h5, mode = "r")
  latent <- h5[["latent"]][, ]      # hdf5r reverses dims: (n_latent, n_cells) as written by h5py (n_cells, n_latent)
  h5$close_all()
  latent <- if (nrow(latent) == n_cells && ncol(latent) != n_cells) latent else t(latent)
  if (nrow(latent) != n_cells) ErrorJSON(paste0("scVI latent space has ", nrow(latent), " rows for ", n_cells, " cells."))
  rownames(latent) <- colnames(counts_bp)
  colnames(latent) <- paste0("scVI_", seq_len(ncol(latent)))
  list(latent = latent, info = res)
}
scvi_info <- NULL

invisible(if (args$method == "uncorrected") {
  embedding_path <- "/matrix"   # no low-dimensional embedding; advertise raw integrated matrix in JSON
  NULL   # no integration; matrix is written as-is below
} else if (args$method == "harmony") {
  seurat <- hvg_pca_on_disk()
  if (!is.null(args$convergence_plot)) {
    grDevices::png(args$convergence_plot, width = 800, height = 800, type = "cairo")
    seurat <- capture_warnings(harmony::RunHarmony(object = seurat, group.by.vars = "orig.ident", plot_convergence = TRUE, early_stop = TRUE, reduction.use = "pca", dims.use = seq_len(n_pcs_used), verbose = FALSE))
    grDevices::dev.off()
  } else {
    seurat <- capture_warnings(harmony::RunHarmony(object = seurat, group.by.vars = "orig.ident", plot_convergence = FALSE, early_stop = TRUE, reduction.use = "pca", dims.use = seq_len(n_pcs_used), verbose = FALSE))
  }
  pca_emb        <- Seurat::Embeddings(seurat, reduction = "pca")
  embedding      <- Seurat::Embeddings(seurat, reduction = "harmony")
  embedding_path <- "/col_attrs/_harmony"
} else if (args$method %in% c("cca", "rpca")) {
  if (utils::packageVersion("Seurat") < "5.0.0")
    ErrorJSON(paste0("--method ", args$method, " requires Seurat >= 5.0.0 (found ", seurat_version, ")."))
  integ_method <- if (args$method == "cca") Seurat::CCAIntegration else Seurat::RPCAIntegration
  new_red <- paste0("integrated.", args$method)
  seurat <- build_seurat(if (use_sketch) counts_bp else counts_gxc, batch_labels)
  seurat[["RNA"]] <- split(seurat[["RNA"]], f = seurat$orig.ident)
  seurat <- capture_warnings(NormalizeData(seurat, normalization.method = "LogNormalize", scale.factor = 1e4, verbose = FALSE))
  seurat <- capture_warnings(FindVariableFeatures(seurat, selection.method = "vst", nfeatures = args$n_top_genes, verbose = FALSE))
  if (use_sketch) {
    # Sketch: SKETCH_CELLS_PER_BATCH cells per batch (layer) by leverage score, integrated, then every cell projected.
    seurat <- capture_warnings(SketchData(seurat, ncells = SKETCH_CELLS_PER_BATCH, method = "LeverageScore",
                                          sketched.assay = "sketch", seed = args$seed, verbose = FALSE))
    DefaultAssay(seurat) <- "sketch"
    seurat <- capture_warnings(FindVariableFeatures(seurat, selection.method = "vst", nfeatures = args$n_top_genes, verbose = FALSE))
  }
  seurat <- capture_warnings(ScaleData(seurat, verbose = FALSE))
  n_pcs_used <- capped_npcs(seurat)
  seurat <- capture_warnings(RunPCA(seurat, npcs = n_pcs_used, verbose = FALSE))
  # 1:30 is the CCA/RPCA default (they compute their own CCs / per-batch PCs); dims must stay below the smallest batch size
  integ_cells <- if (use_sketch) colnames(seurat[["sketch"]]) else colnames(seurat)
  integ_dims <- seq_len(max(1L, min(30L, min(table(seurat$orig.ident[integ_cells])) - 1L)))
  seurat <- tryCatch(capture_warnings(Seurat::IntegrateLayers(object = seurat, method = integ_method, orig.reduction = "pca", new.reduction = new_red, dims = integ_dims, verbose = FALSE)),
                     error = function(e) ErrorJSON(paste0(toupper(args$method), " integration failed: ", conditionMessage(e))))
  if (use_sketch) {
    n_sketch <- ncol(seurat[["sketch"]])
    seurat <- tryCatch(capture_warnings(Seurat::ProjectIntegration(seurat, sketched.assay = "sketch", assay = "RNA",
                                                                    reduction = new_red, seed = args$seed, verbose = FALSE)),
                       error = function(e) ErrorJSON(paste0(toupper(args$method), " integration failed while projecting the cells onto the sketch: ", conditionMessage(e))))
    embedding <- Seurat::Embeddings(seurat, reduction = paste0(new_red, ".full"))
    # Seurat's notes on the projected reduction (no assay attached, default column names): harmless, not for users
    warn_env$w <- warn_env$w[!grepl(paste0("^Adding a dimensional reduction \\(", new_red, "\\) without the associated assay|",
                                           "^No columnames present in cell embeddings"), warn_env$w)]
    add_warning(paste0(toupper(args$method), " ran on a sketch of ", format(n_sketch, big.mark = ","), " of the ",
                       format(n_cells, big.mark = ","), " cells (", format(SKETCH_CELLS_PER_BATCH, big.mark = ","),
                       " per batch, chosen by leverage score); the other cells were projected onto it (Seurat ProjectIntegration). ",
                       "Exact ", toupper(args$method), " runs up to ", format(ANCHOR_EXACT_MAX_CELLS, big.mark = ","), " cells."))
  } else {
    seurat[["RNA"]] <- JoinLayers(seurat[["RNA"]])
    pca_emb   <- Seurat::Embeddings(seurat, reduction = "pca")
    embedding <- Seurat::Embeddings(seurat, reduction = new_red)
  }
  embedding_path <- paste0("/col_attrs/_", new_red)
} else if (args$method == "scvi") {
  seurat <- hvg_pca_on_disk()
  pca_emb <- Seurat::Embeddings(seurat, reduction = "pca")
  hvg <- VariableFeatures(seurat)
  rm(seurat); invisible(gc(verbose = FALSE))
  sc <- run_scvi(hvg)
  embedding      <- sc$latent
  scvi_info      <- sc$info
  embedding_path <- "/col_attrs/_scvi"
})

## ── Reorder embeddings to canonical cell order ───────────────────────────────
# Seurat (esp. layer split for cca/rpca) may reorder cells. Embeddings rownames are
# the sanitized cell names; reorder rows to match our canonical safe_cells order so
# they align positionally with CellID / _OrigFile / _Batch in the output LOOM.
reorder_emb <- function(emb) {
  if (is.null(emb)) return(NULL)
  if (is.null(rownames(emb))) return(emb)
  idx <- match(safe_cells, rownames(emb))
  if (anyNA(idx)) return(emb)   # names don't match expectation; leave as-is
  emb[idx, , drop = FALSE]
}
pca_emb   <- reorder_emb(pca_emb)
embedding <- reorder_emb(embedding)
# The embeddings are extracted: free the Seurat object (normalized variable genes, PCA) before the long matrix write.
suppressWarnings(rm(list = intersect(c("seurat", "hvg_data"), ls())))
invisible(gc(verbose = FALSE))

## ── Write output LOOM via hdf5r ──────────────────────────────────────────────

  if (file.exists(args$output_path)) invisible(file.remove(args$output_path))
h5_out <- H5File$new(args$output_path, mode = "w")
for (grp in c("attrs", "col_attrs", "row_attrs", "layers", "row_graphs", "col_graphs")) h5_out$create_group(grp)
h5_out[["attrs/LOOM_SPEC_VERSION"]] <- "3.0.0"

write_dataset <- function(h5, path, data) {
  path_h5 <- sub("^/", "", path)
  if (h5$exists(path_h5)) {
    parts <- strsplit(path_h5, "/")[[1]]
    parent <- if (length(parts) > 1) h5[[paste(parts[-length(parts)], collapse = "/")]] else h5
    parent$link_delete(parts[length(parts)])
  }
  parts <- strsplit(path_h5, "/")[[1]]
  if (length(parts) > 1) {
    grp_path <- paste(parts[-length(parts)], collapse = "/")
    if (!h5$exists(grp_path)) h5$create_group(grp_path)
  }
  if (is.character(data)) h5[[path_h5]] <- as.character(data)
  else if (is.matrix(data)) h5[[path_h5]] <- data
  else h5[[path_h5]] <- data
}

# Matrix: write dense (n_genes x n_cells) in cell blocks; hdf5r reverses dims on write.
# counts_gxc is genes x cells (CSC dgCMatrix in RAM, or BPCells on disk): a block of cells is a column slice, transposed
# to cells x genes for hdf5r. Only one block is dense in RAM at a time.
write_matrix <- function(h5, counts_gxc, n_cells, n_genes) {
  chunk_g <- min(n_genes, LOOM_CHUNK_GENES); chunk_c <- min(n_cells, LOOM_CHUNK_CELLS)
  space <- H5S$new("simple", dims = c(n_cells, n_genes), maxdims = c(n_cells, n_genes))
  dcpl  <- H5P_DATASET_CREATE$new(); dcpl$set_chunk(c(chunk_c, chunk_g)); dcpl$set_deflate(LOOM_GZIP_LEVEL)
  ds <- h5$create_dataset(name = "matrix", dtype = h5types$H5T_IEEE_F32LE, space = space, dataset_create_pl = dcpl)
  block_sz <- LOOM_CHUNK_CELLS; n_blk <- ceiling(n_cells / block_sz)
  for (b in seq_len(n_blk)) {
    c0 <- (b - 1L) * block_sz + 1L; c1 <- min(b * block_sz, n_cells)
    ds[c0:c1, ] <- t(as.matrix(counts_gxc[, c0:c1, drop = FALSE]))
  }
}

# Minimal identifiers/provenance. _StableID is intentionally not written here:
# parse.v8.py recomputes it after integration.
write_dataset(h5_out, "/col_attrs/CellID",        cell_ids_all)
write_dataset(h5_out, "/col_attrs/_OrigFile",     orig_ident)
write_dataset(h5_out, "/col_attrs/_Batch",        batch_labels)
write_dataset(h5_out, "/row_attrs/Accession",     common_accession)
write_dataset(h5_out, "/row_attrs/Original_Gene", orig_genes_kept)

# Transfer per-cell metadata from the union of inputs (concatenate across cells).
# If a key is missing in a loom, fill only that loom's cell segment with typed
# missing values (numeric -> NaN; string/logical/mixed -> "nan").
for (k in transfer_col_keys) {
  parts <- vector("list", length(headers)); ok <- TRUE
  for (i in seq_along(headers)) {
    if (!(k %in% headers[[i]]$col_keys)) {
      parts[i] <- list(NULL)
      next
    }
    col <- read_attr_vec(headers[[i]]$loom_path, paste0("col_attrs/", k))
    if (length(col) != headers[[i]]$n_cells) {
      add_warning(paste0("Skipping /col_attrs/", k, ": length mismatch in '", headers[[i]]$loom_path, "'."))
      ok <- FALSE
      break
    }
    parts[[i]] <- col
  }
  if (ok) {
    merged <- merge_col_attr_with_missing(parts, headers, k)
    if (!is.null(merged)) write_dataset(h5_out, paste0("/col_attrs/", k), merged)
  }
}

# Transfer per-gene metadata from the first input that carries each key, subset to
# common genes. Parser-recomputed gene annotations are omitted to avoid stale
# values and duplicate-skip warnings after parse.v8.py regenerates them.
all_row_keys <- character(0)
for (h in headers) all_row_keys <- union(all_row_keys, h$row_keys)
transfer_row_keys <- all_row_keys[!vapply(all_row_keys, function(k) {
  is_parser_recomputed_row(k) || is_dropped_row(k)
}, logical(1))]
dropped_row_keys <- all_row_keys[vapply(all_row_keys, is_dropped_row, logical(1))]
if (length(dropped_row_keys) > 0)
  add_warning(paste0("Dropped redundant gene-ID row attrs (using Accession/Gene/Name/Original_Gene instead): ",
                     paste(dropped_row_keys, collapse = ", "), "."))
for (k in transfer_row_keys) {
  src_i <- which(vapply(headers, function(h) k %in% h$row_keys, logical(1)))[1]
  h <- headers[[src_i]]
  keep_idx <- h$first_idx
  vals <- read_attr_vec(h$loom_path, paste0("row_attrs/", k))
  write_dataset(h5_out, paste0("/row_attrs/", k), vals[keep_idx])
}

# Embedding(s): (n_cells x k) in R. Write t() because hdf5r reverses dims, so the file holds
# (n_cells x k) in h5py terms, like every other v8 writer (pca/tsne/umap).
if (!is.null(pca_emb))   write_dataset(h5_out, "/col_attrs/_pca", t(pca_emb))
if (!is.null(embedding)) write_dataset(h5_out, embedding_path, t(embedding))

# Matrix
write_matrix(h5_out, if (use_on_disk) counts_bp else counts_gxc, n_cells, n_genes)
invisible(h5_out$close_all())
cleanup_tmp_dirs()

## ── Minimal JSON ──────────────────────────────────────────────────────────────

result <- list(
  detected_format    = "LOOM",
  input_path         = paste(input_loom_list, collapse = ","),
  output_path        = args$output_path,
  nber_rows          = as.integer(n_genes),
  nber_cols          = as.integer(n_cells),
  integration_method = args$method
)
if (!is.null(embedding_path)) result$output_embedding <- embedding_path
if (args$method %in% c("harmony", "cca", "rpca", "scvi")) {
  result$n_pcs       <- as.integer(n_pcs_used)
  result$n_top_genes <- as.integer(args$n_top_genes)
}
if (use_sketch) result$sketch_cells_per_batch <- SKETCH_CELLS_PER_BATCH
if (!is.null(scvi_info)) result$scvi <- scvi_info[setdiff(names(scvi_info), c("warnings", "displayed_error"))]
if (length(warn_env$w) > 0) result$warnings <- as.list(warn_env$w)

json_str <- toJSON(result, auto_unbox = TRUE, null = "null", na = "null", pretty = FALSE, digits = 7)
if (!is.null(output_json_path)) writeLines(json_str, con = output_json_path) else cat(json_str, "\n")