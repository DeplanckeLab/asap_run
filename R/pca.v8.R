#!/usr/bin/env Rscript
# pca.R — PCA on scRNA-seq data from a LOOM file using Seurat v5.
#
# Reads a LOOM file, runs PCA, appends cell embeddings into the input LOOM,
# and writes output.json.
#
# Required packages: hdf5r, Seurat (>= 5.0), jsonlite, Matrix, optparse

## ── Phase 0: HELP (no library needed, runs instantly) ────────────────────────

local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE) # loom_lock.R first: it turns the HDF5 lock off before hdf5r loads
  source(file.path(if (length(f)) dirname(sub("^--file=", "", f[1])) else "/srv", "loom_lock.R")) })

HELP_TEXT <- "
PCA Script — Seurat v5 backend

Reads a LOOM file, runs Seurat v5 RunPCA, appends cell embeddings directly
into the input LOOM file, and writes output.json.

Options:
  -f / --file        Input LOOM file.                                       [required]
  --input_meta       Path to the scaled/normalized matrix inside the LOOM.  [required]
                       Examples: /layers/scaled   /layers/normalized_ln
  --output_meta      Path where cell embeddings (cells x n_pcs) are stored  [required]
                     in the LOOM file.
                       Examples: /col_attrs/pca   /col_attrs/pca_1_scaled_ln
  --method           PCA method: RunPCA                                     [required]
  -o / --output_dir  Output folder for output.json. [optional, default: stdout]
  --assay            Seurat assay name.              [default: RNA]

  -- RunPCA parameters (defaults match Seurat v5 RunPCA) --------------------------
  --n_pcs            Number of principal components to compute.  [default: 50]
  --features         Path to a LOOM /row_attrs/ dataset with 0/1 flags
                       identifying which genes to use for PCA
                       (e.g. /row_attrs/highly_variable).
                       NULL = use all genes.                      [default: NULL]
  --weight_by_var    Weight cell embeddings by variance.         [default: TRUE]
  --seed_use         Random seed.                                 [default: 42]

  The matrix is read in blocks of cells by parallel readers, then RunPCA's steps run on it (flagged genes without
  variance dropped, RowVar total variance, set.seed + irlba on cells x features, not centered).
  From 100,000 cells the same decomposition is computed exactly instead of with irlba: the features x features matrix
  X'X (X = cells x features, not centered, as RunPCA) is accumulated from a sparse copy of X - minimum(gene) by
  parallel workers, its top n_pcs eigenvectors are the loadings (eigen, or above 1000 features RSpectra, with its
  matrix-vector products split over the parallel workers above 8192 features), and the
  embeddings are X %*% loadings (weight_by_var) or that divided by the singular values. Each loading vector is signed
  so that its largest entry is positive (irlba's signs are arbitrary).

  --help             Show this message and exit.

Output JSON pca_sc block:
  tool             str    — always 'Seurat'
  tool_version     str    — installed Seurat version
  n_pcs            int    — number of PCs computed
  n_features       int    — number of genes used for PCA
  variance         array  — variance explained per PC
  variance_ratio   array  — fraction of variance explained per PC

Output JSON metadata entry:
  name          str  — LOOM-internal path of cell embeddings (= --output_meta)
  on            str  — always 'CELL'
  type          str  — always 'NUMERIC'
  nber_rows     int  — number of PCs
  nber_cols     int  — number of cells
  dataset_size  int  — on-disk compressed size in bytes
  imported      int  — always 0

Mandatory parameters: -f/--file, --input_meta, --output_meta, --method
"

argv <- commandArgs(trailingOnly = TRUE)
if (length(argv) == 0 || "--help" %in% argv || "-h" %in% argv) { cat(HELP_TEXT); quit(save = "no", status = 0) }

## ── Phase 1: minimal imports for argument parsing and error handling ──────────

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

LARGE_DATA_CELLS <- 100000L  # from this many cells, exact PCA from X'X instead of irlba (see below)
READ_BLOCK_CELLS <- 1024L    # cells per streamed block (whole 1024-cell chunks)
GROUP_BLOCKS     <- 16L      # blocks per reader task
MAX_WORKERS      <- 16L      # forked reader processes at most
GRAM_PANELS      <- 8L       # X'X is computed in 8 gene panels per worker (bounds each worker's memory)
FILL_BLOCKS      <- 4L       # blocks per reader task when the sparse matrix is filled (bounds the parent's buffers)
EIGEN_FULL_MAX   <- 1000L    # up to this many features, eigen() (LAPACK); above, RSpectra::eigs_sym for the top n_pcs
EIGS_PARALLEL_MIN <- 8192L   # above this many features, eigs_sym's matrix-vector products run in parallel workers
DENSE_FRACTION   <- 0.5      # from this fraction of values away from their gene's minimum, X'X is summed from dense blocks
GRAM_MEM_BYTES   <- 16 * 1024^3  # dense X'X: memory for the workers' partial sums (about 3 copies of X'X per worker)
                             # (below, a ~45 ms round trip to 16 workers costs more than RSpectra's own product)

CELL_ID_PATH <- "col_attrs/CellID"
GENE_ID_PATH <- "row_attrs/_StableID"

## CLI
option_list <- list(
  make_option(c("-f", "--file"),       type = "character", default = NULL,  help = "Input LOOM file. [required]"),
  make_option(c("-o", "--output_dir"), type = "character", default = NULL,  help = "Output folder for output.json. [optional, default: stdout]"),
  make_option("--input_meta",          type = "character", default = NULL,  help = "Path to the matrix to run PCA on. [required]"),
  make_option("--output_meta",         type = "character", default = NULL,  help = "Path for cell embeddings in the LOOM (e.g. /col_attrs/pca). [required]"),
  make_option("--method",              type = "character", default = NULL,  help = "PCA method: RunPCA. [required]"),
  make_option("--assay",               type = "character", default = "RNA", help = "Seurat assay name. [default: RNA]"),
  make_option("--n_pcs",               type = "integer",   default = 50L,   help = "[RunPCA] Number of PCs. [default: 50]"),
  make_option("--features",            type = "character", default = NULL,  help = "[RunPCA] LOOM /row_attrs/ path with 0/1 HVG flags (NULL = all genes). [default: NULL]"),
  make_option("--weight_by_var",       type = "logical",   default = TRUE,  help = "[RunPCA] Weight embeddings by variance. [default: TRUE]"),
  make_option("--seed_use",            type = "integer",   default = 42L,   help = "[RunPCA] Random seed. [default: 42]")
)

parser <- OptionParser(option_list = option_list, add_help_option = FALSE)
args   <- parse_args(parser)

if (is.null(args$file))        ErrorJSON("Missing required argument -f.")
if (is.null(args$input_meta))  ErrorJSON("Missing required argument --input_meta.")
if (is.null(args$output_meta)) ErrorJSON("Missing required argument --output_meta.")
if (is.null(args$method))      ErrorJSON("Missing required argument --method.")

valid_methods <- c("RunPCA")
if (!args$method %in% valid_methods) ErrorJSON(paste0("Unknown method '", args$method, "'. Valid: ", paste(valid_methods, collapse = ", "), "."))
if (!startsWith(args$output_meta, "/")) ErrorJSON(paste0("--output_meta must start with / (e.g. /col_attrs/pca), got: '", args$output_meta, "'."))

input_path <- normalizePath(args$file, mustWork = FALSE)
if (!file.exists(input_path)) ErrorJSON(paste0("Input LOOM file not found: ", args$file))

out_dir          <- if (!is.null(args$output_dir)) normalizePath(args$output_dir, mustWork = FALSE) else NULL
if (!is.null(out_dir)) dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
output_json_path <- if (!is.null(out_dir)) file.path(out_dir, OUTPUT_JSON_NAME) else NULL

## ── Phase 2: heavy imports ────────────────────────────────────────────────────

suppressPackageStartupMessages({
  library(hdf5r)
  library(Matrix)
})

seurat_version <- tryCatch(as.character(packageVersion("Seurat")), error = function(e) "0.0.0")
if (numeric_version(seurat_version) < numeric_version("5.0.0")) ErrorJSON(paste0("Seurat v5 required (found v", seurat_version, ")."))

## ── LOOM helpers ──────────────────────────────────────────────────────────────

write_2d_dataset <- function(h5, path, mat, dim1, dim2) {
  # Write a (dim1 x dim2) matrix. Same transpose trick as normalize/scaling:
  # write t(mat) with dims = c(dim2, dim1) to match Python/h5py on-disk layout.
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
  if (!identical(dim(mat), c(as.integer(dim1), as.integer(dim2)))) stop("write_2d_dataset: matrix is ", paste(dim(mat), collapse = " x "), ", expected ", dim1, " x ", dim2)
  ds[1:dim2, 1:dim1] <- matrix(as.numeric(t(mat)), nrow = dim2, ncol = dim1)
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
  pca_sc     = list(tool = "Seurat", tool_version = seurat_version,
                    n_pcs = args$n_pcs, n_features = -1L,
                    variance = NULL, variance_ratio = NULL),
  metadata   = list(),
  wait_time  = 0L
)

## ── Read the LOOM metadata (the matrix is streamed below) ─────────────────────

ret   <- open_loom_with_retry(input_path, mode = "r")
h5_in <- ret$h5
result$wait_time <- result$wait_time + ret$wait_time

src_path <- sub("^/", "", args$input_meta)
if (!h5_in$exists(src_path)) ErrorJSON(paste0("Source path '", args$input_meta, "' not found in LOOM file."))

dims   <- h5_in[[src_path]]$dims   # hdf5r order: reversed from h5py
ra_len <- h5_in[[GENE_ID_PATH]]$dims
ca_len <- h5_in[[CELL_ID_PATH]]$dims
# Python-written (h5py genes x cells) reads as cells x genes here; a square matrix is taken as Python-written.
cells_dim1 <- length(dims) == 2 && dims[1] == ca_len && dims[2] == ra_len
if (!cells_dim1 && !(length(dims) == 2 && dims[1] == ra_len && dims[2] == ca_len))
  ErrorJSON(paste0("Source path '", args$input_meta, "' is not a genes x cells matrix (", paste(dims, collapse = " x "), ")."))
n_genes <- as.integer(ra_len)
n_cells <- as.integer(ca_len)

# Read HVG flags if --features is provided
if (!is.null(args$features)) {
  hvg_path <- sub("^/", "", args$features)
  if (!h5_in$exists(hvg_path)) ErrorJSON(paste0("--features path '", args$features, "' not found in LOOM file."))
  hvg_flags <- as.integer(h5_in[[hvg_path]][])
  if (length(hvg_flags) != n_genes) ErrorJSON(paste0("--features dataset length (", length(hvg_flags), ") does not match number of genes (", n_genes, ")."))
  feat_idx <- which(hvg_flags == 1L)
  if (length(feat_idx) == 0) ErrorJSON("No genes selected by --features (all flags are 0).")
} else {
  feat_idx <- seq_len(n_genes)
}
h5_in$close_all()   # the readers are forked: no file open in the parent

## ── Cap n_pcs ─────────────────────────────────────────────────────────────────

n_pcs_actual <- min(args$n_pcs, length(feat_idx) - 1L, n_cells - 1L)
if (n_pcs_actual < args$n_pcs) {
  warn_env$w <- c(warn_env$w, paste0("n_pcs capped from ", args$n_pcs, " to ", n_pcs_actual, " (min(n_features, n_cells) - 1)."))
}

result$parameters <- list(
  loom_path        = input_path,
  input_loom_path  = args$input_meta,
  output_loom_path = args$output_meta,
  method           = args$method,
  n_pcs            = n_pcs_actual,
  features         = args$features,
  weight_by_var    = args$weight_by_var,
  seed_use         = args$seed_use
)
result$pca_sc$n_pcs      <- n_pcs_actual
result$pca_sc$n_features <- length(feat_idx)

## ── Streamed reads over cell blocks (forked readers) ──────────────────────────

n_threads <- suppressWarnings(as.integer(Sys.getenv("OMP_NUM_THREADS", "")))
if (is.na(n_threads) || n_threads < 1L) n_threads <- parallel::detectCores()
block_starts <- seq.int(1L, n_cells, by = READ_BLOCK_CELLS)
block_groups <- split(block_starts, ceiling(seq_along(block_starts) / GROUP_BLOCKS))
n_workers    <- max(1L, min(MAX_WORKERS, n_threads, length(block_groups)))
group_waves  <- split(block_groups, ceiling(seq_along(block_groups) / n_workers))   # one group per worker at a time

# Cells r0:r1, genes `cols` (sorted) as a dense cells x genes matrix (doubles, as hdf5r reads them).
read_block <- function(ds, r0, r1, cols) {
  g1 <- max(cols)
  d  <- if (cells_dim1) ds[r0:r1, 1:g1, drop = FALSE] else t(ds[1:g1, r0:r1, drop = FALSE])
  if (length(cols) == g1) d else d[, cols, drop = FALSE]
}

# fn(ds, r0, r1) on each block of the given groups, in forked workers; results in block order. With sum = TRUE, one result
# per group: the sum of its blocks' results.
map_groups <- function(groups, fn, sum = FALSE, n_par = n_workers) {
  task <- function(starts) tryCatch({
    h5 <- open_loom_with_retry(input_path, mode = "r", fail = stop)$h5   # another process may hold a write lock
    on.exit(h5$close_all())
    ds <- h5[[src_path]]
    # gc() after each block: a worker inherits the parent's heap size as its collection threshold, so with the sparse
    # matrix being filled in the parent it would otherwise keep several GB of read buffers before collecting them
    one <- function(r0) { r <- fn(ds, r0, min(r0 + READ_BLOCK_CELLS - 1L, n_cells)); invisible(gc()); r }
    if (!sum) return(lapply(starts, one))
    acc <- NULL
    for (r0 in starts) { r <- one(r0); acc <- if (is.null(acc)) r else acc + r; rm(r) }
    list(acc)
  }, error = function(e) structure(list(message = conditionMessage(e)), class = "block_error"))
  res <- parallel::mclapply(groups, task, mc.cores = n_par, mc.preschedule = TRUE)
  for (r in res) {
    if (is.null(r) || inherits(r, "try-error"))
      ErrorJSON(paste0("Reading ", args$input_meta, " failed: a reader process stopped (out of memory?)."))
    if (inherits(r, "block_error")) ErrorJSON(paste0("Reading ", args$input_meta, " failed: ", r$message))
  }
  unlist(res, recursive = FALSE)
}

# Per gene: minimum, maximum, number of cells at the minimum, mean and sum of squared deviations (Chan et al. merge).
block_stats <- function(d) {
  mn <- matrixStats::colMins(d)
  m  <- colMeans(d)
  list(n = as.numeric(nrow(d)), min = mn, max = matrixStats::colMaxs(d), cnt = colSums(d == rep(mn, each = nrow(d))),
       mean = m, M2 = colSums((d - rep(m, each = nrow(d)))^2))
}
merge_stats <- function(a, b) {
  if (is.null(a)) return(b)
  n <- a$n + b$n
  delta <- b$mean - a$mean
  list(n = n, min = pmin(a$min, b$min), max = pmax(a$max, b$max),
       cnt = ifelse(a$min < b$min, a$cnt, ifelse(a$min > b$min, b$cnt, a$cnt + b$cnt)),
       mean = a$mean + delta * (b$n / n), M2 = a$M2 + b$M2 + delta^2 * (a$n * b$n / n))
}

## ── PrepDR5: drop features without variance ───────────────────────────────────

# Each flagged gene is kept when its own variance is > 0. (The former script let Seurat 5.5.0 PrepDR5 do it with
# features[features.var > 0], features.var computed on ALL genes: feature j was tested on gene j of the matrix, so with
# --features on a layer whose other rows are constant, as scaling --features writes them, most flagged genes were dropped.)
need <- feat_idx
st   <- NULL
for (g in group_waves) {
  for (b in map_groups(g, function(ds, r0, r1) block_stats(read_block(ds, r0, r1, need)))) st <- merge_stats(st, b)
}
keep    <- !is.na(st$max) & st$max > st$min                 # var > 0
kept    <- feat_idx[keep]                                   # genes used, in gene order
kept_in <- match(kept, need)
if (length(kept) == 0) ErrorJSON("None of the requested features have any variance.")
n_kept  <- length(kept)
npcs    <- min(n_pcs_actual, n_kept - 1L)                   # RunPCA.default: min(npcs, nrow(object) - 1)

## ── RunPCA.default (approx = TRUE): irlba on cells x features ─────────────────

if (n_cells < LARGE_DATA_CELLS) {
  # Dense cells x features matrix, as t(object) in RunPCA.default
  A <- matrix(0, nrow = n_cells, ncol = n_kept)
  for (g in group_waves) {
    for (b in map_groups(g, function(ds, r0, r1) list(r0 = r0, d = read_block(ds, r0, r1, kept)))) {
      A[b$r0:(b$r0 + nrow(b$d) - 1L), ] <- b$d
    }
  }
  # total.variance <- sum(RowVar(object)): RowVar is per feature, so it is computed on feature slices
  row_var <- unlist(lapply(split(seq_len(n_kept), ceiling(seq_len(n_kept) / 256L)),
                           function(j) Seurat:::RowVar(t(A[, j, drop = FALSE]))))
  total_variance <- sum(row_var)
} else {
  # Exact PCA. irlba on X (cells x features, not centered) approximates its top singular triplets; they are computed
  # here from X'X = V D^2 V'. X'X is accumulated from S = X - min(gene), sparse whatever the layer (scaled zeros all
  # sit at the gene's minimum): X'X = S'S + s m' + m s' + n m m', with m the gene minima and s the column sums of S.
  gmin  <- st$min[kept_in]
  nnz_g <- n_cells - st$cnt[kept_in]
  if (anyNA(gmin) || anyNA(nnz_g)) ErrorJSON(paste0(args$input_meta, " contains NaN values: PCA needs finite values."))
  nnz <- sum(as.numeric(nnz_g))
  total_variance <- sum(st$M2[kept_in] / (n_cells - 1))
  # A dense layer (SCTransform residuals: nearly every value differs from its gene's minimum) would take 12 bytes per
  # value as S, more than R's 2^31 values for most of them at 1 million cells: X'X is then summed over blocks of cells,
  # and X V is computed by reading the blocks again.
  dense_input <- nnz >= 2^31 || nnz > DENSE_FRACTION * as.numeric(n_kept) * n_cells
  if (dense_input) {
    gram_par <- max(1L, min(n_workers, floor(GRAM_MEM_BYTES / (3 * 8 * as.numeric(n_kept)^2))))
    XtX <- matrix(0, n_kept, n_kept)
    for (g in split(block_groups, ceiling(seq_along(block_groups) / gram_par))) {
      for (b in map_groups(g, function(ds, r0, r1) crossprod(read_block(ds, r0, r1, kept)), sum = TRUE, n_par = gram_par)) XtX <- XtX + b
      invisible(gc())
    }
    message("X'X from dense blocks: ", n_kept, " features, ", gram_par, " workers")
    if (n_kept > EIGS_PARALLEL_MIN) {
      panels <- unname(split(seq_len(n_kept), ceiling(seq_len(n_kept) / ceiling(n_kept / (GRAM_PANELS * n_workers)))))
      G <- lapply(panels, function(j) XtX[, j, drop = FALSE])
    } else {
      panels <- list(seq_len(n_kept))
      G <- list(XtX)
    }
    rm(XtX)
  } else {
    # S as features x cells (one column per cell), filled in cell order as the blocks are read
    sp_x <- numeric(nnz)
    sp_i <- integer(nnz)
    sp_p <- integer(n_cells + 1L)
    pos  <- 0
    fill_groups <- split(block_starts, ceiling(seq_along(block_starts) / FILL_BLOCKS))
    for (g in split(fill_groups, ceiling(seq_along(fill_groups) / n_workers))) {
      blocks <- map_groups(g, function(ds, r0, r1) {
        d <- t(read_block(ds, r0, r1, kept)) - gmin   # features x cells
        list(r0 = r0, sp = as(d, "CsparseMatrix"))
      })
      for (b in blocks) {
        k <- length(b$sp@x)
        if (pos + k > nnz) ErrorJSON(paste0("Reading ", args$input_meta, " failed: the matrix changed between reads."))
        if (k > 0) {
          sp_x[pos + seq_len(k)] <- b$sp@x
          sp_i[pos + seq_len(k)] <- b$sp@i
        }
        sp_p[b$r0 + seq_len(ncol(b$sp))] <- as.integer(pos + b$sp@p[-1L])
        pos <- pos + k
      }
      rm(blocks)
      invisible(gc())   # the parent's collection threshold is large too: free each wave's buffers now
    }
    if (pos != nnz) ErrorJSON(paste0("Reading ", args$input_meta, " failed: the matrix changed between reads."))
    S <- new("dgCMatrix", i = sp_i, p = sp_p, x = sp_x, Dim = c(n_kept, n_cells))
    rm(sp_i, sp_x, sp_p)
    s_sum <- Matrix::rowSums(S)

    # X'X by gene panels in forked workers (S is shared copy-on-write); panels hold similar numbers of non-zeros.
    # G[[k]] = X'X[, panels[[k]]] (panels are consecutive feature ranges)
    n_panels <- min(n_kept, GRAM_PANELS * n_workers)
    panel_id <- pmin(n_panels, 1L + floor((cumsum(as.numeric(nnz_g)) - nnz_g / 2) / (nnz / n_panels)))
    panels   <- unname(split(seq_len(n_kept), panel_id))
    G        <- vector("list", length(panels))
    for (w in split(seq_along(panels), ceiling(seq_along(panels) / n_workers))) {
      res <- parallel::mclapply(panels[w], function(j) tryCatch({
        Gj <- as.matrix(Matrix::tcrossprod(S, S[j, , drop = FALSE]))
        Gj + outer(s_sum, gmin[j]) + outer(gmin, s_sum[j]) + n_cells * outer(gmin, gmin[j])
      }, error = function(e) structure(list(message = conditionMessage(e)), class = "block_error")),
      mc.cores = n_workers, mc.preschedule = TRUE)
      for (k in seq_along(w)) {
        r <- res[[k]]
        if (is.null(r) || inherits(r, "try-error")) ErrorJSON("PCA failed: a worker process stopped (out of memory?).")
        if (inherits(r, "block_error")) ErrorJSON(paste0("PCA failed: ", r$message))
        G[[w[k]]] <- r
      }
      rm(res, r)
      invisible(gc())
    }
  }

  # Top npcs eigenvectors of X'X: the right singular vectors of X (the feature loadings)
  if (n_kept <= EIGEN_FULL_MAX) {
    XtX <- matrix(0, n_kept, n_kept)
    for (k in seq_along(panels)) XtX[, panels[[k]]] <- G[[k]]
    rm(G)
    e <- eigen(XtX, symmetric = TRUE)
    rm(XtX)
    lambda <- e$values[seq_len(npcs)]
    V      <- e$vectors[, seq_len(npcs), drop = FALSE]
    message("eigen: ", n_kept, " features")
  } else if (n_kept <= EIGS_PARALLEL_MIN) {
    # RSpectra on the whole matrix: a product takes a few ms here, less than a round trip to parallel workers
    XtX <- matrix(0, n_kept, n_kept)
    for (k in seq_along(panels)) XtX[, panels[[k]]] <- G[[k]]
    rm(G)
    e <- RSpectra::eigs_sym(XtX, k = npcs, which = "LA", opts = list(maxitr = 10000L))
    rm(XtX)
    if (e$nconv < npcs) ErrorJSON(paste0("PCA failed: ", e$nconv, " of ", npcs, " eigenvectors converged."))
    o      <- order(e$values, decreasing = TRUE)
    lambda <- e$values[o]
    V      <- e$vectors[, o, drop = FALSE]
    message("RSpectra::eigs_sym: ", n_kept, " features, ", e$niter, " restarts, ", e$nops, " matrix-vector products")
  } else {
    # RSpectra's own product with a dense matrix runs on one core (15 of 45 min for 29,000 features at 1M cells).
    # Persistent forked workers hold the panels (copy-on-write, nothing copied) and each computes its rows of
    # X'X x: y[panels[[k]]] = t(G[[k]]) %*% x, X'X being symmetric. Workers get panels with similar numbers of columns.
    # Their number does not depend on the number of cells (n_workers does: 7 at 100,000 cells).
    n_prod   <- max(1L, min(MAX_WORKERS, n_threads, length(panels)))
    cols     <- lengths(panels)
    share_id <- pmin(n_prod, 1L + floor((cumsum(as.numeric(cols)) - cols / 2) / (n_kept / n_prod)))
    shares   <- unname(split(seq_along(panels), share_id))
    cl <- tryCatch(parallel::makeForkCluster(length(shares)),
                   error = function(err) ErrorJSON(paste0("PCA failed: could not start the worker processes (", conditionMessage(err), ").")))
    # matprod "blas": no NaN scan of each panel before every product (X'X is finite); same BLAS product otherwise
    parallel::clusterApply(cl, shares, function(s) { assign("panel_share", s, envir = globalenv()); options(matprod = "blas"); NULL })
    share_product <- function(x) lapply(panel_share, function(k) drop(crossprod(G[[k]], x)))   # runs in a worker
    xtx_product <- function(x, args) {
      parts <- parallel::clusterCall(cl, share_product, x)
      y <- numeric(n_kept)
      for (s in seq_along(shares)) for (i in seq_along(shares[[s]])) y[panels[[shares[[s]][i]]]] <- parts[[s]][[i]]
      y
    }
    t0 <- proc.time()[["elapsed"]]
    e <- tryCatch(RSpectra::eigs_sym(xtx_product, k = npcs, n = n_kept, which = "LA", opts = list(maxitr = 10000L)),
                  error = function(err) ErrorJSON(paste0("PCA failed: ", conditionMessage(err))))
    parallel::stopCluster(cl)
    rm(G, cl)
    if (e$nconv < npcs) ErrorJSON(paste0("PCA failed: ", e$nconv, " of ", npcs, " eigenvectors converged."))
    o      <- order(e$values, decreasing = TRUE)
    lambda <- e$values[o]
    V      <- e$vectors[, o, drop = FALSE]
    message("RSpectra::eigs_sym: ", n_kept, " features, ", e$niter, " restarts, ", e$nops, " matrix-vector products in ",
            length(shares), " workers, ", round(proc.time()[["elapsed"]] - t0), " s")
  }
  rm(e)
  sgn <- sign(V[cbind(max.col(abs(t(V)), ties.method = "first"), seq_len(npcs))])
  V   <- V * rep(sgn, each = n_kept)
  d   <- sqrt(pmax(lambda, 0))

  XV <- matrix(0, n_cells, npcs)
  if (dense_input) {
    # X V from the blocks read again
    for (g in group_waves) {
      for (b in map_groups(g, function(ds, r0, r1) list(r0 = r0, xv = read_block(ds, r0, r1, kept) %*% V))) {
        XV[b$r0:(b$r0 + nrow(b$xv) - 1L), ] <- b$xv
      }
      invisible(gc())
    }
  } else {
    # X V = S'V + 1 (m'V), by cell ranges in forked workers
    ranges <- split(seq_len(n_cells), ceiling(seq_len(n_cells) / ceiling(n_cells / (GRAM_PANELS * n_workers))))
    for (w in split(ranges, ceiling(seq_along(ranges) / n_workers))) {
      res <- parallel::mclapply(w, function(r) tryCatch(as.matrix(Matrix::crossprod(S[, r, drop = FALSE], V)),
        error = function(e) structure(list(message = conditionMessage(e)), class = "block_error")),
        mc.cores = n_workers, mc.preschedule = TRUE)
      for (k in seq_along(w)) {
        r <- res[[k]]
        if (is.null(r) || inherits(r, "try-error")) ErrorJSON("PCA failed: a worker process stopped (out of memory?).")
        if (inherits(r, "block_error")) ErrorJSON(paste0("PCA failed: ", r$message))
        XV[w[[k]], ] <- r
      }
      rm(res, r)
      invisible(gc())
    }
    rm(S)
    XV <- XV + rep(drop(crossprod(gmin, V)), each = n_cells)
  }
  # Same outputs as irlba's: u = X V / d, so u %*% diag(d) = X V
  pca.results <- list(d = d, u = XV / rep(ifelse(d > 0, d, Inf), each = n_cells), XV = XV)
  rm(XV)
}
rm(st)
invisible(gc())

if (n_cells < LARGE_DATA_CELLS) {
  if (!is.null(args$seed_use)) set.seed(seed = args$seed_use)
  pca.results <- capture_warnings(irlba::irlba(A = A, nv = npcs))
  rm(A)
  message("irlba: ", pca.results$iter, " restarts, ", pca.results$mprod, " matrix-vector products")
}
sdev <-pca.results$d / sqrt(max(1, n_cells - 1))
cell_embeddings <- if (!isTRUE(args$weight_by_var)) pca.results$u else if (!is.null(pca.results$XV)) pca.results$XV else pca.results$u %*% diag(pca.results$d)   # (n_cells x n_pcs)

# RunPCA can return fewer PCs than requested (zero-variance features are dropped, npcs is capped)
if (ncol(cell_embeddings) < n_pcs_actual) {
  warn_env$w <- c(warn_env$w, paste0("RunPCA returned ", ncol(cell_embeddings), " PCs instead of ", n_pcs_actual, "."))
  n_pcs_actual <- ncol(cell_embeddings)
  result$parameters$n_pcs <- n_pcs_actual
  result$pca_sc$n_pcs     <- n_pcs_actual
}
stdev           <- sdev[seq_len(n_pcs_actual)]
variance        <- stdev^2
# Fraction of the total variance of the input features (as scanpy's variance_ratio), not of the computed PCs only
if (is.null(total_variance) || !is.finite(total_variance) || total_variance <= 0) total_variance <- sum(variance)
variance_ratio  <- variance / total_variance

result$pca_sc$variance       <- as.numeric(variance)
result$pca_sc$variance_ratio <- as.numeric(variance_ratio)

## ── Append cell embeddings into the LOOM ─────────────────────────────────────

ret     <- open_loom_with_retry(input_path, mode = "a")
h5_loom <- ret$h5
result$wait_time <- result$wait_time + ret$wait_time

out_path_h5 <- sub("^/", "", args$output_meta)
if (h5_loom$exists(out_path_h5)) {
  warn_env$w <- c(warn_env$w, paste0("Path '", args$output_meta, "' already exists and will be overwritten."))
}
size_ce <- write_2d_dataset(h5_loom, out_path_h5, cell_embeddings, n_cells, n_pcs_actual)
h5_loom$close_all()

## ── Metadata + JSON ──────────────────────────────────────────────────────────

result$metadata <- list(list(
  name         = args$output_meta,
  on           = "CELL",
  type         = "NUMERIC",
  nber_rows    = as.integer(n_pcs_actual),
  nber_cols    = as.integer(n_cells),
  dataset_size = as.integer(size_ce),
  imported     = 0L
))

if (length(warn_env$w) > 0) result$warnings <- as.list(warn_env$w)

json_str <- toJSON(result, auto_unbox = TRUE, null = "null", na = "null", pretty = FALSE, digits = 7)
if (!is.null(output_json_path)) writeLines(json_str, con = output_json_path) else cat(json_str, "\n")
