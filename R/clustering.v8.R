#!/usr/bin/env Rscript
# clustering.R — Clustering on scRNA-seq data from a LOOM file using Seurat v5.
#
# Reads PCA cell embeddings from a LOOM file, builds a kNN graph, runs
# clustering, writes cluster labels into /col_attrs/ of the input LOOM,
# and writes output.json.
#
# Required packages: hdf5r, Seurat (>= 5.0), jsonlite, Matrix, optparse

## ── Phase 0: HELP (no library needed, runs instantly) ────────────────────────

local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE) # loom_lock.R first: it turns the HDF5 lock off before hdf5r loads
  source(file.path(if (length(f)) dirname(sub("^--file=", "", f[1])) else "/srv", "loom_lock.R")) })

HELP_TEXT <- "
Clustering Script — Seurat v5 backend

Reads PCA cell embeddings from a LOOM file, runs Seurat v5 FindNeighbors +
FindClusters, writes cluster labels directly into the input LOOM, and writes
output.json.

Options:
  -f / --file        Input LOOM file.                                       [required]
  --input_meta       Path to the PCA cell embeddings inside the LOOM.       [required]
                       Example: /col_attrs/pca_R_scaled_ln
  --output_meta      Path in /col_attrs/ where cluster labels are stored.   [required]
                       Example: /col_attrs/clusters_R_leiden
  --method           Clustering algorithm:                                  [required]
                       louvain     (algorithm = 1, original Louvain)
                       louvain_mlr (algorithm = 2, Louvain with multilevel refinement)
                       slm         (algorithm = 3, SLM)
                       leiden      (algorithm = 4, Leiden — default in Seurat v5)
  -o / --output_dir  Output folder for output.json. [optional, default: stdout]
  --assay            Seurat assay name.              [default: RNA]

  -- FindNeighbors parameters ─────────────────────────────────────────────────────
  --n_dims           Number of PCA dimensions to use.   [default: all available]
  --n_neighbors      Number of neighbors (k) for kNN.   [default: 20]
  --metric           Distance metric.                    [default: cosine]

  -- FindClusters parameters (defaults match Seurat v5 FindClusters) ──────────────
  --resolution       Clustering resolution. Higher = more clusters. [default: 0.5]
  --seed_use         Random seed.                                     [default: 42]

  --help             Show this message and exit.

Output JSON clustering block:
  tool          str    — always 'Seurat'
  tool_version  str    — installed Seurat version
  method        str    — algorithm name used
  n_dims        int    — number of PCA dimensions used
  n_neighbors   int    — k used for kNN graph
  resolution    num    — resolution parameter
  n_clusters    int    — number of clusters found

Output JSON top-level:
  nber_clusters int  — number of clusters found (legacy key for ASAP UI)

Output JSON metadata entry:
  name          str  — LOOM-internal path of cluster labels (= --output_meta)
  on            str  — always 'CELL'
  type          str  — always 'DISCRETE'
  nber_rows     int  — always 1
  nber_cols     int  — number of cells
  categories    obj  — map of cluster label -> cell count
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

CELL_ID_PATH <- "col_attrs/CellID"
GENE_ID_PATH <- "row_attrs/_StableID"

METHOD_TO_ALGORITHM <- c(louvain = 1L, louvain_mlr = 2L, slm = 3L, leiden = 4L)

SNN_PRUNE       <- 1 / 15    # FindNeighbors prune.SNN default
SNN_BLOCK_CELLS <- 65536L    # SNN columns computed per block (bounds the shared-neighbour product)

## CLI
option_list <- list(
  make_option(c("-f", "--file"),       type = "character", default = NULL,     help = "Input LOOM file. [required]"),
  make_option(c("-o", "--output_dir"), type = "character", default = NULL,     help = "Output folder. [optional, default: stdout]"),
  make_option("--input_meta",          type = "character", default = NULL,     help = "Path to PCA cell embeddings (e.g. /col_attrs/pca_R_scaled_ln). [required]"),
  make_option("--output_meta",         type = "character", default = NULL,     help = "Path for cluster labels (e.g. /col_attrs/clusters_R_leiden). [required]"),
  make_option("--method",              type = "character", default = NULL,     help = "Algorithm: louvain | louvain_mlr | slm | leiden. [required]"),
  make_option("--assay",               type = "character", default = "RNA",    help = "Seurat assay name. [default: RNA]"),
  # FindNeighbors
  make_option("--n_dims",              type = "integer",   default = NULL,     help = "[FindNeighbors] PCA dims to use (NULL = all). [default: NULL]"),
  make_option("--n_neighbors",         type = "integer",   default = 20L,      help = "[FindNeighbors] k for kNN. [default: 20]"),
  make_option("--metric",              type = "character", default = "cosine", help = "[FindNeighbors] Distance metric. [default: cosine]"),
  # FindClusters
  make_option("--resolution",          type = "double",    default = 0.5,      help = "[FindClusters] Resolution. [default: 0.5]"),
  make_option("--seed_use",            type = "integer",   default = 42L,      help = "[FindClusters] Random seed. [default: 42]")
)

parser <- OptionParser(option_list = option_list, add_help_option = FALSE)
args   <- parse_args(parser)

if (is.null(args$file))        ErrorJSON("Missing required argument -f.")
if (is.null(args$input_meta))  ErrorJSON("Missing required argument --input_meta.")
if (is.null(args$output_meta)) ErrorJSON("Missing required argument --output_meta.")
if (is.null(args$method))      ErrorJSON("Missing required argument --method.")

if (!args$method %in% names(METHOD_TO_ALGORITHM)) ErrorJSON(paste0("Unknown method '", args$method, "'. Valid: ", paste(names(METHOD_TO_ALGORITHM), collapse = ", "), "."))
if (!startsWith(args$output_meta, "/")) ErrorJSON(paste0("--output_meta must start with / (e.g. /col_attrs/clusters_R_leiden), got: '", args$output_meta, "'."))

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

# FindNeighbors' Annoy search runs through future_lapply, whose 500 MiB globals cap stopped it at 1.07M cells.
options(future.globals.maxSize = +Inf)

## ── LOOM helpers ──────────────────────────────────────────────────────────────

write_1d_integer <- function(h5, path, vec) {
  # Write a 1D integer vector (cluster labels). No transpose needed.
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

## ── Shared-nearest-neighbour graph ───────────────────────────────────────────
# Same graph as Seurat's ComputeSNN (FindNeighbors, compute.SNN): for cells i and j sharing s of their k neighbours,
# s / (k + (k - s)), entries below `prune` dropped. ComputeSNN forms the whole product A %*% t(A) before pruning: 9.8e8
# entries at 1.07M cells with k = 20, of which 1.8e7 are kept. Here the product is formed and pruned one block of
# columns at a time: same values, same sparse matrix.
compute_snn_blocked <- function(nn_idx, prune, block = SNN_BLOCK_CELLS) {
  n <- nrow(nn_idx)
  k <- ncol(nn_idx)
  A  <- sparseMatrix(i = rep.int(seq_len(n), k), j = as.vector(nn_idx), x = 1, dims = c(n, n))  # A[i, j] = 1: j is a neighbour of i
  At <- t(A)
  blocks <- lapply(seq.int(1L, n, by = block), function(s) {
    S <- A %*% At[, s:min(s + block - 1L, n), drop = FALSE]   # shared-neighbour counts, columns s..e
    S@x <- S@x / (k + (k - S@x))
    S@x[S@x < prune] <- 0
    drop0(S)
  })
  do.call(cbind, blocks)
}

## ── Singleton grouping ───────────────────────────────────────────────────────
# Same result as Seurat 5.5.0's GroupSingletons (FindClusters, group.singletons = TRUE): each one-cell cluster joins the
# cluster with the highest mean SNN weight to it, ties drawn after set.seed(1), in the same order. Seurat indexes the
# graph by cell names for every (singleton, cluster) pair, O(n_cells) each time; here the singleton's graph column (the
# graph is symmetric) gives its neighbours. Installed into Seurat's namespace below; re-check it on a Seurat upgrade.
group_singletons_fast <- function(ids, SNN, group.singletons = TRUE, verbose = TRUE) {
  singletons <- names(x = which(x = table(ids) == 1))
  singletons <- intersect(x = unique(x = ids), singletons)
  if (!group.singletons) {
    ids[which(ids %in% singletons)] <- "singleton"
    return(ids)
  }
  if (length(singletons) == 0) return(ids)
  cluster_names <- setdiff(x = as.character(x = unique(x = ids)), y = singletons)
  lab     <- as.character(ids)
  members <- split(seq_along(lab), factor(lab, levels = unique(lab)))   # cell indices per cluster, in cell order
  connectivity <- setNames(numeric(length(cluster_names)), cluster_names)
  for (s in singletons) {
    cell <- members[[s]]
    rng  <- seq.int(SNN@p[cell] + 1L, length.out = SNN@p[cell + 1L] - SNN@p[cell])
    nbr  <- SNN@i[rng] + 1L
    w    <- SNN@x[rng]
    nbr_lab <- lab[nbr]
    connectivity[] <- 0                                    # mean SNN weight is 0 where no neighbour
    for (j in intersect(cluster_names, nbr_lab)) {
      cells_j <- members[[j]]
      v   <- numeric(length(cells_j))
      sel <- nbr_lab == j
      v[match(nbr[sel], cells_j)] <- w[sel]
      connectivity[j] <- mean(x = v)                       # = mean(SNN[i.cells, j.cells]) in Seurat
    }
    m  <- max(connectivity, na.rm = TRUE)
    mi <- which(x = connectivity == m, arr.ind = TRUE)
    set.seed(1)
    closest_cluster <- sample(x = names(x = connectivity[mi]), 1)
    lab[cell] <- closest_cluster
    members[[closest_cluster]] <- sort(c(members[[closest_cluster]], cell))
  }
  ids <- setNames(lab, names(ids))
  if (verbose) message(paste(length(singletons), "singletons identified.", length(unique(ids)), "final clusters."))
  ids
}
assignInNamespace("GroupSingletons", group_singletons_fast, ns = "Seurat")

## ── Result skeleton ───────────────────────────────────────────────────────────

result <- list(
  parameters  = list(),
  clustering  = list(tool = "Seurat", tool_version = seurat_version,
                     method = args$method, n_dims = -1L,
                     n_neighbors = args$n_neighbors, resolution = args$resolution,
                     n_clusters = -1L),
  metadata    = list(),
  wait_time   = 0L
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
  ErrorJSON(paste0("Input '", args$input_meta, "' holds one value per cell, not a dimension reduction. Clustering needs ",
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

result$parameters <- list(
  loom_path        = input_path,
  input_loom_path  = args$input_meta,
  output_loom_path = args$output_meta,
  method           = args$method,
  n_dims           = n_dims,
  n_neighbors      = args$n_neighbors,
  metric           = args$metric,
  resolution       = args$resolution,
  seed_use         = args$seed_use
)
result$clustering$n_dims <- n_dims

## ── Create Seurat object with PCA reduction, build kNN, and cluster ───────────

fake_counts <- Matrix::Matrix(0, nrow = 1L, ncol = n_cells, sparse = TRUE,
                               dimnames = list("dummy_gene", cell_ids))
seurat_obj  <- suppressWarnings(CreateSeuratObject(counts = fake_counts, assay = args$assay, project = "clustering_r"))

seurat_obj[["pca"]] <- CreateDimReducObject(
  embeddings = emb_cxp,
  key        = "PC_",
  assay      = args$assay
)

# kNN search of FindNeighbors (Annoy, same index), then the SNN graph built in blocks (compute_snn_blocked).
nn <- capture_warnings(suppressMessages(FindNeighbors(
  Embeddings(seurat_obj, reduction = "pca")[, seq_len(n_dims), drop = FALSE],
  k.param          = args$n_neighbors,
  return.neighbor  = TRUE,
  annoy.metric     = args$metric,
  verbose          = FALSE
)))
snn <- compute_snn_blocked(Indices(nn), prune = SNN_PRUNE)
rm(nn)
dimnames(snn) <- list(cell_ids, cell_ids)
snn <- as.Graph(snn)
DefaultAssay(snn) <- args$assay
seurat_obj[[paste0(args$assay, "_snn")]] <- snn
rm(snn)

seurat_obj <- capture_warnings(suppressMessages(FindClusters(
  seurat_obj,
  algorithm   = METHOD_TO_ALGORITHM[[args$method]],
  resolution  = args$resolution,
  random.seed = args$seed_use,
  verbose     = FALSE
)))

cluster_labels <- as.integer(Idents(seurat_obj)) - 1L   # 0-based cluster ids
n_clusters     <- length(unique(cluster_labels))
result$clustering$n_clusters <- n_clusters

## ── Write cluster labels into the LOOM ───────────────────────────────────────

ret     <- open_loom_with_retry(input_path, mode = "a")
h5_loom <- ret$h5
result$wait_time <- result$wait_time + ret$wait_time

out_path_h5 <- sub("^/", "", args$output_meta)
if (h5_loom$exists(out_path_h5)) {
  warn_env$w <- c(warn_env$w, paste0("Path '", args$output_meta, "' already exists and will be overwritten."))
}
size_cl <- write_1d_integer(h5_loom, out_path_h5, cluster_labels)
h5_loom$close_all()

## ── Metadata + JSON ──────────────────────────────────────────────────────────
# Same DISCRETE metadata shape as parse.v8 / legacy clustering (categories for Annot.nber_cats).
categories <- as.list(table(cluster_labels))
result$nber_clusters <- as.integer(n_clusters)

result$metadata <- list(list(
  name         = args$output_meta,
  on           = "CELL",
  type         = "DISCRETE",
  nber_rows    = 1L,
  nber_cols    = as.integer(n_cells),
  categories   = categories,
  dataset_size = as.integer(size_cl),
  imported     = 0L
))

if (length(warn_env$w) > 0) result$warnings <- as.list(warn_env$w)

json_str <- toJSON(result, auto_unbox = TRUE, null = "null", na = "null", pretty = FALSE, digits = 7)
if (!is.null(output_json_path)) writeLines(json_str, con = output_json_path) else cat(json_str, "\n")