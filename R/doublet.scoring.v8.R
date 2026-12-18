#!/usr/bin/env Rscript
# doublet_score.R — Doublet scoring from a LOOM file using DoubletFinder.

## File locks of the project Loom: a copy of loom_lock.R (see there), first, before hdf5r loads. Kept inline because
## asap_web mounts this script alone over older asap_run images (Basic.asap_run_script_overlay_mount_args), which
## have no /srv/loom_lock.R. Keep both in sync.
Sys.setenv(HDF5_USE_FILE_LOCKING = "FALSE")

LOOM_WRITE_LOCKS <- new.env()

# TRUE once no job writes path (waits up to max_wait seconds), FALSE if one still does.
loom_wait_no_writer <- function(path, max_wait) {
  key <- normalizePath(path, mustWork = FALSE)
  if (!is.null(LOOM_WRITE_LOCKS[[key]])) return(TRUE) # this script holds the write lock
  status <- suppressWarnings(system2("flock", c("-s", "-w", as.character(max_wait), shQuote(path), "true"),
                                     stdout = FALSE, stderr = FALSE))
  identical(as.integer(status), 0L)
}

# Takes the exclusive lock of path for the rest of the script (a flock process holds it while its stdin, a pipe from
# R, stays open). TRUE once held, FALSE if other jobs kept the file for max_wait seconds.
loom_lock_for_writing <- function(path, max_wait) {
  key <- normalizePath(path, mustWork = FALSE)
  if (!is.null(LOOM_WRITE_LOCKS[[key]])) return(TRUE)
  p <- processx::process$new("flock", c("-x", "-o", "-w", as.character(max_wait), path, "sh", "-c", "echo locked; exec cat >/dev/null"),
                             stdin = "|", stdout = "|", stderr = NULL, cleanup = TRUE)
  repeat {
    p$poll_io(1000)
    if (any(p$read_output_lines() == "locked")) {
      LOOM_WRITE_LOCKS[[key]] <- p
      return(TRUE)
    }
    if (!p$is_alive()) return(FALSE)
  }
}

# Lock step before opening path in an hdf5r mode; returns the seconds waited, or calls fail(message).
loom_lock <- function(path, mode, max_wait = 14400L, fail = stop) {
  start <- Sys.time()
  ok <- if (mode == "r") {
    loom_wait_no_writer(path, max_wait)
  } else if (mode %in% c("r+", "a") && file.exists(path)) {
    loom_lock_for_writing(path, max_wait)
  } else {
    TRUE # "w", "w-", "x": a new file no other job uses
  }
  if (!ok) fail(paste0("Could not open '", path, "' in mode '", mode, "' after ", max_wait, "s (locked by another job)"))
  as.integer(round(as.numeric(difftime(Sys.time(), start, units = "secs"))))
}

HELP_TEXT <- "
Doublet Score Script — DoubletFinder backend

Reads a LOOM file, runs DoubletFinder, writes the pANN doublet score and
binary doublet call (0=Singlet, 1=Doublet) into the input LOOM, and writes
output.json. When --pK is not set, paramSweep is run and the pK maximizing
BCmetric is selected (as recommended by the authors). A BCmetric plot is saved.

Options:
  -f / --file            Input LOOM file.                                   [required]
  --input_meta           Path to the raw count matrix.                      [required]
                           Example: /matrix
  --clustering_meta      Path to cluster labels for homotypic adjustment.   [optional]
                         If not set, nExp is used without homotypic adjustment.
                           Example: /col_attrs/clusters_R_leiden
  --output_score_meta    Path in /col_attrs/ for the pANN score (float).    [required]
                           Example: /col_attrs/doublet_score_df
  --output_call_meta     Path in /col_attrs/ for the binary call (0/1).     [required]
                           Example: /col_attrs/doublet_call_df
  --method               DoubletFinder                                      [required]
  -o / --output_dir      Output folder for output.json and plots.
                         [optional, default: stdout / LOOM dir for plots]
  --assay                Seurat assay name.            [default: RNA]

  -- DoubletFinder parameters ──────────────────────────────────────────────────
  --n_dims               Number of PCA dims to use.   [default: all]
  --pN                   Proportion of artificial doublets.   [default: 0.25]
  --pK                   Neighborhood size. If not set, auto-estimated via
                           paramSweep — WARNING: on large datasets (>10k cells)
                           this runs 5 pN x 33 pK = 165 full preprocessing
                           cycles and can take hours. Always provide --pK
                           for large datasets (e.g. --pK 0.09).  [default: NULL → auto]
  --n_features           Number of variable genes for internal PCA.  [default: 2000]
  --doublet_rate         Expected doublet rate (fraction of cells). Overrides
                           the 10x auto-formula.       [default: NULL → auto]
  --n_cores              Cores for paramSweep.         [default: 1]
  --seed_use             Random seed.                  [default: 42]
  --sample_meta          Path in /col_attrs/ naming the capture (10x channel) of each cell
                           of each cell. DoubletFinder then runs on each sample
                           on its own (own doublet rate, PCA, pK sweep, homotypic
                           adjustment) and the results are put back in cell
                           order. Required from 100,000 cells. A sample (or,
                           without this option, the dataset) is refused from
                           40,000 cells at pN 0.25 (n / (1 - pN) >= 53,334).
                           Example: /col_attrs/orig.ident  [default: NULL → all cells together]

  --help Show this message and exit.

Output JSON doublet_score block:
  tool / tool_version, pN, pK, pK_auto, doublet_rate, nExp,
  n_doublets_called, n_singlets_called
  (with --sample_meta: totals, plus one entry per sample in 'samples')

Output plots (saved to -o dir, or same dir as LOOM file):
  plot.doublet_score.png / plot.doublet_score.json — BCmetric vs pK curve
  (only generated when --pK is NULL and paramSweep was run)

Mandatory: -f, --input_meta, --pca_meta, --clustering_meta,
           --output_score_meta, --output_call_meta, --method
"

argv <- commandArgs(trailingOnly = TRUE)
if (length(argv) == 0 || "--help" %in% argv || "-h" %in% argv) { cat(HELP_TEXT); quit(save = "no", status = 0) }

suppressPackageStartupMessages({ library(optparse); library(jsonlite) })

# Temporary folder (on-disk BPCells copy of the counts, --sample_meta) removed on exit, including on error.
tmp_dirs <- new.env(parent = emptyenv()); tmp_dirs$paths <- character(0)
cleanup_tmp_dirs <- function() { for (d in tmp_dirs$paths) unlink(d, recursive = TRUE); tmp_dirs$paths <- character(0) }
options(error = function() { cleanup_tmp_dirs(); quit(save = "no", status = 1) })

ErrorJSON <- function(message, output_path = NULL) {
  cleanup_tmp_dirs()
  payload  <- list(displayed_error = message)
  json_str <- toJSON(payload, auto_unbox = TRUE)
  if (!is.null(output_path)) writeLines(json_str, con = output_path) else cat(json_str, "\n")
  quit(save = "no", status = 1)
}

LOOM_GZIP_LEVEL  <- 2L
LOOM_DTYPE       <- "float64"
OUTPUT_JSON_NAME <- "output.json"
CELL_ID_PATH     <- "col_attrs/CellID"
GENE_ID_PATH     <- "row_attrs/_StableID"
# asap_web's large-dataset gate (Basic.large_dataset?): from this many cells, --sample_meta is required.
LARGE_DATASET_MIN_CELLS <- 100000L
# DoubletFinder holds a dense distance matrix between all real and artificial cells, (n / (1 - pN))^2 doubles, about
# twice that at peak. A sample (or the whole dataset) with n / (1 - pN) at or above this is refused: 40,000 cells at
# pN 0.25, about 42 GiB.
DF_MAX_CELLS_WITH_DOUBLETS <- 53334
READ_BLOCK_CELLS        <- 2048L    # cells read per block from the Loom (a multiple of its 1,024-cell chunks)
BLOCKS_PER_BP_PART      <- 8L       # blocks written per temporary BPCells part (--sample_meta)
MAX_SAMPLE_WORKERS      <- 4L       # samples scored at once (forked processes), within SAMPLE_WORKERS_RAM
SAMPLE_WORKERS_RAM      <- 60 * 1024^3

option_list <- list(
  make_option(c("-f", "--file"),       type = "character", default = NULL),
  make_option(c("-o", "--output_dir"), type = "character", default = NULL),
  make_option("--input_meta",          type = "character", default = NULL),
  make_option("--clustering_meta",     type = "character", default = NULL),
  make_option("--output_score_meta",   type = "character", default = NULL),
  make_option("--output_call_meta",    type = "character", default = NULL),
  make_option("--method",              type = "character", default = NULL),
  make_option("--assay",               type = "character", default = "RNA"),
  make_option("--n_dims",              type = "integer",   default = NULL),
  make_option("--pN",                  type = "double",    default = 0.25),
  make_option("--pK",                  type = "double",    default = NULL),
  make_option("--doublet_rate",        type = "double",    default = NULL),
  make_option("--n_features",          type = "integer",   default = 2000L),
  make_option("--seed_use",            type = "integer",   default = 42L),
  make_option("--sample_meta",         type = "character", default = NULL)
)

parser <- OptionParser(option_list = option_list, add_help_option = FALSE)
args   <- parse_args(parser)

if (is.null(args$file))              ErrorJSON("Missing -f.")
if (is.null(args$input_meta))        ErrorJSON("Missing --input_meta.")
if (is.null(args$output_score_meta)) ErrorJSON("Missing --output_score_meta.")
if (is.null(args$output_call_meta))  ErrorJSON("Missing --output_call_meta.")
if (is.null(args$method))            ErrorJSON("Missing --method.")
if (args$method != "DoubletFinder")  ErrorJSON("Unknown method. Valid: DoubletFinder.")

input_path <- normalizePath(args$file, mustWork = FALSE)
if (!file.exists(input_path)) ErrorJSON(paste0("Input LOOM file not found: ", args$file))

out_dir          <- if (!is.null(args$output_dir)) normalizePath(args$output_dir, mustWork = FALSE) else NULL
if (!is.null(out_dir)) dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
output_json_path <- if (!is.null(out_dir)) file.path(out_dir, OUTPUT_JSON_NAME) else NULL
plot_dir         <- if (!is.null(out_dir)) out_dir else dirname(input_path)
plot_png_path    <- file.path(plot_dir, "plot.doublet_score.png")
plot_json_path   <- file.path(plot_dir, "plot.doublet_score.json")

suppressPackageStartupMessages({ library(hdf5r); library(Matrix); library(Seurat); library(DoubletFinder); library(ggplot2); library(plotly) })


seurat_version <- tryCatch(as.character(packageVersion("Seurat")),        error = function(e) "0.0.0")
df_version     <- tryCatch(as.character(packageVersion("DoubletFinder")), error = function(e) "unknown")
if (numeric_version(seurat_version) < numeric_version("5.0.0")) ErrorJSON(paste0("Seurat v5 required (found v", seurat_version, ")."))
if (df_version != "unknown" && numeric_version(df_version) < numeric_version("2.0.4"))
  ErrorJSON(paste0("DoubletFinder >= 2.0.4 required for Seurat v5 compatibility (found v", df_version, "). Update with: remotes::install_github('chris-mcginnis-ucsf/DoubletFinder', force = TRUE)"))

# Handle both old (v3) and new DoubletFinder API
.paramSweep    <- if (exists("paramSweep"))    paramSweep    else paramSweep_v3
.doubletFinder <- if (exists("doubletFinder")) doubletFinder else doubletFinder_v3

# Same BCmetric table as DoubletFinder::find.pK, without opening a graphics device.
# find.pK() calls par()/plot() and tries to write Rplots.pdf in getwd(), which fails
# in SLURM/docker jobs when the working directory is not writable.
bcmvn_from_sweep_stats <- function(sweep.stats) {
  pK_vals <- unique(sweep.stats$pK)
  bc.mvn <- data.frame(
    ParamID = seq_along(pK_vals),
    pK = pK_vals,
    stringsAsFactors = FALSE
  )
  bc.mvn$MeanBC <- vapply(bc.mvn$pK, function(pk) {
    mean(sweep.stats[sweep.stats$pK == pk, "BCreal"])
  }, numeric(1))
  bc.mvn$VarBC <- vapply(bc.mvn$pK, function(pk) {
    sd(sweep.stats[sweep.stats$pK == pk, "BCreal"])^2
  }, numeric(1))
  bc.mvn$BCmetric <- bc.mvn$MeanBC / bc.mvn$VarBC
  if ("AUC" %in% colnames(sweep.stats)) {
    bc.mvn$MeanAUC <- vapply(bc.mvn$pK, function(pk) {
      mean(sweep.stats[sweep.stats$pK == pk, "AUC"])
    }, numeric(1))
  }
  bc.mvn
}

## ── LOOM helpers ──────────────────────────────────────────────────────────────

write_1d_float <- function(h5, path, vec) {
  dtype <- if (LOOM_DTYPE == "float64") h5types$H5T_IEEE_F64LE else h5types$H5T_IEEE_F32LE
  parts <- Filter(nzchar, strsplit(path, "/")[[1]])
  if (length(parts) > 1) { grp <- paste(parts[-length(parts)], collapse = "/"); if (!h5$exists(grp)) h5$create_group(grp) }
  if (h5$exists(path)) { pg <- if (length(parts) > 1) h5[[paste(parts[-length(parts)], collapse = "/")]] else h5; pg$link_delete(parts[length(parts)]) }
  n <- length(vec); ds <- h5$create_dataset(name = path, dtype = dtype, dims = n, chunk_dims = min(n, 1024L), gzip_level = LOOM_GZIP_LEVEL); ds[1:n] <- as.numeric(vec); invisible(ds$get_storage_size())
}

write_1d_integer <- function(h5, path, vec) {
  parts <- Filter(nzchar, strsplit(path, "/")[[1]])
  if (length(parts) > 1) { grp <- paste(parts[-length(parts)], collapse = "/"); if (!h5$exists(grp)) h5$create_group(grp) }
  if (h5$exists(path)) { pg <- if (length(parts) > 1) h5[[paste(parts[-length(parts)], collapse = "/")]] else h5; pg$link_delete(parts[length(parts)]) }
  n <- length(vec); ds <- h5$create_dataset(name = path, dtype = h5types$H5T_NATIVE_INT32, dims = n, chunk_dims = min(n, 1024L), gzip_level = LOOM_GZIP_LEVEL); ds[1:n] <- as.integer(vec); invisible(ds$get_storage_size())
}

warn_env <- new.env(parent = emptyenv()); warn_env$w <- character(0)

open_loom_with_retry <- function(path, mode, max_wait = 14400L, fail = ErrorJSON) {
  # Waits for the lock (loom_lock.R: a read waits while another job writes, a write takes the exclusive lock), then
  # opens the file without the HDF5 lock. Returns list(h5 = H5File, wait_time = seconds waited).
  waited <- loom_lock(path, mode, max_wait, fail)
  h5 <- tryCatch(H5File$new(path, mode = mode), error = function(e) e)
  if (inherits(h5, "error")) fail(paste0("Could not open '", path, "' in mode '", mode, "': ", conditionMessage(h5)))
  list(h5 = h5, wait_time = waited)
}

capture_warnings <- function(expr) {
  withCallingHandlers(expr, warning = function(w) { warn_env$w <- c(warn_env$w, conditionMessage(w)); invokeRestart("muffleWarning") })
}

## ── Result skeleton ───────────────────────────────────────────────────────────

result <- list(
  parameters    = list(),
  doublet_score = list(tool = "DoubletFinder", tool_version = df_version,
                       pN = args$pN, pK = NULL, pK_auto = FALSE,
                       nExp = -1L,
                       n_doublets_called = -1L, n_singlets_called = -1L),
  metadata      = list(),
  wait_time     = 0L
)

## ── Errors and messages of one DoubletFinder run ──────────────────────────────
# A whole-dataset run stops with ErrorJSON. With --sample_meta, an error in one sample is returned to the parent (which
# names the sample), never exits a forked worker.
state <- new.env(parent = emptyenv()); state$in_sample <- FALSE
fail <- function(message) if (isTRUE(state$in_sample)) stop(message, call. = FALSE) else ErrorJSON(message)

# Messages of one run, in order; info = TRUE for the notes whose values --sample_meta reports per sample instead.
new_msgs <- function() { m <- new.env(parent = emptyenv()); m$w <- character(0); m$info <- logical(0); m }
add_msg  <- function(m, text, info = FALSE) { m$w <- c(m$w, text); m$info <- c(m$info, info) }

## ── OS-level stdout suppressor (silences C-level output that bypasses R's capture.output) ──

.silence <- function(msgs, expr) {
  # Redirect stdout to /dev/null using sink() which catches C-level progress bars
  # that bypass R's capture.output(). We also suppress messages.
  null_fd <- file("/dev/null", open = "w")
  sink(null_fd, type = "output")
  sink(null_fd, type = "message")
  err <- NULL
  result <- tryCatch(
    withCallingHandlers(suppressMessages(expr), warning = function(w) {
      add_msg(msgs, conditionMessage(w))
      invokeRestart("muffleWarning")
    }),
    error = function(e) { err <<- e; NULL },
    finally = {
      sink(NULL, type = "message")
      sink(NULL, type = "output")
      close(null_fd)
    }
  )
  # An uncaught error would be printed while stderr is still sunk to /dev/null, leaving only "Execution halted" in the
  # run log. Report it once the sinks are restored.
  if (!is.null(err)) fail(paste0("DoubletFinder failed: ", conditionMessage(err)))
  invisible(result)
}

## ── DoubletFinder on one count matrix ─────────────────────────────────────────
# counts: genes x cells dgCMatrix (all cells, or one sample). Returns pANN scores, calls, the parameters used and the
# messages. Each call starts from R's default RNG, so a sample is scored exactly as a run on that sample alone.
score_counts <- function(counts, cluster_labels) {
  msgs <- new_msgs()
  n_genes <- nrow(counts); n_cells <- ncol(counts)
  RNGkind("Mersenne-Twister", "Inversion", "Rejection")

  # DoubletFinder runs its own internal PCA; n_dims = number of PCs to use internally
  n_dims <- if (!is.null(args$n_dims)) args$n_dims else 50L

  # Expected doublet rate
  if (!is.null(args$doublet_rate)) {
    expected_dr <- args$doublet_rate
  } else {
    expected_dr <- min((0.8 * n_cells) / 100000, 0.10)
    add_msg(msgs, paste0("doublet_rate auto-computed (10x formula, capped at 10%): ", round(expected_dr * 100, 2), "%."), info = TRUE)
  }

  seurat_obj <- suppressWarnings(CreateSeuratObject(counts = counts, assay = args$assay, project = "doublet_df"))
  rm(counts)
  if (!is.null(cluster_labels)) {
    seurat_obj$seurat_clusters <- factor(cluster_labels)
    Idents(seurat_obj) <- "seurat_clusters"
  }

  # DoubletFinder requires a fully pre-processed object (NormalizeData, FindVariableFeatures,
  # ScaleData, RunPCA) so that orig.commands is populated. It copies those params when
  # re-processing its internal merged real+artificial dataset.
  # We also force v3 assay globally so DoubletFinder's internal CreateSeuratObject
  # calls also produce v3 assays, not v5 StdAssay objects.
  old_assay_version <- getOption("Seurat.object.assay.version")
  options(Seurat.object.assay.version = "v3")
  on.exit(options(Seurat.object.assay.version = old_assay_version), add = TRUE)

  # RunPCA fails when npcs >= min(n_features, n_cells): cap n_dims (used for RunPCA, paramSweep and doubletFinder PCs)
  n_dims_max <- min(n_cells, min(args$n_features, n_genes)) - 1L
  if (n_dims > n_dims_max) {
    add_msg(msgs, paste0("n_dims capped from ", n_dims, " to ", n_dims_max, " (min(n_features, n_cells) - 1)."))
    n_dims <- n_dims_max
  }
  if (n_dims < 2L) fail(paste0("Too few cells (", n_cells, ") or genes (", n_genes, ") to run DoubletFinder."))

  seurat_obj <- .silence(msgs, suppressMessages({
    seurat_obj <- NormalizeData(seurat_obj, verbose = FALSE)
    seurat_obj <- FindVariableFeatures(seurat_obj, nfeatures = min(args$n_features, n_genes), verbose = FALSE)
    seurat_obj <- ScaleData(seurat_obj, features = VariableFeatures(seurat_obj), verbose = FALSE)
    RunPCA(seurat_obj, npcs = n_dims, verbose = FALSE)
  }))
  n_dims <- min(n_dims, ncol(Embeddings(seurat_obj, reduction = "pca")))

  ## pK estimation (auto)
  bcmvn   <- NULL
  pK_auto <- FALSE
  if (is.null(args$pK)) {
    pK_auto <- TRUE
    add_msg(msgs, "Running paramSweep — may be slow on large datasets (tests 5 pN x 33 pK values). Provide --pK to skip.", info = TRUE)
    RNGkind("L'Ecuyer-CMRG"); set.seed(args$seed_use)
    bcmvn <- .silence(msgs, {
      sweep.res   <- suppressMessages(.paramSweep(seurat_obj, PCs = seq_len(n_dims), sct = FALSE, num.cores = 1L))
      sweep.stats <- summarizeSweep(sweep.res, GT = FALSE)
      bcmvn_from_sweep_stats(sweep.stats)
    })
    pK_used <- as.double(as.character(bcmvn$pK[which.max(bcmvn$BCmetric)]))
    add_msg(msgs, paste0("Auto-selected pK = ", pK_used, " (maximizes BCmetric)."), info = TRUE)
    pK_vals <- as.numeric(as.character(bcmvn$pK))
    if (pK_used == max(pK_vals)) {
      add_msg(msgs, paste0("WARNING: selected pK (", pK_used, ") is the maximum tested value — the BCmetric curve may still be rising. Inspect the plot and consider setting --pK manually."))
    } else if (pK_used == min(pK_vals)) {
      add_msg(msgs, paste0("WARNING: selected pK (", pK_used, ") is the minimum tested value — the BCmetric curve may be monotonically decreasing (no clear peak). Inspect the plot and consider setting --pK manually."))
    }
  } else {
    pK_used <- args$pK
  }

  ## nExp
  nExp_poi <- round(expected_dr * n_cells)
  if (!is.null(cluster_labels)) {
    homotypic.prop <- modelHomotypic(seurat_obj$seurat_clusters)
    nExp_poi_adj   <- round(nExp_poi * (1 - homotypic.prop))
    add_msg(msgs, paste0("nExp_poi.adj = ", nExp_poi_adj, " (homotypic-adjusted from nExp = ", nExp_poi, ")."), info = TRUE)
  } else {
    nExp_poi_adj <- nExp_poi
    add_msg(msgs, paste0("nExp = ", nExp_poi, " (no --clustering_meta; homotypic adjustment skipped)."), info = TRUE)
  }

  set.seed(args$seed_use)
  # Clean metadata columns to plain vectors before calling doubletFinder —
  # Seurat v5 can leave some columns as data frames which causes xtfrm.data.frame errors
  # when doubletFinder internally tries to sort the pANN values.
  for (.col in names(seurat_obj@meta.data)) {
    if (is.data.frame(seurat_obj@meta.data[[.col]])) {
      seurat_obj@meta.data[[.col]] <- seurat_obj@meta.data[[.col]][[1]]
    }
  }
  seurat_obj <- .silence(msgs, suppressMessages(.doubletFinder(seurat_obj, PCs = seq_len(n_dims), pN = args$pN,
                                                               pK = pK_used, nExp = nExp_poi_adj, reuse.pANN = NULL, sct = FALSE)))

  score_col <- grep("^pANN_",               colnames(seurat_obj@meta.data), value = TRUE)[1]
  call_col  <- grep("^DF.classifications_", colnames(seurat_obj@meta.data), value = TRUE)[1]
  if (is.na(score_col) || is.na(call_col)) fail("DoubletFinder output columns not found in metadata.")

  scores <- seurat_obj@meta.data[[score_col]]
  calls  <- as.integer(seurat_obj@meta.data[[call_col]] == "Doublet")
  # DoubletFinder calls the nExp cells with the highest pANN: the threshold is the lowest pANN among them
  list(scores = scores, calls = calls, threshold = if (any(calls == 1L)) min(scores[calls == 1L]) else NA_real_,
       n_cells = n_cells, n_dims = n_dims, n_features = as.integer(min(args$n_features, n_genes)),
       expected_dr = expected_dr, nExp = as.integer(nExp_poi_adj), pK = pK_used, pK_auto = pK_auto, bcmvn = bcmvn,
       messages = msgs$w, info = msgs$info)
}

## ── Read the count matrix in blocks of cells ──────────────────────────────────
# hdf5r sees a Loom /matrix (genes x cells for h5py) as cells x genes: a block of contiguous cells is one slab, read
# whole (hdf5r indexing of scattered columns on gzip chunks is very slow). on_block(x) receives each block as a genes x
# cells dgCMatrix with dimnames. Missing values and the raw-count ranges are checked as a whole-matrix read would.
read_counts <- function(ds, cells_rows, n_genes, n_cells, gene_ids, cell_ids, on_block) {
  bad_per_cell <- NULL
  min_val <- Inf; max_val <- -Inf
  for (c0 in seq(1L, n_cells, by = READ_BLOCK_CELLS)) {
    c1 <- min(c0 + READ_BLOCK_CELLS - 1L, n_cells)
    # Sparse first, transposed after: same matrix as transposing the dense block, 4x faster. Missing and infinite
    # values are non-zeros, so the checks below only need the stored values (plus 0 when a value is not stored).
    x <- if (cells_rows) Matrix::t(methods::as(ds[c0:c1, , drop = FALSE], "CsparseMatrix"))
         else methods::as(ds[, c0:c1, drop = FALSE], "CsparseMatrix")
    bad_x <- !is.finite(x@x)
    if (any(bad_x)) {
      if (is.null(bad_per_cell)) bad_per_cell <- numeric(n_cells)
      bad_per_cell[c0:c1] <- tabulate(rep.int(seq_len(ncol(x)), diff(x@p))[bad_x], nbins = ncol(x))
    }
    if (!is.null(bad_per_cell)) next   # the run stops after the pass; nothing more to keep
    r <- range(x@x, if (length(x@x) < as.numeric(nrow(x)) * ncol(x)) 0)
    min_val <- min(min_val, r[1]); max_val <- max(max_val, r[2])
    dimnames(x) <- list(gene_ids, cell_ids[c0:c1])
    on_block(x)
  }
  # DoubletFinder normalizes and scales internally: it needs raw counts (same checks as doublet.scoring.v8.py / Scrublet)
  # A missing value (NaN, e.g. from a file cut short) turns its whole cell into NaN once normalized; DoubletFinder then
  # fails with "NAs are not allowed in subscripted assignments". The range checks below ignore them, so check first.
  if (!is.null(bad_per_cell)) {
    na_cells <- which(bad_per_cell > 0)
    ErrorJSON(sprintf("--input_meta contains %s missing or infinite values in %s of %s cells (first: cell %s). DoubletFinder needs a number in every value: use a count matrix without missing values (upload the complete file again if it was cut short).",
                      format(sum(bad_per_cell), big.mark = ","), format(length(na_cells), big.mark = ","),
                      format(n_cells, big.mark = ","), cell_ids[na_cells[1]]))
  }
  if (min_val < 0) ErrorJSON(sprintf("--input_meta appears to contain negative values (min=%.3f). DoubletFinder requires raw integer counts, not normalized or scaled data. Use the raw count matrix (e.g. /matrix).", min_val))
  if (max_val < 1 && n_genes > 100) ErrorJSON(sprintf("--input_meta values are all < 1 (max=%.4f). DoubletFinder requires raw integer counts, not normalized data. Use the raw count matrix (e.g. /matrix).", max_val))
}

# Refusal above DF_MAX_CELLS_WITH_DOUBLETS (what: "Sample 'x' of /col_attrs/y has n cells" or "This dataset has n cells")
df_size_error <- function(what, extra) {
  max_cells <- ceiling(DF_MAX_CELLS_WITH_DOUBLETS * (1 - args$pN)) - 1
  ErrorJSON(sprintf("%s%s: with pN = %s, DoubletFinder computes a distance matrix between these cells and their artificial doublets, which is limited to %s cells and doublets together, i.e. %s cells at this pN (about %.0f GiB of memory). Use scrublet, or a \"Sample (capture)\" column that splits the cells more finely (e.g. one 10x channel per value).",
                    what, extra, format(args$pN), format(DF_MAX_CELLS_WITH_DOUBLETS, big.mark = ","),
                    format(max(0, max_cells), big.mark = ","), 2 * 8 * DF_MAX_CELLS_WITH_DOUBLETS^2 / 1024^3))
}

## ── Read LOOM ─────────────────────────────────────────────────────────────────

ret   <- open_loom_with_retry(input_path, mode = "r")
h5_in <- ret$h5
result$wait_time <- result$wait_time + ret$wait_time

# Count matrix
src_path <- sub("^/", "", args$input_meta)
if (!h5_in$exists(src_path)) ErrorJSON(paste0("Source path '", args$input_meta, "' not found."))
ds_counts <- h5_in[[src_path]]
ra_len    <- h5_in[[GENE_ID_PATH]]$dims
ca_len    <- h5_in[[CELL_ID_PATH]]$dims
ds_dims   <- ds_counts$dims
cells_rows <- ds_dims[1] == ca_len && ds_dims[2] == ra_len
n_genes <- if (cells_rows) ds_dims[2] else ds_dims[1]
n_cells <- if (cells_rows) ds_dims[1] else ds_dims[2]
cell_ids <- as.character(h5_in[[CELL_ID_PATH]][])
gene_ids <- as.character(h5_in[[GENE_ID_PATH]][])

# Cluster labels (optional)
cluster_labels <- NULL
if (!is.null(args$clustering_meta)) {
  cl_src <- sub("^/", "", args$clustering_meta)
  if (!h5_in$exists(cl_src)) ErrorJSON(paste0("Clustering path '", args$clustering_meta, "' not found."))
  cluster_labels <- as.character(h5_in[[cl_src]][])
}

# Sample of each cell (optional): DoubletFinder then runs on each sample separately
sample_names <- NULL; sample_codes <- NULL
if (!is.null(args$sample_meta)) {
  sm_src <- sub("^/", "", args$sample_meta)
  if (!h5_in$exists(sm_src)) ErrorJSON(paste0("Sample path '", args$sample_meta, "' not found."))
  sample_labels <- as.character(h5_in[[sm_src]][])
  if (length(sample_labels) != n_cells)
    ErrorJSON(paste0("--sample_meta ", args$sample_meta, " must hold one value per cell (", n_cells, "); found ", length(sample_labels), "."))
  sample_names <- sort(unique(sample_labels), method = "radix")
  sample_codes <- match(sample_labels, sample_names)
  rm(sample_labels)
  sample_sizes <- tabulate(sample_codes, nbins = length(sample_names))
  big <- which(sample_sizes / (1 - args$pN) >= DF_MAX_CELLS_WITH_DOUBLETS)
  if (length(big) > 0)
    df_size_error(sprintf("Sample '%s' of %s has %s cells", sample_names[big[1]], args$sample_meta,
                          format(sample_sizes[big[1]], big.mark = ",")),
                  if (length(big) > 1) sprintf(" (%d samples are above the limit)", length(big)) else "")
} else if (n_cells >= LARGE_DATASET_MIN_CELLS) {
  ErrorJSON(sprintf("This dataset has %s cells. From %s cells, doublets are detected in each capture separately (doublets only form between cells captured together): in the \"Sample (capture)\" field, choose the cell metadata naming the 10x channel of each cell (often the sample or batch column) and run again.",
                    format(n_cells, big.mark = ","), format(LARGE_DATASET_MIN_CELLS, big.mark = ",")))
} else if (n_cells / (1 - args$pN) >= DF_MAX_CELLS_WITH_DOUBLETS) {
  df_size_error(sprintf("This dataset has %s cells", format(n_cells, big.mark = ",")), "")
}

if (is.null(sample_names)) {
  # All cells together: one in-memory sparse matrix
  pieces <- list()
  read_counts(ds_counts, cells_rows, n_genes, n_cells, gene_ids, cell_ids,
              function(x) pieces[[length(pieces) + 1L]] <<- x)
  h5_in$close_all()
  counts_all <- if (length(pieces) == 1L) pieces[[1]] else do.call(cbind, pieces)
  rm(pieces)
} else {
  # Per sample: the counts are copied once to an on-disk BPCells matrix (genes x cells), from which each sample's cells
  # are read on their own, whatever the cell order of the Loom. Parts holding only whole non-negative values are stored
  # as uint32 (bit-packed), others as double (exact).
  suppressPackageStartupMessages(library(BPCells))
  bp_root <- file.path(plot_dir, paste0(".doublet_bpcells_", Sys.getpid()))
  dir.create(bp_root, showWarnings = FALSE, recursive = TRUE)
  tmp_dirs$paths <- c(tmp_dirs$paths, bp_root)
  bp <- new.env(parent = emptyenv()); bp$pending <- list(); bp$dirs <- character(0); bp$counts <- logical(0)
  flush_part <- function() {
    m <- if (length(bp$pending) == 1L) bp$pending[[1]] else do.call(cbind, bp$pending)
    bp$pending <- list()
    is_count <- length(m@x) == 0L || (all(m@x >= 0) && all(m@x == round(m@x)) && max(m@x) <= 4294967295)
    d <- file.path(bp_root, sprintf("part_%05d", length(bp$dirs) + 1L))
    BPCells::write_matrix_dir(BPCells::convert_matrix_type(methods::as(m, "IterableMatrix"), if (is_count) "uint32_t" else "double"),
                              d, overwrite = TRUE)
    bp$dirs <- c(bp$dirs, d); bp$counts <- c(bp$counts, is_count)
  }
  read_counts(ds_counts, cells_rows, n_genes, n_cells, gene_ids, cell_ids, function(x) {
    bp$pending[[length(bp$pending) + 1L]] <- x
    if (length(bp$pending) == BLOCKS_PER_BP_PART) flush_part()
  })
  h5_in$close_all()
  if (length(bp$pending) > 0) flush_part()
  target_type <- if (all(bp$counts)) "uint32_t" else "double"
  bp_parts <- lapply(bp$dirs, function(d) {
    m <- BPCells::open_matrix_dir(d)
    if (BPCells::matrix_type(m) == target_type) m else BPCells::convert_matrix_type(m, target_type)
  })
  counts_bp <- if (length(bp_parts) == 1L) bp_parts[[1]] else do.call(cbind, bp_parts)
  rm(bp_parts)
}
rm(cell_ids); invisible(gc(verbose = FALSE))

## ── Run DoubletFinder ─────────────────────────────────────────────────────────

bcmvn   <- NULL
if (is.null(sample_names)) {
  res <- score_counts(counts_all, cluster_labels)
  rm(counts_all)
  warn_env$w <- c(warn_env$w, res$messages)
  pann_scores <- res$scores
  df_calls    <- res$calls
  bcmvn       <- res$bcmvn
  n_dims      <- res$n_dims
  pK_used     <- res$pK
  pK_auto     <- res$pK_auto
  result$parameters <- list(
    loom_path = input_path, input_loom_path = args$input_meta,
    clustering_loom_path = args$clustering_meta, output_score_loom_path = args$output_score_meta,
    output_call_loom_path = args$output_call_meta, method = args$method,
    n_dims = n_dims, n_features = res$n_features, pN = args$pN, pK = pK_used, pK_auto = pK_auto,
    expected_doublet_rate = res$expected_dr, nExp = res$nExp, seed_use = args$seed_use
  )
  result$doublet_score$pK          <- pK_used
  result$doublet_score$pK_auto     <- pK_auto
  result$doublet_score$doublet_rate <- res$expected_dr
  result$doublet_score$nExp        <- res$nExp
  if (!is.na(res$threshold)) result$doublet_score$threshold_used <- res$threshold
} else {
  # Doublets form within one capture (10x channel): each sample is scored on its own (own doublet rate, PCA, pK sweep,
  # homotypic adjustment), the largest first, in forked workers; a worker reads only its sample's cells, so peak RAM
  # follows the largest samples. DoubletFinder holds a dense (n / (1 - pN))^2 distance matrix: the number of samples
  # scored at once is bounded by SAMPLE_WORKERS_RAM.
  n_samples <- length(sample_names)
  n_cores <- suppressWarnings(as.integer(Sys.getenv("OMP_NUM_THREADS", "")))
  if (is.na(n_cores) || n_cores < 1L) n_cores <- parallel::detectCores()
  # Peak of one sample: about twice the distance matrix plus 1 GB (14.2 GB measured at 21,493 cells, pN 0.25)
  est_ram <- 2 * 8 * (max(sample_sizes) / (1 - args$pN))^2 + 1024^3
  n_workers <- as.integer(max(1L, min(MAX_SAMPLE_WORKERS, n_samples, n_cores, floor(SAMPLE_WORKERS_RAM / est_ram))))
  score_sample <- function(k) {
    state$in_sample <- TRUE
    tmp_dirs$paths <- character(0)   # a worker never removes the shared on-disk copy
    tryCatch({
      idx <- which(sample_codes == k)
      counts_k <- methods::as(counts_bp[, idx], "dgCMatrix")
      score_counts(counts_k, if (is.null(cluster_labels)) NULL else cluster_labels[idx])
    }, error = function(e) list(error = conditionMessage(e)))
  }
  sample_order <- order(-sample_sizes)
  t_start <- Sys.time()
  if (n_workers == 1L) {
    saved_tmp <- tmp_dirs$paths
    per_sample <- lapply(sample_order, score_sample)
    state$in_sample <- FALSE; tmp_dirs$paths <- saved_tmp
  } else {
    per_sample <- parallel::mclapply(sample_order, score_sample, mc.cores = n_workers, mc.preschedule = FALSE)
  }
  per_sample[sample_order] <- per_sample
  message(sprintf("DoubletFinder on %d samples (%d at once): %.1f min", n_samples, n_workers,
                  as.numeric(difftime(Sys.time(), t_start, units = "mins"))))
  failed <- which(vapply(per_sample, function(r) is.null(r) || inherits(r, "try-error") || !is.null(r$error), logical(1)))
  if (length(failed) > 0) {
    why <- vapply(failed, function(k) {
      r <- per_sample[[k]]
      msg <- if (is.null(r)) "the worker stopped (out of memory?)" else if (inherits(r, "try-error")) as.character(r) else r$error
      sprintf("sample '%s' (%s cells): %s", sample_names[k], format(sample_sizes[k], big.mark = ","), msg)
    }, character(1))
    ErrorJSON(paste0("DoubletFinder failed on ", length(failed), " of ", n_samples, " samples of ", args$sample_meta, ": ",
                     paste(head(why, 5), collapse = "; "), if (length(why) > 5) "; ..." else ""))
  }
  pann_scores <- numeric(n_cells); df_calls <- integer(n_cells)
  samples_out <- vector("list", n_samples)
  msg_samples <- list()   # message -> samples, in order of first appearance
  for (k in seq_len(n_samples)) {
    r <- per_sample[[k]]
    idx <- which(sample_codes == k)
    pann_scores[idx] <- r$scores
    df_calls[idx]    <- r$calls
    for (m in r$messages[!r$info]) msg_samples[[m]] <- c(msg_samples[[m]], sample_names[k])
    n_d <- sum(r$calls)
    samples_out[[k]] <- list(sample = sample_names[k], n_cells = r$n_cells, n_dims = r$n_dims,
                             expected_doublet_rate = r$expected_dr, nExp = r$nExp, pK = r$pK,
                             n_doublets_called = as.integer(n_d), doublet_rate = round(n_d / r$n_cells, 6),
                             threshold_used = if (is.na(r$threshold)) NULL else r$threshold)
    if (!is.null(r$bcmvn)) bcmvn <- rbind(bcmvn, data.frame(sample = sample_names[k], pK = as.numeric(as.character(r$bcmvn$pK)),
                                                             BCmetric = r$bcmvn$BCmetric,
                                                             selected = as.numeric(as.character(r$bcmvn$pK)) == r$pK))
  }
  rm(per_sample)
  warn_env$w <- c(warn_env$w, sprintf("DoubletFinder was run on each of the %d samples of %s separately (%s to %s cells).",
                                      n_samples, args$sample_meta, format(min(sample_sizes), big.mark = ","),
                                      format(max(sample_sizes), big.mark = ",")))
  if (is.null(args$pK)) warn_env$w <- c(warn_env$w, "Running paramSweep in each sample — may be slow (tests 5 pN x 33 pK values). Provide --pK to skip.")
  for (m in names(msg_samples)) {
    s <- msg_samples[[m]]
    who <- if (length(s) == n_samples) "All samples" else paste0("Sample", if (length(s) > 1) "s" else "", " ",
                                                               paste(head(s, 5), collapse = ", "), if (length(s) > 5) ", ..." else "")
    warn_env$w <- c(warn_env$w, paste0(who, ": ", m))
  }
  n_exp_total <- as.integer(sum(vapply(samples_out, function(s) s$nExp, integer(1))))
  pK_auto <- is.null(args$pK)
  result$parameters <- list(
    loom_path = input_path, input_loom_path = args$input_meta,
    clustering_loom_path = args$clustering_meta, output_score_loom_path = args$output_score_meta,
    output_call_loom_path = args$output_call_meta, method = args$method,
    n_dims = if (!is.null(args$n_dims)) args$n_dims else 50L, n_features = as.integer(min(args$n_features, n_genes)),
    pN = args$pN, pK = args$pK, pK_auto = pK_auto,
    expected_doublet_rate = args$doublet_rate, nExp = n_exp_total, seed_use = args$seed_use,
    sample_loom_path = args$sample_meta, n_samples = n_samples
  )
  if (!pK_auto) result$doublet_score$pK <- args$pK
  result$doublet_score$pK_auto <- pK_auto
  result$doublet_score$nExp    <- n_exp_total
  result$doublet_score$samples <- samples_out
  cleanup_tmp_dirs()
}

n_doublets   <- sum(df_calls)
result$doublet_score$n_doublets_called <- as.integer(n_doublets)
result$doublet_score$n_singlets_called <- as.integer(n_cells - n_doublets)
result$doublet_score$doublet_rate      <- round(as.double(n_doublets) / as.double(n_cells), 6)

## ── BCmetric plot (only when pK was auto-estimated) ───────────────────────────

if (!is.null(bcmvn)) {
  tryCatch({
    if (is.null(sample_names)) {
      bcmvn$pK <- as.numeric(as.character(bcmvn$pK))
      p <- ggplot(bcmvn, aes(x = pK, y = BCmetric, group = 1)) +
        geom_line(color = "#4A90D9") +
        geom_point(color = "#4A90D9", size = 2) +
        geom_vline(xintercept = pK_used, linetype = "dashed", color = "#E87C3E") +
        annotate("text", x = pK_used, y = min(bcmvn$BCmetric),
                 label = paste0("pK = ", pK_used), hjust = -0.1, color = "#E87C3E", size = 3.5) +
        labs(title = "BCmetric distribution — optimal pK selection",
             x = "pK", y = "BCmetric") +
        theme_bw(base_size = 11) + theme(panel.grid.minor = element_blank())
    } else {
      # One curve per sample; each sample's selected pK is marked
      p <- ggplot(bcmvn, aes(x = pK, y = BCmetric, group = sample)) +
        geom_line(color = "#4A90D9", alpha = 0.5) +
        geom_point(data = bcmvn[bcmvn$selected, ], color = "#E87C3E", size = 2) +
        labs(title = "BCmetric per sample — optimal pK selection (selected pK marked)",
             x = "pK", y = "BCmetric") +
        theme_bw(base_size = 11) + theme(panel.grid.minor = element_blank())
    }

    ggsave(plot_png_path, plot = p, width = 8, height = 4, dpi = 150)

    pl       <- ggplotly(p)
    fig_json <- plotly:::to_JSON(plotly::plotly_build(pl)$x)
    writeLines(fig_json, plot_json_path)

    result$plots <- list(
      list(path = plot_png_path,  type = "png"),
      list(path = plot_json_path, type = "plotly_json")
    )
  }, error = function(e) {
    warn_env$w <- c(warn_env$w, paste0("Plot generation failed: ", conditionMessage(e)))
  })
}

## ── Write to LOOM ─────────────────────────────────────────────────────────────

ret     <- open_loom_with_retry(input_path, mode = "a")
h5_loom <- ret$h5
result$wait_time <- result$wait_time + ret$wait_time
for (p in c(sub("^/", "", args$output_score_meta), sub("^/", "", args$output_call_meta))) {
  if (h5_loom$exists(p)) warn_env$w <- c(warn_env$w, paste0("Path '/", p, "' already exists and will be overwritten."))
}
size_score <- write_1d_float(h5_loom,   sub("^/", "", args$output_score_meta), pann_scores)
size_call  <- write_1d_integer(h5_loom, sub("^/", "", args$output_call_meta),  df_calls)
h5_loom$close_all()

# ASAP CELL vectors are 1 x n_cells (cells are columns).
result$metadata <- list(
  list(name = args$output_score_meta, on = "CELL", type = "NUMERIC",  nber_rows = 1L, nber_cols = as.integer(n_cells), dataset_size = as.integer(size_score), imported = 0L),
  list(name = args$output_call_meta,  on = "CELL", type = "INTEGER",  nber_rows = 1L, nber_cols = as.integer(n_cells), dataset_size = as.integer(size_call),  imported = 0L)
)

if (length(warn_env$w) > 0) result$warnings <- as.list(warn_env$w)
json_str <- toJSON(result, auto_unbox = TRUE, null = "null", na = "null", pretty = FALSE, digits = 7)
if (!is.null(output_json_path)) writeLines(json_str, con = output_json_path) else cat(json_str, "\n")
