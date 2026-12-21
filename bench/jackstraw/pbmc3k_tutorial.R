#!/usr/bin/env Rscript
# Positive control: the JackStraw of Seurat's PBMC 3k tutorial (https://satijalab.org/seurat/articles/pbmc3k_tutorial),
# run with the tutorial's own code on the 10x PBMC 3k matrices, then exported for the comparison with jackstraw.v8.py.
#
#   Rscript pbmc3k_tutorial.R <dir with matrix.mtx, genes.tsv, barcodes.tsv> <output dir>
#
# Writes <output dir>/tutorial.json (object size and JackStraw scores of the tutorial pipeline) and
# <output dir>/pbmc3k_seurat.h5 (counts, scaled data of every gene, HVG flags), from which build_pbmc_loom.py makes a
# project Loom.
suppressPackageStartupMessages({ library(Seurat); library(Matrix); library(hdf5r); library(jsonlite) })
a <- commandArgs(trailingOnly = TRUE)
data_dir <- a[1]; out_dir <- a[2]
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# -- the tutorial, verbatim up to ScoreJackStraw
pbmc.data <- Read10X(data.dir = data_dir)
pbmc <- CreateSeuratObject(counts = pbmc.data, project = "pbmc3k", min.cells = 3, min.features = 200)
pbmc[["percent.mt"]] <- PercentageFeatureSet(pbmc, pattern = "^MT-")
pbmc <- subset(pbmc, subset = nFeature_RNA > 200 & nFeature_RNA < 2500 & percent.mt < 5)
pbmc <- NormalizeData(pbmc, normalization.method = "LogNormalize", scale.factor = 10000)
pbmc <- FindVariableFeatures(pbmc, selection.method = "vst", nfeatures = 2000)
all.genes <- rownames(pbmc)
pbmc <- ScaleData(pbmc, features = all.genes)
pbmc <- RunPCA(pbmc, features = VariableFeatures(object = pbmc), verbose = FALSE)
t0 <- proc.time()[["elapsed"]]
pbmc <- JackStraw(pbmc, num.replicate = 100, verbose = FALSE)
pbmc <- ScoreJackStraw(pbmc, dims = 1:20)
jackstraw_s <- proc.time()[["elapsed"]] - t0

js <- pbmc[["pca"]]@jackstraw
overall <- js@overall.p.values
writeLines(toJSON(list(
  seurat_version = as.character(packageVersion("Seurat")), n_features = nrow(pbmc), n_cells = ncol(pbmc),
  n_variable_features = length(VariableFeatures(pbmc)), top10_variable = head(VariableFeatures(pbmc), 10),
  pc_pvalues = as.numeric(overall[, "Score"]),
  n_features_below_score_thresh = as.integer(colSums(js@empirical.p.values[, 1:20] <= 1e-5)),
  stdev = Stdev(pbmc[["pca"]])[1:20], jackstraw_s = jackstraw_s
), auto_unbox = TRUE, digits = NA), file.path(out_dir, "tutorial.json"))

# -- export: counts (CSC), scaled data (genes x cells), names, HVG flags, Ensembl ids
counts <- LayerData(pbmc, assay = "RNA", layer = "counts")
scaled <- LayerData(pbmc, assay = "RNA", layer = "scale.data")[rownames(counts), colnames(counts)]
genes <- read.delim(file.path(data_dir, "genes.tsv"), header = FALSE, stringsAsFactors = FALSE)
ens <- genes$V1[match(rownames(counts), make.unique(genes$V2))]   # Read10X makes the symbols unique the same way
ens[is.na(ens)] <- "__unknown"
h <- H5File$new(file.path(out_dir, "pbmc3k_seurat.h5"), mode = "w")
h[["counts_i"]] <- counts@i; h[["counts_p"]] <- counts@p; h[["counts_x"]] <- counts@x
h[["dim"]] <- dim(counts)
h$create_dataset("scaled", robj = scaled, gzip_level = 2L)     # h5py reads it as cells x genes
h[["genes"]] <- rownames(counts); h[["cells"]] <- colnames(counts); h[["ensembl"]] <- ens
h[["hvg"]] <- as.integer(rownames(counts) %in% VariableFeatures(pbmc))
h[["probe"]] <- as.numeric(scaled[3, 1:5])                       # row 3, cells 1-5: orientation check
h$close_all()
cat("tutorial object:", nrow(pbmc), "features x", ncol(pbmc), "cells; JackStraw", round(jackstraw_s, 1), "s\n")
print(signif(overall, 3))
