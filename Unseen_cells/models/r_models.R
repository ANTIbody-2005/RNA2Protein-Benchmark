#!/usr/bin/env Rscript
# Seurat anchor transfer and scLinear, driven from one file so the Python side can call either
# with the same contract. Run inside the `spider_gpu` environment (R 4.1.1 + Seurat 4 + scLinear).
#
#   Rscript r_models.R <model> <workdir>
#       model    Seurat | scLinear
#       workdir  a directory written by models/r_bridge.py, containing
#                  rna.mtx        HVG x cells raw counts (the dataset's 2000 HVGs), ALL cells
#                  adt_clr.npy -> adt_clr.mtx  proteins x cells observed CLR (train columns used)
#                  genes.txt, cells.txt, adt_names.txt
#                  train_idx.txt, test_idx.txt   1-based row indices into cells.txt
#   writes         pred_clr.mtx   proteins x test-cells predicted CLR
#
# Seurat: build a reference from the training cells (LogNormalize, 2000 variable features, PCA 30),
#   find transfer anchors between reference and query, then TransferData the reference's CLR ADT
#   through the anchor weights. This is imputation by weighted neighbour voting in a shared PCA
#   space - it does not learn an RNA -> protein function, it copies protein from the training cells
#   an unseen cell resembles.
# scLinear: a regularised linear map from RNA PCA to CLR protein, fitted on the training cells.
#   The interesting comparison against PCA_Ridge: same family, but scLinear brings its own
#   preprocessing and feature selection. RNA is normalised once per dataset with scLinear's own
#   scran normalisation over all cells (unsupervised; no protein involved), cached in
#   $SCLINEAR_NORM_CACHE, and the predictor is fitted directly on the scored CLR target.

suppressMessages({library(Matrix)})
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop("usage: Rscript r_models.R <Seurat|scLinear> <workdir>")
model <- args[1]; wd <- args[2]
set.seed(0)
N_REF_MAX <- 20000     # stratified cap on the Seurat reference; anchor finding is O(n_ref)
PCA_DIM <- 30

rna <- as(readMM(file.path(wd, "rna.mtx")), "CsparseMatrix")
adt <- as.matrix(readMM(file.path(wd, "adt_clr.mtx")))
genes <- readLines(file.path(wd, "genes.txt"))
cells <- readLines(file.path(wd, "cells.txt"))
anames <- readLines(file.path(wd, "adt_names.txt"))
rownames(rna) <- genes; colnames(rna) <- cells
rownames(adt) <- anames; colnames(adt) <- cells
tr <- as.integer(readLines(file.path(wd, "train_idx.txt")))
te <- as.integer(readLines(file.path(wd, "test_idx.txt")))
major <- if (file.exists(file.path(wd, "major.txt"))) readLines(file.path(wd, "major.txt")) else rep("all", length(cells))
message(sprintf("[%s] %d genes, %d train cells, %d test cells, %d proteins",
                model, nrow(rna), length(tr), length(te), nrow(adt)))

if (model == "Seurat") {
  suppressMessages(library(Seurat))
  if (length(tr) > N_REF_MAX) {                       # stratified downsample of the reference
    grp <- major[tr]
    idx <- unlist(lapply(split(seq_along(tr), grp), function(ix)
      if (length(ix) <= 1) ix else sample(ix, max(1, round(length(ix) * N_REF_MAX / length(tr))))))
    tr <- tr[idx]
    message(sprintf("  reference downsampled to %d cells", length(tr)))
  }
  ref <- CreateSeuratObject(counts = rna[, tr])
  ref <- NormalizeData(ref, verbose = FALSE)
  ref <- FindVariableFeatures(ref, nfeatures = 2000, verbose = FALSE)
  ref <- ScaleData(ref, verbose = FALSE)
  ref <- RunPCA(ref, npcs = PCA_DIM, verbose = FALSE)
  query <- CreateSeuratObject(counts = rna[, te])
  query <- NormalizeData(query, verbose = FALSE)
  nq <- length(te)
  ksc <- max(2, min(30, nq - 1)); kf <- min(200, nq); kw <- max(2, min(50, nq - 1))  # adapt to tiny blocks
  anchors <- FindTransferAnchors(reference = ref, query = query,
                                 normalization.method = "LogNormalize",
                                 reference.reduction = "pca", dims = 1:PCA_DIM,
                                 k.score = ksc, k.filter = kf, verbose = FALSE)
  imp <- TransferData(anchorset = anchors, refdata = adt[, tr],
                      weight.reduction = "pcaproject", dims = 1:PCA_DIM,
                      k.weight = kw, verbose = FALSE)
  pred <- as.matrix(GetAssayData(imp, slot = "data"))

} else if (model == "scLinear") {
  # scLinear calls into python through reticulate. Reticulate otherwise picks the *base* conda
  # python, whose numpy ABI does not match the one this R was built against, and fails with
  # "incompatible NumPy binary version". Pin it to this environment's own python.
  if (Sys.getenv("RETICULATE_PYTHON") == "") {
    Sys.setenv(RETICULATE_PYTHON = file.path(dirname(dirname(R.home())), "bin", "python"))
  }
  suppressMessages({library(Seurat); library(scLinear)})
  message(sprintf("  reticulate python: %s", Sys.getenv("RETICULATE_PYTHON")))
  # Normalise once per dataset (all cells). Normalising train and test blocks separately, as
  # scLinear does by default, changes the scale between them and fails on small blocks.
  cache <- Sys.getenv("SCLINEAR_NORM_CACHE")
  gn <- NULL
  if (nzchar(cache) && file.exists(cache)) {
    gn <- readRDS(cache)
    if (!identical(colnames(gn), cells) || !identical(rownames(gn), genes)) gn <- NULL
  }
  if (is.null(gn)) {
    gn <- gexp_normalize(rna)
    dimnames(gn) <- list(genes, cells)
    if (nzchar(cache)) {                               # write-then-rename: never a partial cache
      saveRDS(gn, paste0(cache, ".tmp")); file.rename(paste0(cache, ".tmp"), cache)
    }
    message("  scran-normalised all cells")
  }
  pip <- create_adt_predictor()
  # The target is the scored CLR itself; normalize_adt = FALSE so it is not CLR-transformed twice.
  pip <- fit_predictor(pipe = pip, gexp_train = gn[, tr], adt_train = adt[, tr],
                       normalize_gex = FALSE, normalize_adt = FALSE)
  out <- adt_predict(pipe = pip, gexp = gn[, te], normalize = FALSE)
  # adt_predict returns a Seurat Assay (v4) rather than a plain matrix; as.matrix() cannot coerce
  # an S4 Assay, so pull the data slot out first.
  pred <- if (inherits(out, "Assay")) as.matrix(GetAssayData(out, slot = "data")) else as.matrix(out)
  # The Assay rewrites "_" in feature names as "-": match on the rewritten form, or every protein
  # with an underscore in its name comes back missing.
  pred <- pred[match(gsub("_", "-", anames), gsub("_", "-", rownames(pred))), , drop = FALSE]

} else {
  stop(sprintf("unknown model %s", model))
}

stopifnot(ncol(pred) == length(te))
# A model need not cover the whole panel (scLinear predicts a subset). Missing rows come out as
# NA, which MatrixMarket cannot represent, so record which rows are real and zero the rest; the
# Python side turns the unmarked rows back into NaN.
covered <- as.integer(apply(pred, 1, function(r) all(is.finite(r))))
pred[!is.finite(pred)] <- 0
writeLines(as.character(covered), file.path(wd, "pred_covered.txt"))
writeMM(as(Matrix(pred, sparse = FALSE), "CsparseMatrix"), file.path(wd, "pred_clr.mtx"))
message(sprintf("[%s] %d of %d proteins predicted", model, sum(covered), length(covered)))
message(sprintf("[%s] wrote pred_clr.mtx  %d x %d", model, nrow(pred), ncol(pred)))
