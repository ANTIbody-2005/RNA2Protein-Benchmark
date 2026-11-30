# SPIDER zero-shot unseen-protein prediction.   env: spider_gpu (R, SPIDER package installed)
#
#   Rscript run_spider_unseen.R <dataset> <work_dir>
#
# Needs SPIDER_DIR = a clone of https://github.com/Bin-Chen-Lab/spider with its pretrained weights
# (SPIDER_python/SPIDER_weight/) and the bundled scarches-0.4.0/.
# Reads <work_dir>/<dataset>/ from export_inputs.py; writes <work_dir>/<dataset>_out/.
#
# SPIDER is pretrained and never sees our ADT, so it predicts every target protein in one pass;
# there is no per-fold training. Caveat: GSE164378 (PBMC) is part of SPIDER's own training
# reference, so its PBMC numbers are in-sample and optimistic.
suppressMessages({library(SPIDER); library(Seurat); library(Matrix)})
set.seed(0)
args <- commandArgs(trailingOnly = TRUE); ds <- args[1]; work <- args[2]
SP <- Sys.getenv("SPIDER_DIR"); if (SP == "") stop("set SPIDER_DIR to the SPIDER repository clone")
SW <- file.path(SP, "SPIDER_python/SPIDER_weight/unseen_file/")

# Fast override of SPIDER::get_gene_coexp. The stock version runs a pandas .corr() over every gene
# (O(g^2 n), single-threaded) and did not finish in > 50 min on a 19k-gene panel. predict_unseen
# only reads rows = (ensemble genes U targets) x cols = (shared features U targets), so compute that
# block with sparse cross-products on Seurat LogNormalize(1e4) data.
fast_coexp <- function(seurat_data, save_path, use_python_path) {
  DefaultAssay(seurat_data) <- "RNA"
  seurat_data <- NormalizeData(seurat_data, normalization.method = "LogNormalize", scale.factor = 10000, verbose = FALSE)
  D <- seurat_data@assays$RNA@data; allg <- rownames(D); n <- ncol(D)
  shared <- read.csv(paste0(SW, "shared_gene_features_20230115.csv"))$gene
  ensf <- read.csv(paste0(SW, "protein_gene_names_selected_final_ensemble members_from_combined_6_training_sets_DNN_onehot_celltype_tissue_disease_SCANVI_128dim_internal_val_threshold_0.6_20230115.csv"))
  ens <- ensf$gene_name; targets <- EVAL_GENES
  rows_g <- intersect(allg, union(ens, targets)); cols_g <- intersect(allg, union(shared, targets))
  Mr <- as.matrix(D[rows_g, , drop = FALSE]); Mc <- D[cols_g, , drop = FALSE]
  muR <- rowMeans(Mr); muC <- as.numeric(Matrix::rowMeans(Mc))
  sdR <- sqrt(pmax(rowMeans(Mr^2) - muR^2, 0)); sdC <- sqrt(pmax(as.numeric(Matrix::rowMeans(Mc^2)) - muC^2, 0))
  P <- as.matrix(Matrix::tcrossprod(Mr, Mc)) / n
  C <- (P - outer(muR, muC)) / outer(sdR, sdC); C[!is.finite(C)] <- 0
  df <- as.data.frame(C); rownames(df) <- rows_g; colnames(df) <- cols_g
  write.csv(df, paste0(save_path, "query_gene_coexpression.csv"))
  cat(sprintf("  [fast_coexp] wrote %d x %d co-expression\n", nrow(df), ncol(df)))
  invisible(NULL)
}
assignInNamespace("get_gene_coexp", fast_coexp, ns = "SPIDER")

IN <- file.path(work, ds); OUT <- file.path(work, paste0(ds, "_out"))
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
CTX <- list(GSE164378_PBMC = c("blood", "healthy"), GSE245108_BM = c("bone marrow", "healthy"),
            Monocyte = c("blood", "healthy"), Heyn_Tonsil_CITE = c("tonsil", "healthy"))[[ds]]

t0 <- Sys.time()
counts <- as(readMM(file.path(IN, "counts.mtx")), "CsparseMatrix")
rownames(counts) <- readLines(file.path(IN, "genes.txt")); colnames(counts) <- readLines(file.path(IN, "cells.txt"))
meta <- read.csv(file.path(IN, "meta.csv")); eval_genes <- readLines(file.path(IN, "eval_genes.txt"))
EVAL_GENES <<- eval_genes

seu <- CreateSeuratObject(counts = counts)
seu <- NormalizeData(seu, verbose = FALSE); seu <- FindVariableFeatures(seu, verbose = FALSE)
seu <- ScaleData(seu, verbose = FALSE); seu <- RunPCA(seu, npcs = 30, verbose = FALSE)
seu <- FindNeighbors(seu, dims = 1:30, verbose = FALSE); seu <- FindClusters(seu, resolution = 0.5, verbose = FALSE)
seu <- RunUMAP(seu, dims = 1:30, verbose = FALSE)
seu$study <- meta$study[match(colnames(seu), meta$cell)]

SPIDER_predict(
  seurat_data = seu, tissue = CTX[1], disease = CTX[2],
  SPIDER_model_file_path = file.path(SP, "SPIDER_python/SPIDER_weight/"),
  use_cell_type = "SingleR", protein = eval_genes, use_pretrain = "T",
  save_path = paste0(OUT, "/"), use_python_path = NULL, scarches_path = file.path(SP, "scarches-0.4.0/")
)
cat(sprintf("SPIDER %s done (%.0f min)\n", ds, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
