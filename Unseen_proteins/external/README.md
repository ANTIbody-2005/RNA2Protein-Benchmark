# External zero-shot methods: SPIDER and scProTrans

Both come with their own code, weights and environments, so they run from shell drivers here
instead of through `../run_benchmark.py`. Both write per-protein scores to
`../results/rerun/allmethods_<method>_unseenP_per_protein.csv`, in the same format as the other
methods.

These drivers are the original runs' scripts with machine-specific paths replaced by arguments
and environment variables. They have not been re-run since that change.

## SPIDER

Upstream: <https://github.com/Bin-Chen-Lab/spider> (R package plus pretrained weights).

```bash
export R2P_DATA_DIR=/path/to/r2p_data
export SPIDER_DIR=/path/to/spider          # clone with SPIDER_python/SPIDER_weight/ and scarches-0.4.0/
bash spider/run_spider.sh /path/to/work GSE164378_PBMC GSE245108_BM Heyn_Tonsil_CITE
```

- SPIDER is pretrained and never sees this dataset's ADT, so it predicts every target protein in a
  single pass. There is no per-fold training, and the protein folds do not change its score.
- `run_spider_unseen.R` replaces `SPIDER::get_gene_coexp` with a sparse computation of the one
  block `predict_unseen` reads. The stock version runs a dense all-gene `.corr()` and did not finish
  in over 50 minutes on a 19k-gene matrix.
- **Caveat:** GSE164378 (PBMC) is part of SPIDER's training reference, so its PBMC numbers are
  in-sample and optimistic.

## scProTrans

Upstream: <https://github.com/MengyuanZhaoo/ProTrans> (MIT licence). You need the repository
and its pretrained gene and protein sequence embeddings, as described in its README.

```bash
git clone https://github.com/MengyuanZhaoo/ProTrans /path/to/scProTrans
cd /path/to/scProTrans && git apply /path/to/ProTrans_folds.patch
export R2P_DATA_DIR=/path/to/r2p_data PROTRANS_DIR=/path/to/scProTrans
bash scprotrans/run_folds.sh GSE245108_BM /path/to/work 50
```

What `ProTrans_folds.patch` changes:

1. `ProTrans.py`: when `PROTRANS_FOLD_K` is set, the held-out proteins are this benchmark's
   protein fold `k` (read from `PROTRANS_FOLD_MAP`), instead of a random 60/40 split. A finished
   fold is not retrained, and `torch.load(..., weights_only=False)` keeps it working on torch ≥ 2.6.
2. `encode.py`: strips the `HU_` prefix of the BM antibody names before matching them to UniProt;
   otherwise no BM protein gets a sequence embedding.

Settings of the published runs:

- **Cells:** a fixed 20,000-cell subsample per dataset (seed 0), scored on those cells.
- **Genes:** 4,000 HVGs.
- **Epochs:** 200 for PBMC; 50 with patience 12 for BM, Monocyte and Tonsil.
- **Output scale:** log-CP10k, so only Pearson r is comparable with the other methods.
