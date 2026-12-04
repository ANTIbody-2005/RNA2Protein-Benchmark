# RNA2Protein-Benchmark

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24683409.svg)](https://doi.org/10.5281/zenodo.24683409)

A benchmark for predicting single-cell **surface-protein abundance (CITE-seq ADT) from RNA**,
under two kinds of generalisation:

| benchmark | held-out unit | question |
|---|---|---|
| [`Unseen_cells/`](Unseen_cells/) | **cells** | The protein was measured in training. Can the model predict it in a cell, donor or cell type it has not seen? |
| [`Unseen_proteins/`](Unseen_proteins/) | **proteins** | The protein was never measured. Can the model predict it zero-shot? |

![Median per-protein Pearson r, unseen cells](figures/unseen_cells_median.png)

---

## Repository layout

```
data/               build the benchmark inputs from public data; frozen labels and folds
Unseen_cells/       4 cell-holdout scenarios x 11 models: splits, models, runner, results
Unseen_proteins/    protein-holdout benchmark: models, runner, results; external/ = SPIDER, scProTrans
figures/            summary statistics and figures from the result tables
env/                conda environment specs and a self-check
third_party/        fetch script for sciPENN, imported from upstream source
```

## Quick start

```bash
# 1. environments (see env/README.md)
bash env/verify_envs.sh

# 2. data: download the prepared inputs (Zenodo, doi:10.5281/zenodo.24683409; ~11 GB extracted) into
#    one folder (see data/README.md), or rebuild them with data/prepare_data.py
export R2P_DATA_DIR=/path/to/r2p_data
conda activate implement

# 3. plumbing check on a few thousand cells
python Unseen_cells/smoke_test.py
python Unseen_proteins/smoke_test.py

# 4. full runs: one (model, scenario) at a time; outputs go to */results/rerun/
python Unseen_cells/run_benchmark.py --models PCA_Ridge --scenarios 5fold loo ctLOO ctdonorLOO
python Unseen_proteins/run_benchmark.py --models RNA Expression_neighbors

# 5. summary statistics and figures from the result tables (no data needed)
python figures/summarize.py
python figures/plot_results.py
```

The five slowest models (Seurat, scLinear, totalVI, TabICL, TabPFN_v3) take about 16 h over all
datasets and scenarios on one 24 GB GPU.

---

## 1. Datasets

| dataset | tissue | cells | proteins (scored) | unseen cells | unseen proteins |
|---|---|---|---|---|---|
| `GSE164378_PBMC` (Hao et al. 2021) | peripheral blood, 8 donors | 161,764 | 228 (205) | ✓ | ✓ |
| `GSE245108_BM` | bone marrow, 2 donors | 50,684 | 142 (128) | ✓ | ✓ |
| `Monocyte` (Lakkis et al. 2022) | peripheral blood, 4 donors | 36,655 | 283 (238) | ✓ | ✓ |
| `Heyn_Tonsil_CITE` (Human Tonsil Cell Atlas) | tonsil | 42,929 | 192 (158) | | ✓ |

Only proteins whose cognate gene is in the RNA matrix are scored. The target is the Seurat CLR of
the ADT counts over the full panel. Sources, preprocessing, labels and folds:
[`data/README.md`](data/README.md).

## 2. Unseen cells

| scenario | key | what is hidden |
|---|---|---|
| **Random 5-fold** | `5fold` | a random, cell-type-stratified 20 % of cells |
| **Donor holdout** | `loo` | one whole donor |
| **Cell-type holdout** | `ctLOO` | one whole major cell type |
| **Donor × cell-type holdout** | `ctdonorLOO` | every cell of that type **and** every cell of that donor; scored on their intersection |

Definitions: [`Unseen_cells/splits.py`](Unseen_cells/splits.py).

### Models — [`Unseen_cells/models/`](Unseen_cells/models/)

| group | model | principle | env |
|---|---|---|---|
| baseline | `RNA` | the protein's own transcript, log-normalised, unfitted | `implement` |
| baseline | `PCA_Ridge` | ridge regression on 45 RNA principal components | `implement` |
| baseline | `PCA_MLP` | one 256-unit GELU layer on the same components | `implement` |
| domain-specific | `Seurat` | anchor transfer of CLR protein from matched training cells | `spider_gpu` |
| domain-specific | `scLinear` | linear map from RNA to CLR protein, with its own preprocessing | `spider_gpu` |
| domain-specific | `totalVI` | joint RNA + protein VAE; held-out cells enter as a protein-free batch | `implement` |
| domain-specific | `sciPENN` | encoder–decoder with a protein-specific head, trained on raw counts | `implement` + upstream source |
| domain-specific | `cTP-net` | shared transcriptome trunk with one read-out head per protein (reimplemented) | `implement` |
| tabular foundation | `TabICL` | in-context regressor; RNA PCA(64) in, ADT CLR PCA(32) out, 5,000-cell context | `tfm` |
| tabular foundation | `TabPFN_v3` | the same wrapper with the TabPFN v3 checkpoint | `tfm` |
| reference | `Cheating` | oracle, not a predictor: mean **observed** CLR of a test cell's 8 nearest test-set neighbours | `implement` |

Each model is scored on its native output scale: CLR for most, log1p CP10k for sciPENN, log1p
counts for totalVI. sciPENN is imported from upstream: run `bash third_party/setup_scipenn.sh` and
set `SCIPENN_SRC` as it prints.

## 3. Unseen proteins

5-fold cross-validation **over the protein panel** (seed 0): each fold's proteins are treated as
never measured, every cell is scored, and the median is taken over proteins.

| model | principle | env |
|---|---|---|
| `RNA` | the held-out protein's own transcript | `implement` |
| `Expression_neighbors` | weighted average of the observed CLR of the most similar seen proteins, by cosine similarity of their RNA coexpression fingerprints | `implement` |
| `SPIDER` | pretrained ensemble on gene coexpression and cell context ([Bin-Chen-Lab/spider](https://github.com/Bin-Chen-Lab/spider)) | `spider_gpu`, via [`external/`](Unseen_proteins/external/) |
| `scProTrans` | sequence-guided transformer ([MengyuanZhaoo/ProTrans](https://github.com/MengyuanZhaoo/ProTrans)); predicts log-CP10k | own environment, via [`external/`](Unseen_proteins/external/) |

The coexpression bilinear model is in
[RNA2Protein-ZeroShot](https://github.com/ANTIbody-2005/RNA2Protein-ZeroShot).

## 4. Results

```
Unseen_cells/results/per_protein_all_scenarios.csv   scenario, dataset, protein, method,
                                                     pearson, pearson_within, rmse, nrmse, source
Unseen_cells/results/median_by_scenario.csv          per (scenario, dataset, method, metric): median,
                                                     95 % CI, best method, paired difference, tied_with_best
Unseen_proteins/results/per_protein_unseenP.csv      dataset, protein, method, pearson, pearson_within, rmse, nrmse, source
Unseen_proteins/results/median_unseenP.csv           same layout as median_by_scenario.csv
```

- **`pearson` (pooled):** per protein, over all scored cells.
- **`pearson_within`:** per protein, inside each major cell type × donor stratum (≥ 50 cells),
  averaged over strata weighted by cell count.

`source`: `rerun` = produced by `Unseen_cells/run_benchmark.py`; `original, re-scored` = saved
predictions of the original run (cTP-net and sciPENN on PBMC and BM).

Medians carry a 95 % bootstrap CI over proteins (2000 resamples). **Bold** = the best method, or
tied with it (paired-bootstrap CI of the difference includes 0). Cheating is never ranked.

### Median per-protein Pearson r, unseen cells, GSE164378_PBMC

| model | random 5-fold | donor holdout | cell-type holdout | donor × cell-type |
|---|---|---|---|---|
| cognate RNA | 0.165 [0.09, 0.22] | 0.165 [0.10, 0.22] | 0.165 [0.09, 0.22] | 0.165 [0.09, 0.23] |
| PCA_Ridge | 0.559 [0.50, 0.62] | 0.515 [0.44, 0.57] | 0.288 [0.24, 0.35] | 0.251 [0.21, 0.30] |
| PCA_MLP | **0.598** [0.52, 0.65] | **0.546** [0.47, 0.59] | 0.260 [0.19, 0.34] | 0.223 [0.16, 0.28] |
| Seurat | **0.604** [0.52, 0.67] | **0.545** [0.47, 0.62] | 0.288 [0.20, 0.36] | 0.211 [0.15, 0.30] |
| scLinear | **0.600** [0.53, 0.66] | **0.558** [0.47, 0.59] | **0.353** [0.27, 0.41] | **0.288** [0.23, 0.36] |
| totalVI | 0.482 [0.38, 0.54] | 0.485 [0.41, 0.55] | −0.094 [−0.11, −0.07] | 0.049 [0.04, 0.07] |
| sciPENN | **0.600** [0.56, 0.64] | 0.429 [0.30, 0.52] | 0.232 [0.20, 0.25] | 0.069 [0.06, 0.08] |
| cTP-net | 0.555 [0.48, 0.60] | 0.500 [0.44, 0.58] | 0.259 [0.18, 0.30] | 0.195 [0.14, 0.26] |
| TabICL | 0.608 [0.54, 0.67] † | **0.557** [0.47, 0.63] | 0.292 [0.22, 0.35] | 0.223 [0.17, 0.31] |
| TabPFN_v3 | **0.609** [0.54, 0.67] | **0.558** [0.48, 0.63] | 0.290 [0.22, 0.36] | 0.216 [0.15, 0.28] |
| *Cheating (oracle)* | *0.590* | *0.620* | *0.599* | *0.622* |

† 0.001 below TabPFN_v3 on almost every protein: separable, but negligible.

1. **In distribution there is no single winner.** Under random 5-fold, TabPFN_v3, Seurat, PCA_MLP,
   scLinear and sciPENN are tied on PBMC (0.598–0.609) and on BM.
2. **Every model drops sharply on a new cell type**, to 0.23–0.39 for the best model on PBMC and BM.
3. **scLinear is the only best model under both cell-type holdouts, on PBMC only.** On BM four to six
   methods tie, and under donor × cell-type the best (Seurat, 0.229) is tied with cognate RNA (0.164).
4. **On Monocyte's donor × cell-type holdout no trained model beats cognate RNA** (0.066 vs −0.049
   to 0.024).
5. **totalVI and sciPENN fall furthest under the hard holdouts** (PBMC donor × cell-type 0.049 and
   0.069).

BM and Monocyte, with intervals, are in `median_by_scenario.csv`.

### Median within-cell-type r, unseen cells

| model | PBMC 5-fold | PBMC donor × cell-type | BM 5-fold | BM donor × cell-type |
|---|---|---|---|---|
| cognate RNA | 0.039 | 0.039 | 0.057 | 0.057 |
| PCA_Ridge | 0.103 | 0.038 | 0.210 | 0.115 |
| PCA_MLP | 0.121 | 0.054 | 0.234 | 0.103 |
| Seurat | 0.113 | 0.044 | 0.257 | **0.151** |
| scLinear | 0.128 | 0.066 | 0.251 | **0.155** |
| totalVI | 0.180 | **0.097** | 0.233 | 0.139 |
| sciPENN | **0.215** | 0.052 | **0.383** | **0.176** |
| cTP-net | 0.080 | 0.041 | 0.246 | 0.086 |
| TabICL | 0.125 | 0.048 | 0.274 | **0.147** |
| TabPFN_v3 | 0.128 | 0.052 | 0.281 | **0.152** |
| *Cheating* | *0.109* | *0.121* | *0.216* | *0.237* |

1. **Most of the pooled score is cell-type level.** Under PBMC's donor × cell-type holdout, the
   models with pooled r of 0.20–0.29 reach only 0.04–0.07 within cell type, against 0.039 for
   cognate RNA; under random 5-fold, pooled 0.48–0.61 becomes 0.08–0.22.
2. **The Cheating oracle is not a ceiling within cell type.** Under random 5-fold, seven of nine
   trained models exceed it on PBMC, and all but PCA_Ridge on BM.
3. **BM retains more within-type signal than PBMC** (random 5-fold 0.21–0.38 vs 0.08–0.22).

### Median per-protein Pearson r, unseen proteins

| model | GSE164378_PBMC | GSE245108_BM | Heyn_Tonsil | Monocyte |
|---|---|---|---|---|
| cognate RNA | 0.165 [0.09, 0.22] | 0.164 [0.13, 0.23] | 0.068 [0.05, 0.08] | 0.066 [0.05, 0.07] |
| Expression_neighbors | **0.249** [0.20, 0.31] | **0.256** [0.22, 0.31] | **0.131** [0.09, 0.16] | **0.239** [0.20, 0.30] |
| SPIDER | 0.211\* [0.13, 0.26] | 0.151 [0.11, 0.20] | **0.110** [0.09, 0.13] | 0.125 [0.10, 0.16] |
| scProTrans | 0.059 [0.03, 0.09] | 0.022 [−0.02, 0.09] | 0.018 [0.01, 0.04] | 0.062 [0.05, 0.07] |

\* in-sample: GSE164378 is part of SPIDER's training reference.

Expression_neighbors is best on all four datasets (tied with SPIDER on Tonsil). Within cell type
it reaches 0.059 / 0.116 / 0.131 vs 0.039 / 0.057 / 0.045 for cognate RNA on PBMC / BM / Monocyte;
SPIDER, scProTrans and Tonsil have no within-cell-type score. scProTrans was run on a 20,000-cell
subsample and covers only proteins with a sequence embedding.

![Unseen proteins](figures/unseen_proteins_pearson.png)

## 5. Notes

- **Re-run from this repository:** the data build (`data/verify_prepared.py`: every check exact),
  the full unseen-cells sweep except cTP-net and sciPENN on PBMC and BM, the unseen-protein RNA and
  Expression_neighbors rows, and the smoke tests (`*/results/smoke_test.log`).
- **Settings.** Seurat and scLinear take the raw counts of the dataset's 2000 HVGs; scLinear's RNA
  is scran-normalised once per dataset. totalVI uses 4000 seurat_v3 HVGs, the full ADT panel and,
  on PBMC, a 40,000-cell training subsample per split group. TabPFN_v3 uses 4 estimators.
- **Unscored cells.** Seurat failed on 13 small split groups and scLinear on 2 (at most 313 of
  Monocyte's 36,655 cells); those cells are left out of the score.
- **Labels and folds are frozen** in `data/splits/`.
- **sciPENN** is imported from upstream at a pinned commit; the wrapper replaces upstream
  `build_dir`, which never terminates on an absolute path, with `os.makedirs`.
  `Unseen_cells/verify_scipenn.py` retrains it on 13 held-out groups: median per-protein r matches
  the original run within 0.013 ([`verify_scipenn.csv`](Unseen_cells/results/verify_scipenn.csv)).
- **Monocyte** is 96 % monocytes (35,262 of 36,655 cells), so its cell-type holdouts are dominated
  by that one group, and the other groups are small (Plasma 15 cells, Mast/Baso 19).
- **Tonsil** uses the centred-log target (`log1p` minus the per-cell mean over proteins) instead of
  Seurat CLR.
- **SPIDER and scProTrans drivers** in `Unseen_proteins/external/` are the original scripts with
  paths made into arguments; they have not been re-run.
