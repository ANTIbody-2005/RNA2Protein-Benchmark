# RNA2Protein-Benchmark

A benchmark for predicting single-cell **surface-protein abundance (CITE-seq ADT) from RNA**. It
asks two different generalisation questions:

| benchmark | held-out unit | question |
|---|---|---|
| [`Unseen_cells/`](Unseen_cells/) | **cells** | The protein was measured in training. Can the model predict it in a cell, donor or cell type it has not seen? |
| [`Unseen_proteins/`](Unseen_proteins/) | **proteins** | The protein was never measured. Can the model predict it zero-shot? |

The two share only the datasets. A model can win one and be useless at the other: the unseen-cells
models learn a map from RNA to a *fixed* protein panel, while the unseen-protein models must predict
a column that does not exist in their training data.

![Median per-protein Pearson r, unseen cells](figures/unseen_cells_median.png)

---

## Repository layout

```
data/               build the benchmark inputs from public data; frozen labels and folds
Unseen_cells/       4 cell-holdout scenarios x 11 models: splits, models, runner, results
Unseen_proteins/    protein-holdout benchmark: models, runner, results; external/ = SPIDER, scProTrans
figures/            plot_results.py and the figures it draws from the result tables
env/                conda environment specs and a self-check
third_party/        fetch scripts for upstream code that is imported from source (sciPENN)
```

## Quick start

```bash
# 1. environments (see env/README.md)
bash env/verify_envs.sh

# 2. data: download the prepared inputs (Zenodo, ~11 GB extracted) and extract them into
#    one folder (see data/README.md), or rebuild them with data/prepare_data.py
export R2P_DATA_DIR=/path/to/r2p_data
conda activate implement

# 3. plumbing check on a few thousand cells
python Unseen_cells/smoke_test.py
python Unseen_proteins/smoke_test.py

# 4. full runs: one (model, scenario) at a time; outputs go to */results/rerun/
python Unseen_cells/run_benchmark.py --models PCA_Ridge --scenarios 5fold loo ctLOO ctdonorLOO
python Unseen_proteins/run_benchmark.py --models RNA Expression_neighbors

# 5. figures from the result tables (no data needed)
python figures/plot_results.py
```

A full sweep takes days of GPU time. For example, totalVI on the PBMC donor × cell-type holdout
alone took about 4.5 h after subsampling its training set. Both runners write one CSV per model and
resume dataset by dataset.

---

## 1. Datasets

| dataset | tissue | cells | proteins (scored) | unseen cells | unseen proteins |
|---|---|---|---|---|---|
| `GSE164378_PBMC` (Hao et al. 2021) | peripheral blood, 8 donors | 161,764 | 228 (205) | ✓ | ✓ |
| `GSE245108_BM` | bone marrow, 2 donors | 50,684 | 142 (128) | ✓ | ✓ |
| `Monocyte` (Lakkis et al. 2022) | peripheral blood, 4 donors | 36,655 | 283 (238) | ✓ | ✓ |
| `Heyn_Tonsil_CITE` (Human Tonsil Cell Atlas) | tonsil | 42,929 | 192 (192) | | ✓ |

Sources, preprocessing and the frozen cell-type labels and folds are documented in
[`data/README.md`](data/README.md). Only proteins whose cognate gene is in the RNA matrix are
scored. The target is the Seurat CLR of the ADT counts, computed over the full panel.

## 2. Unseen cells: four scenarios

All four hold out cells. They differ in what the held-out cells share with the training set
(definitions in [`Unseen_cells/splits.py`](Unseen_cells/splits.py)).

| scenario | key | what is hidden | what it measures |
|---|---|---|---|
| **Random 5-fold** | `5fold` | a random, cell-type-stratified 20 % of cells | interpolation only: the same donors and cell types are in training |
| **Donor holdout** | `loo` | one whole donor | transfer across individuals (batch, genetic and technical variation) |
| **Cell-type holdout** | `ctLOO` | one whole major cell type | transfer to a cell state never seen |
| **Donor × cell-type holdout** | `ctdonorLOO` | training excludes every cell of that type **and** every cell of that donor; scoring is on their intersection | both at once: a new cell state from a new individual |

The asymmetry in the fourth scenario is deliberate. Hiding only the intersection would leak: the
model could learn the cell type from other donors and the donor from other cell types, then
interpolate between them. Excluding both strata in full makes it a genuine double holdout.

### Models — [`Unseen_cells/models/`](Unseen_cells/models/)

| group | model | principle | env |
|---|---|---|---|
| baseline | `RNA` | the protein's own transcript, log-normalised, unfitted. A model that does not beat it has learned nothing. Scored on Pearson r only. | `implement` |
| baseline | `PCA_Ridge` | ridge regression on 45 RNA principal components; the linear reference | `implement` |
| baseline | `PCA_MLP` | one 256-unit GELU layer on the same components; the non-linear reference | `implement` |
| domain-specific | `Seurat` | anchor transfer: copies CLR protein from the training cells a query cell matches | `spider_gpu` |
| domain-specific | `scLinear` | regularised linear map from RNA PCA to CLR protein, with its own preprocessing | `spider_gpu` |
| domain-specific | `totalVI` | joint RNA + protein VAE; a held-out cell enters as a protein-free batch and is imputed | `implement` |
| domain-specific | `sciPENN` | encoder–decoder with a protein-specific head, trained on raw counts | `implement` + upstream source |
| domain-specific | `cTP-net` | shared transcriptome trunk with one small read-out head per protein (reimplemented) | `implement` |
| tabular foundation | `TabICL` | pretrained in-context regressor; RNA PCA(64) in, ADT CLR PCA(64) out, no gradient step | `tfm` |
| tabular foundation | `TabPFN_v3` | the same wrapper with the TabPFN v3 checkpoint | `tfm` |
| reference | `Cheating` | not a predictor: each test cell gets the mean **observed** CLR of its 8 nearest test-set neighbours in RNA PCA space. A strong upper reference for the pooled score; within a cell type it is not a ceiling (see §4) | `implement` |

Each model is scored on its native output scale: CLR for most, log1p CP10k for totalVI and sciPENN
(z-scored per protein before scoring). Converting everything to one scale would score a model
against a target it never optimised.

sciPENN is imported from its upstream source: run `bash third_party/setup_scipenn.sh` and set
`SCIPENN_SRC` as the script prints. `Unseen_cells/verify_scipenn.py` reruns it on held-out folds and
compares the result with the published predictions; see §5.

## 3. Unseen proteins

5-fold cross-validation **over the protein panel** (seed 0). Every cell is in training. In each
fold, that fold's proteins are treated as never measured: no antibody, no ADT column. All cells are
scored, so the median is taken over proteins.

| model | principle | env |
|---|---|---|
| `RNA` | the held-out protein's own transcript; the reference every zero-shot method must beat | `implement` |
| `Expression_neighbors` | softmax-weighted average of the observed CLR of the most similar **seen** proteins. Similarity is the cosine between coexpression fingerprints (each protein's cognate gene correlated against the HVG panel), which exist for a protein whose antibody was never run. | `implement` |
| `SPIDER` | pretrained ensemble keyed on gene coexpression and cell context ([Bin-Chen-Lab/spider](https://github.com/Bin-Chen-Lab/spider)) | `spider_gpu`, via [`external/`](Unseen_proteins/external/) |
| `scProTrans` | external sequence-guided transformer ([MengyuanZhaoo/ProTrans](https://github.com/MengyuanZhaoo/ProTrans)); predicts log-CP10k, so it is compared on Pearson r only | own environment, via [`external/`](Unseen_proteins/external/) |

The coexpression bilinear model developed alongside this benchmark is in a separate repository,
[RNA2Protein-ZeroShot](https://github.com/ANTIbody-2005/RNA2Protein-ZeroShot), and is scored on
the same protein folds.

## 4. Results

Result tables hold per-protein scores only, without prediction matrices.

```
Unseen_cells/results/per_protein_all_scenarios.csv   scenario, dataset, protein, method,
                                                     pearson, pearson_within, rmse, nrmse, source
Unseen_cells/results/median_by_scenario.csv          per (scenario, dataset, method, metric): median,
                                                     95 % CI, best method, paired difference, tied_with_best
Unseen_proteins/results/per_protein_unseenP.csv      dataset, protein, method, pearson, pearson_within, rmse, nrmse, source
Unseen_proteins/results/median_unseenP.csv           same layout as median_by_scenario.csv
```

### Two correlation metrics

- **`pearson` (pooled):** per protein, over every scored cell at once. This is the metric of the
  original benchmark. It rewards two different things: getting each cell type's mean level right,
  and ranking cells within a cell type.
- **`pearson_within` (within cell type):** per protein, computed separately inside each stratum of
  major cell type × donor (≥ 50 cells), then averaged over strata weighted by cell count. It keeps
  only the second part: does the model know which cells of the same type carry more of the protein?

Under the cell-type holdouts the two can diverge sharply, because the pooled score is then almost
entirely about predicting the mean level of a cell type the model has never seen.

### Where each number comes from (`source` column)

| source | meaning | models |
|---|---|---|
| `rerun` | produced by this repository's code; pooled r identical to the original run (all 8,422 overlapping per-protein values, max difference 6 × 10⁻⁹) | RNA, PCA_Ridge, PCA_MLP, Cheating (all datasets); cTP-net and sciPENN on Monocyte |
| `original, re-scored` | the original run's saved predictions, which reproduce the published per-protein r exactly, re-scored for `pearson_within` | cTP-net and sciPENN on PBMC and BM |
| `original, no predictions` | published pooled r only. No saved predictions reproduce these numbers, so `pearson_within` is missing | Seurat, scLinear, TabICL, TabPFN_v3, totalVI |

Filling in the last row needs a GPU rerun of those five models (about a day).

### How to read the medians

Every median comes with a 95 % bootstrap confidence interval (proteins resampled, 2000 times). Each
method is also compared with the best method of the same scenario by a paired bootstrap over the
proteins both score. **Bold** marks the best method and every method whose difference from it has a
CI that includes 0, i.e. that the data cannot tell apart from the best. Cheating is an oracle and is
never ranked. The intervals reflect which proteins happen to be on the panel, not training-seed
variance: every stochastic model was run once.

### Median per-protein Pearson r, unseen cells, GSE164378_PBMC

| model | random 5-fold | donor holdout | cell-type holdout | donor × cell-type |
|---|---|---|---|---|
| cognate RNA | 0.165 [0.09, 0.22] | 0.165 [0.09, 0.22] | 0.165 [0.09, 0.22] | 0.165 [0.09, 0.22] |
| PCA_Ridge | 0.559 [0.50, 0.62] | 0.515 [0.44, 0.57] | 0.288 [0.24, 0.36] | 0.251 [0.21, 0.30] |
| PCA_MLP | **0.598** [0.52, 0.65] | **0.546** [0.47, 0.59] | 0.260 [0.21, 0.34] | 0.223 [0.16, 0.28] |
| Seurat | **0.599** [0.52, 0.67] | **0.550** [0.47, 0.63] | 0.280 [0.22, 0.36] | 0.224 [0.16, 0.29] |
| scLinear | **0.598** [0.53, 0.66] | **0.554** [0.47, 0.60] | **0.348** [0.27, 0.42] | **0.290** [0.23, 0.36] |
| totalVI | 0.486 [0.40, 0.55] | 0.484 [0.40, 0.54] | −0.069 [−0.08, −0.05] | 0.056 [0.04, 0.07] |
| sciPENN | **0.600** [0.56, 0.64] | 0.429 [0.30, 0.52] | 0.232 [0.20, 0.25] | 0.069 [0.06, 0.08] |
| cTP-net | 0.555 [0.48, 0.60] | 0.500 [0.44, 0.57] | 0.259 [0.18, 0.30] | 0.195 [0.13, 0.25] |
| TabICL | 0.609 [0.54, 0.67] † | **0.553** [0.47, 0.63] | 0.242 [0.19, 0.33] | 0.215 [0.17, 0.29] |
| TabPFN_v3 | **0.610** [0.55, 0.67] | **0.556** [0.47, 0.63] | 0.235 [0.20, 0.34] | 0.207 [0.14, 0.30] |
| *Cheating (oracle)* | *0.590* | *0.620* | *0.599* | *0.622* |

† TabICL is below TabPFN_v3 on almost every protein by a hair. The paired difference (−0.001) is
statistically clear and practically irrelevant.

What the medians and intervals support:

1. **In distribution, the leading methods cannot be told apart.** Under random 5-fold on PBMC,
   TabPFN_v3, Seurat, PCA_MLP, scLinear and sciPENN (0.598–0.610) are statistically tied. On BM the
   tied group is TabPFN_v3, Seurat, PCA_MLP, scLinear and sciPENN. There is no single winner.
2. **Every model drops sharply on a new cell type.** Under the two cell-type holdouts, the best
   models fall to 0.24–0.37 on PBMC and BM. The pooled score of the Cheating oracle does not drop,
   but the oracle sees the held-out cells' measured protein, which gives it each cell type's mean
   level for free. The within-cell-type table below shows what is left once mean levels are taken
   out.
3. **A scLinear advantage on hard holdouts is real on PBMC only.** On PBMC, scLinear alone is
   best under both cell-type holdouts. On BM it is one of five or six statistically tied methods. On
   BM's donor × cell-type holdout, the best method (Seurat, 0.236) cannot even be separated from the
   unfitted cognate-RNA baseline (0.164).
4. **On Monocyte's donor × cell-type holdout, no trained model beats cognate RNA.** RNA (0.066) is
   the best entry; every trained model scores between −0.049 and 0.024. See the caveat on Monocyte's
   cell-type composition in §5.
5. **totalVI and sciPENN fall furthest under the hard holdouts** (PBMC donor × cell-type: 0.056 and
   0.069, the bottom two).

`GSE245108_BM` and `Monocyte`, with their intervals, are in `median_by_scenario.csv`.

### Median within-cell-type r, unseen cells

Available for the six models with saved predictions (see `source` above).

| model | PBMC 5-fold | PBMC donor × cell-type | BM 5-fold | BM donor × cell-type |
|---|---|---|---|---|
| cognate RNA | 0.039 | **0.039** | 0.057 | 0.057 |
| PCA_Ridge | 0.103 | 0.038 | 0.210 | 0.115 |
| PCA_MLP | 0.121 | **0.054** | 0.234 | 0.103 |
| sciPENN | **0.215** | **0.052** | **0.383** | **0.176** |
| cTP-net | 0.080 | 0.041 | 0.246 | 0.086 |
| *Cheating* | *0.109* | *0.121* | *0.216* | *0.237* |

All four scenarios are in the figure at the top and in `median_by_scenario.csv`.

What the within-cell-type metric shows:

1. **Most of the pooled score is cell-type level.** Under PBMC's donor × cell-type holdout,
   PCA_Ridge, PCA_MLP and cTP-net reach a pooled r of 0.20–0.25 but only 0.04–0.05 within cell type.
   That is no better than the unfitted cognate RNA (0.039, statistically tied with the best). Even in
   distribution (random 5-fold), pooled r of 0.55–0.60 becomes 0.08–0.22. The models largely learn which cell type a cell is and
   that type's protein levels, not finer variation within it.
2. **The Cheating oracle is not a ceiling within cell type.** Its 8-nearest-neighbour average of
   measured protein reaches 0.11–0.12 (PBMC) and 0.22–0.24 (BM) within cell type. Under random
   5-fold, sciPENN and PCA_MLP exceed it (on BM cTP-net too). It is a strong reference for the pooled score only. "The gap to the
   ceiling belongs to the models" holds for cell-type-level prediction, not for within-type
   variation.
3. **sciPENN ranks cells within a type best in distribution**, and this is partly its target.
   sciPENN is scored on log1p CP10k, the others on CLR. Scored against CLR instead, its 5-fold
   within-type r drops from 0.215 to 0.174 (PBMC) and 0.383 to 0.321 (BM), still ahead of PCA_MLP
   (0.121, 0.234). Under PBMC's donor × cell-type holdout it falls to 0.037 against CLR, below
   PCA_MLP (0.054).
4. **BM retains more within-type signal than PBMC** (5-fold 0.21–0.38 vs 0.08–0.22). A plausible
   reason, not tested here: BM's major groups, such as HSPC/progenitors, span differentiation
   trajectories along which surface proteins change continuously.

### Median per-protein Pearson r, unseen proteins

| model | GSE164378_PBMC | GSE245108_BM | Heyn_Tonsil | Monocyte |
|---|---|---|---|---|
| cognate RNA | 0.165 [0.09, 0.22] | 0.164 [0.13, 0.23] | 0.068 [0.05, 0.08] | 0.066 [0.05, 0.07] |
| Expression_neighbors | **0.249** [0.20, 0.31] | **0.256** [0.22, 0.31] | **0.131** [0.09, 0.16] | **0.239** [0.20, 0.30] |
| SPIDER | 0.211\* [0.13, 0.26] | 0.151 [0.11, 0.20] | **0.110** [0.09, 0.13] | 0.125 [0.10, 0.16] |
| scProTrans | 0.059 [0.03, 0.09] | 0.022 [−0.02, 0.09] | 0.018 [0.01, 0.04] | 0.062 [0.05, 0.07] |

\* in-sample: GSE164378 is part of SPIDER's training reference.

The naive neighbour average is the best zero-shot method on all four datasets. It is significantly
ahead of SPIDER on three of them and statistically tied with it on Tonsil. Within cell type its
lead over cognate RNA is smaller but holds: 0.059 / 0.116 / 0.131 vs 0.039 / 0.057 / 0.045 on PBMC
/ BM / Monocyte. SPIDER and scProTrans have no saved predictions, and Tonsil has no donor-level
strata in the prepared data, so those entries have no within-cell-type score. Tonsil is
scored on the 158 of its 192 antibodies that have a cognate gene in the RNA matrix, the set every
method covers. scProTrans was run on a 20,000-cell subsample and covers fewer proteins: only those it
could match to a protein-sequence embedding.

![Unseen proteins](figures/unseen_proteins_pearson.png)

## 5. Reproducibility notes

- **What has been re-run from this repository:**
  - `data/prepare_data.py` rebuilds all four datasets identically to the inputs behind the
    published results (`data/verify_prepared.py`: every check exact);
  - sciPENN on 13 held-out groups (below);
  - the full unseen-cells sweep for RNA, PCA_Ridge, PCA_MLP and Cheating on all three datasets, plus
    cTP-net and sciPENN on Monocyte, through `Unseen_cells/run_benchmark.py`. The pooled r is
    identical to the original run;
  - the unseen-protein RNA and Expression_neighbors rows, regenerated in full by
    `Unseen_proteins/run_benchmark.py`;
  - the smoke tests for every model (`*/results/smoke_test.log`).

  Seurat, scLinear, TabICL, TabPFN_v3 and totalVI come from the original per-model research scripts,
  which `Unseen_cells/run_benchmark.py` consolidates with the same splits, settings and scoring. They
  have not been re-run through it, and their published numbers have no matching saved predictions
  (`source` column, §4).
- **Labels and folds are frozen** in `data/splits/`.
- **sciPENN** is imported from upstream source at the pinned commit (`third_party/setup_scipenn.sh`).
  Two fixes were needed to rerun it:
  - the wrapper now feeds sciPENN exactly what the original run did (5000 highest-variance genes
    over all genes, full ADT panel as the training target);
  - upstream `build_dir` never terminates on an absolute path, so the wrapper replaces that helper
    with `os.makedirs`. The model and training are unchanged.

  `Unseen_cells/verify_scipenn.py` retrains sciPENN on 13 held-out groups (BM and PBMC; random
  5-fold, donor, cell-type and donor × cell-type holdouts) and compares the result with the
  published predictions ([`verify_scipenn.csv`](Unseen_cells/results/verify_scipenn.csv)). The
  median per-protein r matches within 0.013 in every group (≤ 0.001 on random 5-fold), and the
  median per-protein |Δr| is 0.001–0.024. sciPENN training is not seeded, so predictions agree to
  r = 0.98 in distribution and 0.75–0.93 on the hard holdouts, where run-to-run variance is
  largest.
- **SPIDER.** GSE164378 (PBMC) is part of SPIDER's own training reference, so its PBMC numbers are
  in-sample and optimistic.
- **Monocyte's cell-type holdouts are lopsided.** 35,262 of its 36,655 cells are monocytes. Holding
  out the monocyte group leaves about 1,400 training cells, and that one group dominates the pooled
  score. The other groups are tiny (Plasma 15 cells, Mast/Baso 19) and come from CellTypist labels
  on a monocyte-enriched sample. Read Monocyte's cell-type and donor × cell-type columns with this
  in mind, and do not average them with the other datasets.
- **scLinear** covers 176 of the 205 PBMC proteins. The rest come back as NaN and are excluded from
  its median rather than counted as zero.
- **Tonsil target.** Tonsil uses the centred-log variant (`log1p` minus the per-cell mean over
  proteins) instead of Seurat CLR, as in the original runs. Its scores are therefore against a
  slightly different target than the other datasets'.
- **The scProTrans and SPIDER drivers** in `Unseen_proteins/external/` are the original scripts
  with machine-specific paths replaced by arguments. They have not been re-run since.
