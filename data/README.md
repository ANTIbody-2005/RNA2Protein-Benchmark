# Data

No expression data is stored in this repository. This folder holds what is needed to rebuild the
exact benchmark inputs from the public sources:

| file | what it is |
|---|---|
| `prepare_data.py` | builds the benchmark inputs (QC, normalisation, HVG, PCA, CLR target, eval panel) |
| `verify_prepared.py` | compares a rebuilt data directory with a reference copy, check by check |
| `splits/<dataset>_meta.csv.gz` | **frozen** per-cell table: `cell, fold, cell_type, donor, major` — the exact labels and folds every published number was produced with |

## 1. Datasets

| benchmark name | used in | source | tissue | cells after QC | proteins (eval panel) |
|---|---|---|---|---|---|
| `GSE164378_PBMC` | unseen cells, unseen proteins | GEO [GSE164378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164378) — Hao et al. 2021, *Cell* | peripheral blood, 8 donors | 161,764 | 228 (205) |
| `GSE245108_BM` | unseen cells, unseen proteins | GEO [GSE245108](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE245108) — samples of donors BF21 and WF26 (CD271 / CD34 / TNC) | bone marrow, 2 donors | 50,684 | 142 (128) |
| `Monocyte` | unseen cells, unseen proteins | Lakkis et al. 2022, *Nat. Mach. Intell.* (Mingyao Li lab, UPenn); [Box download](https://upenn.box.com/s/64c9fsex50g1bhv67893cpdg9c5jqjzo) | peripheral blood, 4 donors × 2 replicates | 36,655 | 283 (238) |
| `Heyn_Tonsil_CITE` | unseen proteins | Zenodo [8373756](https://zenodo.org/records/8373756) — Massoni-Badosa et al., Human Tonsil Cell Atlas | tonsil | 42,929 (no QC) | 192 (192) |

`prepare_data.py` reads these as standardised per-sample h5ad files (`dataset-v3` schema: raw RNA
counts in `layers['counts']`, raw ADT in `obsm['protein_counts']`, antibody→gene table in
`uns['protein_map']`), laid out as `<h5ad-dir>/<source folder>/<sample>.h5ad` with source folders
`GSE164378_PBMC`, `GSE245108_BM`, `Li_Monocyte`, `Heyn_Tonsil`.

## 2. Get the prepared inputs

**Download (recommended).** The prepared inputs are on Zenodo:
[10.5281/zenodo.24683409](https://doi.org/10.5281/zenodo.24683409) (CC BY 4.0, 3.2 GB). Download the four `r2p_<dataset>.tar.gz` archives and
`cognate_map.csv`, check them against `MD5SUMS.txt`, and extract everything into one directory:

```bash
export R2P_DATA_DIR=/path/to/r2p_data && mkdir -p $R2P_DATA_DIR && cd $R2P_DATA_DIR
md5sum -c MD5SUMS.txt
for f in r2p_*.tar.gz; do tar -xzf "$f"; done        # -> processed/, r_export/
```

**Or build them** from the standardised per-sample h5ad files:

```bash
conda activate implement
export R2P_DATA_DIR=/path/to/r2p_data          # where the prepared inputs go
python data/prepare_data.py --h5ad-dir /path/to/02_h5ad
```

What it does, per unseen-cells dataset (PBMC, BM, Monocyte):

1. Concatenate the samples. Antibody names are normalised first (`[^A-Za-z0-9]+ → _`, upper case)
   because the same antibody is spelled differently across samples; without this an inner join drops
   Monocyte from 283 to 156 proteins.
2. QC: ≥ 200 genes per cell, < 15 % mitochondrial reads, genes in ≥ 3 cells.
3. `normalize_total(1e4)` + `log1p`; 2000 HVGs (`flavor="seurat"`); 50-component PCA on the HVGs.
4. Attach `cell_type`, `donor`, `major`, `fold` from `splits/<dataset>_meta.csv.gz`.
5. **Eval panel** = antibodies whose cognate gene is present in the RNA matrix (isotype controls,
   complexes and unmapped antibodies drop out). **Target** = Seurat CLR (per cell) computed over the
   *full* panel, then restricted to the eval panel.

Tonsil is used only by the unseen-protein benchmark: no QC, all 192 antibodies, author cell types.
Its target is the centred-log variant (`log1p(x)` minus the per-cell mean over proteins), not Seurat
CLR — that is what the published unseen-protein numbers used, so it is kept.

Output layout under `$R2P_DATA_DIR` — this is what the benchmark code reads:

```
processed/<dataset>.h5ad
r_export/<dataset>_{cells.txt, adt_names.txt, truth_clr.npy, adt.mtx, meta.csv}
cognate_map.csv                       dataset, protein, gene
```

About 11 GB in total (10 GB of it the processed h5ad files); PBMC dominates. Building all four
datasets took about 5 minutes on the development server.

## 3. Why the labels and folds are frozen

Cell types come from the authors where they exist (PBMC: Azimuth `celltype_l2`; Tonsil: atlas
labels) and from CellTypist `Immune_All_Low` with majority voting otherwise (BM, Monocyte). Folds are
`StratifiedKFold(5, shuffle=True, random_state=0)` on `cell_type`, with types of < 5 cells pooled
into one stratum. `major` groups the fine labels into the coarse types the cell-type holdouts leave
out (e.g. PBMC `CD4 TCM`, `Treg`, … → `CD4 T`).

CellTypist and Leiden results shift between package versions, and every label change moves cells
between folds. Shipping the assignments makes the splits identical for anyone who reruns the
benchmark, which is the point of a benchmark.

## 4. Check a rebuild

```bash
python data/verify_prepared.py --new $R2P_DATA_DIR --ref /path/to/reference
```

Checks cell order, eval panel, folds and labels, raw ADT and RNA counts, genes and HVG set, the CLR
target and log-normalised matrix, and PCA up to the sign of each component.
