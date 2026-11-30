# Conda environments

The benchmark uses four conda environments (linux-64, exported 2026-09-04). `verify_envs.sh`
checks that each one imports what it is used for:

```bash
bash env/verify_envs.sh              # all four; expect ALL ENVIRONMENTS OK
bash env/verify_envs.sh implement    # one
```

| environment | used for | key versions |
|---|---|---|
| **`implement`** | data preparation, cognate RNA, PCA_Ridge, PCA_MLP, cTP-net, totalVI, sciPENN, the Cheating oracle, Expression_neighbors, scoring and figures | py3.10 · torch 2.6.0+cu124 · scanpy 1.11.5 · anndata 0.11.4 · scvi-tools |
| **`spider_gpu`** | Seurat, scLinear, SPIDER | R 4.1.1 · Seurat 4 · py3.9 · torch 1.13.1+cu117 · scvi-tools 0.12.1 |
| **`tfm`** | TabICL, TabPFN v3 | py3.11 · torch 2.6.0+cu124 · tabpfn 8.1.0 · tabicl 2.1.1 |
| **`tfm_pfn`** | TabPFN v2 (not in the headline figure) | py3.11 · torch 2.13.0+cu130 · tabpfn 2.2.1 |

`tfm` and `tfm_pfn` hold two incompatible generations of the `tabpfn` package (8.1.0 vs 2.2.1);
they cannot be merged.

The `tfm` environments have no scanpy. Run any `implement` model first: `common.load_dataset`
then writes a plain-numpy cache under `Unseen_cells/cache/` that the `tfm` models read.

## Rebuild

**Exact (same platform, linux-64):**

```bash
conda create -n implement --file env/specs/implement.explicit.txt
conda activate implement
pip install -r env/specs/implement.requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
```

**By intent (portable):**

```bash
conda env create -f env/specs/<env>.yml -c conda-forge -c bioconda
conda activate <env>
pip install -r env/specs/<env>.requirements.txt
```

`implement.yml` and the `tfm*.yml` files contain little more than the Python version, because
those environments were built with pip. Their real specification is `*.requirements.txt`.
`spider_gpu.yml` was built with conda and lists every package.

**PyTorch wheels.** `pip` needs the PyTorch index to resolve the `+cuNNN` builds; without it you
get a CPU build or an error.

| environment | torch | index | minimum NVIDIA driver |
|---|---|---|---|
| `implement`, `tfm` | 2.6.0+cu124 | `https://download.pytorch.org/whl/cu124` | ≥ 550 |
| `tfm_pfn` | 2.13.0+cu130 | `https://download.pytorch.org/whl/cu130` | ≥ 580 |
| `spider_gpu` | 1.13.1+cu117 | `https://download.pytorch.org/whl/cu117` | ≥ 515 |

**R packages (`spider_gpu`).** SPIDER, scLinear, scDblFinder and scMRMA were installed from
GitHub and Bioconductor and are not in the conda record. `specs/spider_gpu.R-packages.csv` lists
every R package with its version.

```bash
conda activate spider_gpu
export PATH="$CONDA_PREFIX/bin:$PATH"     # otherwise install_github cannot find a compiler
R -q -e 'BiocManager::install("scDblFinder", ask=FALSE, update=FALSE)'
R -q -e 'remotes::install_github("DanHanh/scLinear", upgrade="never")'
R -q -e 'remotes::install_github("Bin-Chen-Lab/spider", upgrade="never")'
```

**Code that is not in any environment.** sciPENN is imported from its upstream source; run
`third_party/setup_scipenn.sh`. scProTrans has its own repository and environment; see
`Unseen_proteins/external/README.md`.

## Files

```
env/
├── README.md
├── verify_envs.sh
└── specs/
    ├── <env>.yml                  conda env export --from-history
    ├── <env>.explicit.txt         conda list --explicit (exact builds, linux-64)
    ├── <env>.pip.txt              raw pip freeze, archival only
    ├── <env>.requirements.txt     pip freeze minus the conda-provided `@ file://` entries
    └── spider_gpu.R-packages.csv  R packages with versions
```

## Troubleshooting

- **`import torch` reports a CUDA error.** The driver is older than the table above allows. CPU
  analysis still works; training the neural models does not.
- **`install_github` says "Could not find tools necessary to compile".** Run
  `export PATH="$CONDA_PREFIX/bin:$PATH"` first.
- **`pip install -r` fails on an `@ file:///...` path.** Use `*.requirements.txt`, not `*.pip.txt`.
