#!/usr/bin/env bash
# Export -> SPIDER -> score, per dataset. Resumable: skips SPIDER when its prediction already exists.
#
#   export R2P_DATA_DIR=...  SPIDER_DIR=...       # see ../README.md
#   bash run_spider.sh <work_dir> GSE164378_PBMC GSE245108_BM Heyn_Tonsil_CITE
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="$1"; shift
OUT_CSV="$HERE/../../results/rerun/allmethods_SPIDER_unseenP_per_protein.csv"
mkdir -p "$WORK" "$(dirname "$OUT_CSV")"
for ds in "$@"; do
  if [ ! -f "$WORK/${ds}_out/all_unseen_proteins_predicted.csv" ]; then
    [ -f "$WORK/$ds/counts.mtx" ] || conda run -n implement python -u "$HERE/export_inputs.py" "$ds" "$WORK"
    conda run -n spider_gpu Rscript "$HERE/run_spider_unseen.R" "$ds" "$WORK"
  fi
  conda run -n implement python -u "$HERE/score_spider.py" "$WORK" "$OUT_CSV" "$ds"
done
