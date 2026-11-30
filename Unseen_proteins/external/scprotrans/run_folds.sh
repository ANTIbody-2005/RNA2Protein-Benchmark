#!/usr/bin/env bash
# scProTrans zero-shot, 5-fold over proteins, for one dataset. Resumable (skips folds with prediction.csv).
#
#   export R2P_DATA_DIR=...
#   export PROTRANS_DIR=<scProTrans repository, with ProTrans_folds.patch applied and its
#                        dataset/ embeddings downloaded as its README describes>
#   bash run_folds.sh <dataset> <work_dir> [epochs]
#
# The published numbers used epochs=200 for GSE164378_PBMC and epochs=50 (patience 12) for
# GSE245108_BM, Monocyte and Heyn_Tonsil_CITE.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ds="$1"; WORK="$2"; EPOCHS="${3:-50}"
: "${PROTRANS_DIR:?set PROTRANS_DIR}"
DD="$WORK/${ds}_data"
[ -f "$DD/rna.csv" ] || python -u "$HERE/prep_data.py" "$ds" "$DD"
export PROTRANS_FOLD_MAP="$DD/fold_map.csv"
cd "$PROTRANS_DIR/code"
for k in 0 1 2 3 4; do
  OUT="$WORK/${ds}_fold$k"; mkdir -p "$OUT"
  if [ ! -f "$OUT/prediction.csv" ]; then
    PROTRANS_FOLD_K=$k python -u ProTrans.py --mode zeroshot --data_dir "$DD" --out_dir "$OUT" \
      --epochs "$EPOCHS" --patience 12 > "$OUT/train.log" 2>&1
  fi
done
python -u "$HERE/score_folds.py" "$ds" "$WORK" "$HERE/../../results/rerun/allmethods_scProTrans_unseenP_per_protein.csv"
