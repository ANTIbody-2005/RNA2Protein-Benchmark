#!/usr/bin/env bash
# Smoke-test every environment: does it import/load the packages it exists for?
# Usage:  bash verify_envs.sh [env ...]      (default: all)
# Exit 0 only if every checked environment passes.
set -uo pipefail

CONDA_SH="${CONDA_SH:-$HOME/anaconda3/etc/profile.d/conda.sh}"
[ -f "$CONDA_SH" ] || { echo "conda.sh not found at $CONDA_SH (set CONDA_SH=...)"; exit 2; }
# shellcheck disable=SC1090
source "$CONDA_SH"
ENVS_DIR="$(conda info --base)/envs"

fail=0
pass() { printf "  \033[32m✓\033[0m %s\n" "$1"; }
bad()  { printf "  \033[31m✗\033[0m %s\n" "$1"; fail=1; }

py_check() {   # py_check <env> <module> [<module> ...]
    local env=$1; shift
    local py="$ENVS_DIR/$env/bin/python"
    [ -x "$py" ] && [ -n "$*" ] || { bad "$env: no python"; return; }
    for m in "$@"; do
        if v=$("$py" -c "import importlib,sys
m=importlib.import_module('$m')
print(getattr(m,'__version__','') or '')" 2>/dev/null); then
            pass "$env  $m ${v:+($v)}"
        else
            bad "$env  $m  -- import failed"
        fi
    done
}

r_check() {    # r_check <env> <pkg> [<pkg> ...]
    local env=$1; shift
    local r="$ENVS_DIR/$env/bin/R"
    [ -x "$r" ] || { bad "$env: no R"; return; }
    for p in "$@"; do
        if "$r" -q --no-save -e "q(status=if(requireNamespace('$p',quietly=TRUE)) 0 else 1)" \
             >/dev/null 2>&1; then
            pass "$env  R::$p"
        else
            bad "$env  R::$p  -- not installed"
        fi
    done
}

run_implement()    { py_check implement    scanpy anndata torch sklearn scvi h5py scipy pandas numpy matplotlib; }
run_spider_gpu()   { py_check spider_gpu   torch scanpy anndata
                     r_check  spider_gpu   Seurat SPIDER scLinear scran Matrix reticulate; }
run_tfm()          { py_check tfm          torch tabpfn tabicl sklearn numpy; }
run_tfm_pfn()      { py_check tfm_pfn      torch tabpfn sklearn; }

ALL=(implement spider_gpu tfm tfm_pfn)
targets=("$@"); [ ${#targets[@]} -eq 0 ] && targets=("${ALL[@]}")

for e in "${targets[@]}"; do
    echo "== $e"
    if declare -f "run_$e" >/dev/null; then "run_$e"; else bad "$e: no check defined"; fi
done

echo
if [ $fail -eq 0 ]; then echo "ALL ENVIRONMENTS OK"; else echo "SOME CHECKS FAILED"; fi
exit $fail
