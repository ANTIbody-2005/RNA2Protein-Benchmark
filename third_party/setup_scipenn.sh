#!/usr/bin/env bash
# Fetch the upstream sciPENN source (MIT, github.com/jlakkis/sciPENN) at the commit the benchmark
# was run with. sciPENN is imported from source rather than pip-installed: the PyPI package pins
# numba<=0.50, which conflicts with the `implement` environment.
#
#   bash third_party/setup_scipenn.sh
#   export SCIPENN_SRC="$(pwd)/third_party/sciPENN/src"
set -euo pipefail
COMMIT=34afb2008a076e13c40965a76d3dd31d0c331652   # upstream HEAD, 2021-09-02
DEST="$(cd "$(dirname "$0")" && pwd)/sciPENN"
if [ ! -d "$DEST/.git" ]; then
  git clone https://github.com/jlakkis/sciPENN.git "$DEST"
fi
git -C "$DEST" checkout -q "$COMMIT"
echo "sciPENN at $(git -C "$DEST" rev-parse --short HEAD) -> export SCIPENN_SRC=$DEST/src"
