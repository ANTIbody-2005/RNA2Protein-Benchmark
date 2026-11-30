#!/usr/bin/env python
"""Re-export the dataset helpers from ../Unseen_cells so both benchmarks load data identically.

Kept as a one-line indirection rather than a sys.path hack at every call site: ../Unseen_cells
also contains a `models` module, and putting that directory first on sys.path shadows this
package's own `models.py`.
"""
import os
import sys

_UC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Unseen_cells")
if _UC not in sys.path:
    sys.path.append(_UC)

from common import (  # noqa: E402,F401
    DATASETS, clr, load_dataset, load_lognorm_column, pearson, rmse, score_per_protein,
)
