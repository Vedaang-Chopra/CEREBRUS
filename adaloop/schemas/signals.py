"""Pass states and outcomes of the items of one grid folder, at one keep fraction."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

SCALARS = ["top1_prob", "entropy", "kl_prev", "delta_norm", "vis_attn_mass"]


@dataclass
class LoopData:
    """All tables and arrays share one item order; N items, P passes (R = 1..P), d hidden size."""

    items: pd.DataFrame    # (N,) rows: benchmark, item_id, split
    correct: pd.DataFrame  # (N, P) bool, columns R, index (benchmark, item_id)
    pred: pd.DataFrame     # (N, P) answers, same index and columns
    h: np.ndarray          # (N, P, d) float32, last-token state after pass R of the R-pass run
    scalars: np.ndarray    # (N, P, len(SCALARS)); delta_norm and kl_prev are NaN at R = 1
    tag: str               # folder name, used in figure names
