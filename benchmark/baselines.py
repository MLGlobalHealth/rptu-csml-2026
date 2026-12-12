import numpy as np
import pandas as pd

PHASE_COLS = ["p1", "p2", "p3", "p4", "p5"]


def persistence_probs_from_phase(last_phase: int | float) -> np.ndarray:
    if pd.isna(last_phase):
        return np.full(5, np.nan)
    k = int(round(float(last_phase)))
    k = max(1, min(5, k))
    weights = np.zeros(5, dtype=float)
    weights[k - 1] = 0.8
    if k - 2 >= 0:
        weights[k - 2] += 0.1
    if k < 5:
        weights[k] += 0.1
    return weights / weights.sum()


def fit_climatology(train_labels: pd.DataFrame, cutoff_year: int = 2021) -> tuple[pd.DataFrame, np.ndarray]:
    years = pd.to_numeric(train_labels["target_month"].str.slice(0, 4), errors="coerce")
    hist = train_labels[years <= cutoff_year].copy()

    counts = (
        hist.groupby(["fnid", "phase"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=[1, 2, 3, 4, 5], fill_value=0)
    )
    global_share = counts.sum(axis=0).to_numpy(dtype=float)
    global_share = global_share / global_share.sum() if global_share.sum() > 0 else np.full(5, 0.2)

    row_sums = counts.sum(axis=1).to_numpy(dtype=float)[:, None]
    probs = np.where(row_sums > 0, counts.to_numpy(dtype=float) / np.maximum(row_sums, 1.0), global_share)
    clim_df = pd.DataFrame(probs, index=counts.index, columns=PHASE_COLS)
    return clim_df, global_share
