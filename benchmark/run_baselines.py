from pathlib import Path
import numpy as np
import pandas as pd

from benchmark.labels import COUNTRIES, build_labels
from benchmark.scoring import PHASE_COLS, log_score, phase3_plus_brier_score, ranked_probability_score

VAL_ROUNDS = {"2022-02", "2022-06", "2022-10", "2023-02", "2023-06", "2023-10", "2024-02", "2024-06", "2024-10"}
LEADS = [1, 2, 3, 4]


def _month_to_idx(ym: pd.Series) -> pd.Series:
    parts = ym.str.split("-", expand=True).astype(int)
    return parts[0] * 12 + parts[1]


def _idx_to_month(idx: pd.Series) -> pd.Series:
    year = (idx - 1) // 12
    month = ((idx - 1) % 12) + 1
    return year.astype(str).str.zfill(4) + "-" + month.astype(str).str.zfill(2)


def persistence_probs(last_phase: pd.Series) -> np.ndarray:
    n = len(last_phase)
    valid = last_phase.notna().to_numpy()
    if not np.any(valid):
        return np.full((n, 5), np.nan)

    k = np.clip(np.rint(last_phase.to_numpy(dtype=float)[valid]).astype(int), 1, 5)
    p = np.zeros((len(k), 5), dtype=float)
    idx = np.arange(len(k))
    p[idx, k - 1] = 0.8

    has_prev = (k - 2) >= 0
    p[idx[has_prev], k[has_prev] - 2] += 0.1

    has_next = k < 5
    p[idx[has_next], k[has_next]] += 0.1

    p = p / p.sum(axis=1, keepdims=True)
    out = np.full((n, 5), np.nan)
    out[valid] = p
    return out


def climatology_probs(hist_labels: pd.DataFrame, target_fnids: pd.Series) -> np.ndarray:
    counts = (
        hist_labels.groupby(["fnid", "phase"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=[1, 2, 3, 4, 5], fill_value=0)
    )
    global_dist = counts.sum(axis=0).to_numpy(dtype=float)
    global_dist = global_dist / global_dist.sum() if global_dist.sum() > 0 else np.full(5, 0.2)

    row_sums = counts.sum(axis=1).to_numpy(dtype=float)[:, None]
    area_dist = np.where(row_sums > 0, counts.to_numpy(dtype=float) / np.maximum(row_sums, 1.0), global_dist)
    clim_map = pd.DataFrame(area_dist, index=counts.index, columns=PHASE_COLS)

    matched = clim_map.reindex(target_fnids)
    missing_rows = matched.isna().any(axis=1).to_numpy()
    arr = matched.to_numpy(dtype=float).copy()
    arr[missing_rows] = global_dist
    return arr


def _latest_known_phase_per_row(target_df: pd.DataFrame, obs_df: pd.DataFrame) -> pd.Series:
    obs_by_fnid = {
        fnid: (g["m_idx"].to_numpy(dtype=int), g["phase"].to_numpy(dtype=float))
        for fnid, g in obs_df.sort_values(["fnid", "m_idx"]).groupby("fnid", sort=False)
    }
    last_vals = np.full(len(target_df), np.nan, dtype=float)
    fnids = target_df["fnid"].to_numpy()
    f_idxs = target_df["forecast_m_idx"].to_numpy(dtype=int)

    for i, (fnid, f_idx) in enumerate(zip(fnids, f_idxs)):
        entry = obs_by_fnid.get(fnid)
        if entry is None:
            continue
        obs_m, obs_p = entry
        pos = np.searchsorted(obs_m, f_idx, side="right") - 1
        if pos >= 0:
            last_vals[i] = obs_p[pos]
    return pd.Series(last_vals, index=target_df.index)


def evaluate_baselines(labels: pd.DataFrame, cutoff_year: int = 2021) -> pd.DataFrame:
    df = labels[labels["country_code"].isin(COUNTRIES)].copy()
    df["m_idx"] = _month_to_idx(df["target_month"])

    hist = df[df["target_month"].str.slice(0, 4).astype(int) <= cutoff_year].copy()
    val_rounds = df[df["target_month"].isin(VAL_ROUNDS)].copy()

    records: list[pd.DataFrame] = []
    for lead in LEADS:
        base = val_rounds[["fnid", "country_code", "target_month", "m_idx", "phase"]].copy()
        base["lead_months"] = lead
        base["forecast_m_idx"] = base["m_idx"] - lead
        base["forecast_date"] = _idx_to_month(base["forecast_m_idx"])
        base["last_phase"] = _latest_known_phase_per_row(base, df)

        merged = base[base["last_phase"].notna()].copy()
        if merged.empty:
            continue

        y_true = merged["phase"].to_numpy(dtype=int)
        p_pers = persistence_probs(merged["last_phase"])
        p_clim = climatology_probs(hist, merged["fnid"])

        for baseline_name, probs in [("persistence", p_pers), ("climatology", p_clim)]:
            valid_mask = ~np.isnan(probs).any(axis=1)
            sub = merged.loc[valid_mask].copy()
            p_sub = probs[valid_mask]
            y_sub = y_true[valid_mask]

            sub["baseline"] = baseline_name
            sub["rps"] = ranked_probability_score(p_sub, y_sub)
            sub["log_score"] = log_score(p_sub, y_sub, floor=0.001)
            sub["brier_phase3_plus"] = phase3_plus_brier_score(p_sub, y_sub)
            records.append(sub[["baseline", "country_code", "lead_months", "rps", "log_score", "brier_phase3_plus"]])

    scored_rows = pd.concat(records, ignore_index=True)
    summary = (
        scored_rows.groupby(["baseline", "country_code", "lead_months"], as_index=False)
        .agg(
            n=("rps", "size"),
            rps=("rps", "mean"),
            log_score=("log_score", "mean"),
            brier_phase3_plus=("brier_phase3_plus", "mean"),
        )
        .sort_values(["baseline", "lead_months", "country_code"])
        .reset_index(drop=True)
    )
    return summary


if __name__ == "__main__":
    labels_df = build_labels("data/task_set/truth_train.csv")
    labels_out = Path("data/processed/labels.csv")
    labels_out.parent.mkdir(parents=True, exist_ok=True)
    labels_df.to_csv(labels_out, index=False)

    summary_df = evaluate_baselines(labels_df, cutoff_year=2021)
    scores_out = Path("data/processed/baseline_scores.csv")
    summary_df.to_csv(scores_out, index=False)

    print(f"Saved labels -> {labels_out} ({len(labels_df)} rows)")
    print(f"Saved baseline scores -> {scores_out} ({len(summary_df)} rows)")
    print(summary_df.to_string(index=False))
