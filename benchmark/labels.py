from pathlib import Path
import pandas as pd


def build_labels(truth_path: str | Path, countries: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_csv(truth_path)
    df = df[df["fnid_current"].notna()].copy()
    df["fnid"] = df["fnid_current"].astype(str).str.strip()

    month_col = "target_month" if "target_month" in df.columns else "month"
    phase_col = "phase" if "phase" in df.columns else "ipc_phase"

    out = pd.DataFrame({
        "fnid": df["fnid"],
        "country_code": df["country_code"].astype(str).str.strip(),
        "target_month": df[month_col].astype(str).str.slice(0, 7),
        "phase": pd.to_numeric(df[phase_col], errors="coerce").astype("Int64"),
    }).dropna(subset=["phase"])

    out["phase"] = out["phase"].astype(int)
    if countries is not None:
        out = out[out["country_code"].isin(countries)]

    return out.drop_duplicates(subset=["fnid", "target_month"], keep="last").reset_index(drop=True)
