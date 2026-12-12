from pathlib import Path
import pandas as pd

COUNTRIES = ["AF", "CM", "ET", "GT", "HT", "KE", "MZ", "NG", "SO", "ZW"]


def build_labels(truth_path: str | Path, countries: list[str] | None = COUNTRIES) -> pd.DataFrame:
    df = pd.read_csv(truth_path)
    df = df[df["fnid_current"].notna()].copy()
    df["fnid"] = df["fnid_current"].astype(str).str.strip()
    df["country_code"] = df["country_code"].astype(str).str.strip()
    df["target_month"] = df["target_month"].astype(str).str.strip().str.slice(0, 7)
    df["phase"] = pd.to_numeric(df["phase"], errors="coerce").astype("Int64")

    out = df.dropna(subset=["phase"]).copy()
    out["phase"] = out["phase"].astype(int)
    out = out[out["phase"].between(1, 5)]

    if countries is not None:
        out = out[out["country_code"].isin(countries)]

    out = (
        out[["fnid", "country_code", "target_month", "phase"]]
        .drop_duplicates(subset=["fnid", "target_month"], keep="last")
        .sort_values(["country_code", "target_month", "fnid"])
        .reset_index(drop=True)
    )
    return out


if __name__ == "__main__":
    labels = build_labels("data/task_set/truth_train.csv")
    out_path = Path("data/processed/labels.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(out_path, index=False)
    print(f"Saved {len(labels)} label rows to {out_path}")
    print(labels.head(5).to_string(index=False))
