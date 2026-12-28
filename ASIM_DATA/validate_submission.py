import sys
import pandas as pd

COLS = ["forecast_date", "fnid", "target_month", "p1", "p2", "p3", "p4", "p5"]
P = COLS[3:]
KEY = ["forecast_date", "fnid", "target_month"]

def validate(sub_path, tasks_path):
    errors, warnings = [], []
    sub = pd.read_csv(sub_path, dtype={"fnid": str, "forecast_date": str, "target_month": str})
    tasks = pd.read_csv(tasks_path, dtype={"fnid": str, "forecast_date": str, "target_month": str})
    if list(sub.columns) != COLS:
        errors.append(f"columns must be exactly {COLS}, found {list(sub.columns)}")
        return errors, warnings
    probs = sub[P].apply(pd.to_numeric, errors="coerce")
    if probs.isna().any().any():
        errors.append(f"{int(probs.isna().any(axis=1).sum())} rows have missing or non-numeric probabilities")
    if ((probs < 0) | (probs > 1)).any().any():
        errors.append(f"{int(((probs < 0) | (probs > 1)).any(axis=1).sum())} rows have probabilities outside 0-1")
    bad_sum = (probs.sum(axis=1) - 1).abs() > 0.001
    if bad_sum.any():
        errors.append(f"{int(bad_sum.sum())} rows do not sum to 1 (first: row {int(bad_sum.idxmax()) + 2})")
    dup = sub.duplicated(KEY)
    if dup.any():
        errors.append(f"{int(dup.sum())} duplicate rows (same forecast_date, fnid, target_month)")
    merged = sub[KEY].merge(tasks[KEY], how="outer", indicator=True)
    extra = (merged["_merge"] == "left_only").sum()
    missing = (merged["_merge"] == "right_only").sum()
    if extra:
        errors.append(f"{int(extra)} rows are not in tasks.csv (check date and month formats: YYYY-MM-DD and YYYY-MM)")
    if missing:
        warnings.append(f"{int(missing)} of {len(tasks):,} tasks have no forecast")
    zeros = (probs == 0).any(axis=1).sum()
    if zeros:
        warnings.append(f"{int(zeros)} rows contain a probability of exactly 0 (scored with a 0.001 floor)")
    return errors, warnings

if __name__ == "__main__":
    errs, warns = validate(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "tasks.csv")
    for w in warns:
        print("WARNING:", w)
    for e in errs:
        print("ERROR:", e)
    print("OK: file is valid" if not errs else f"{len(errs)} error(s): please fix and re-check")
    sys.exit(1 if errs else 0)
