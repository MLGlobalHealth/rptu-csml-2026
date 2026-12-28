"""
Baselines for our Cameroon forecasts, scored the way Asim's benchmark scores them
(README section 5, steps 3-5).

The test truth (Oct 2025 - Oct 2026) isn't shared, so we "backtest": we pretend to
forecast rounds we already know. For every round from Feb 2021 to Oct 2024, every area
and every lead time (1-4 months), each baseline makes the forecast it could have made
on that forecast date, using only FEWS NET data published before that date. Then we
score it against the phase FEWS NET recorded.

Baselines (the first three are the benchmark's):
  persistence        the latest phase published before the forecast date, as 0.8 on
                     it and 0.1 on each neighbouring phase
  climatology        the area's share of each phase in the rounds published before
                     the forecast date
  fewsnet_ml2        FEWS NET's ML2 projection published before the forecast date
                     whose window contains the target month, converted like persistence
  stale_persistence  our own check: persistence from the same month a year earlier.
                     It mimics the October 2025 target, whose newest phase is October
                     2024 (FEWS NET published nothing from Nov 2024 to Sep 2025).

Scores, lower is better: ranked probability score (RPS, the main one), log score, and
the Brier score for Phase 3 or worse. Skill vs persistence = 1 - score / persistence's
score on the same tasks, so above 0 means better than persistence.

The headline table uses the 2023 and 2024 rounds, the last two years before the
training cutoff: that's where we'll also compare our own models.

Run:  py scripts/baselines.py
Prints the main tables and writes every breakdown to outputs/baseline_scores_CM.csv.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent  # the repo root (this script is in scripts/)
OUTPUTS = ROOT / "outputs"  # the CSVs our scripts write
PHASES = [1, 2, 3, 4, 5]
P_COLS = ["p1", "p2", "p3", "p4", "p5"]
LEADS = [1, 2, 3, 4]
FIRST_TARGET = pd.Period("2021-02", "M")  # earlier rounds only serve as history
HEADLINE_YEARS = [2023, 2024]
FLOOR = 0.001                             # the benchmark floors probabilities at 0.001
METRICS = ["rps", "log", "brier3"]


def load_truth(path):
    """FEWS NET's current-situation phases: one row per area and round."""
    t = pd.read_csv(path, parse_dates=["reporting_date"])
    t["month"] = pd.to_datetime(t["target_month"]).dt.to_period("M")
    t["fnid"] = t["fnid_current"]  # today's code for the area (in Cameroon always the same)
    return t[["fnid", "month", "phase", "reporting_date"]]


def load_ml2(path):
    """FEWS NET's ML2 (medium-term) projections, with their windows as months."""
    f = pd.read_csv(path, parse_dates=["reporting_date", "projection_start", "projection_end"])
    f = f[(f["scenario"] == "ML2") & f["phase"].notna()]
    f = f.assign(start=f["projection_start"].dt.to_period("M"),
                 end=f["projection_end"].dt.to_period("M"))
    return f[["fnid", "reporting_date", "start", "end", "phase"]]


def make_backtest_tasks(truth, first_target=FIRST_TARGET):
    """Tasks shaped like tasks.csv, but for past rounds: every area and round from
    first_target on, at leads 1-4, plus the phase FEWS NET recorded (observed)."""
    rounds = truth[truth["month"] >= first_target]
    parts = [pd.DataFrame({"forecast_date": (rounds["month"] - lead).dt.start_time,
                           "fnid": rounds["fnid"],
                           "target_month": rounds["month"],
                           "lead_months": lead,
                           "observed": rounds["phase"]})
             for lead in LEADS]
    tasks = pd.concat(parts, ignore_index=True)
    tasks.index.name = "task"
    return tasks


def published_rounds(tasks, truth):
    """Every (task, past round) pair where the round was published before the task's
    forecast date. A round's reporting_date is the 1st of its month, so October 2024,
    for example, can be used from 1 November 2024 on."""
    pairs = tasks.reset_index()[["task", "fnid", "forecast_date"]].merge(truth, on="fnid")
    return pairs[pairs["reporting_date"] < pairs["forecast_date"]]


def latest_phase(tasks, history):
    """For each task: the latest published phase and the month it describes."""
    last = (history.sort_values("month")
                   .drop_duplicates("task", keep="last")
                   .set_index("task"))
    return last["phase"].reindex(tasks.index), last["month"].reindex(tasks.index)


def around(phase):
    """Persistence-style probabilities: 0.8 on the phase, 0.1 on each neighbouring phase.
    Phases 1 and 5 have only one neighbour. The README doesn't say where the spare 0.1
    goes, so we rescale to sum to 1 (0.89 and 0.11). A missing phase gives a NaN row."""
    out = pd.DataFrame(np.nan, index=phase.index, columns=P_COLS)
    known = phase.notna()
    k = phase[known].astype(int).to_numpy() - 1  # the phase's column, counting from 0
    rows = np.arange(len(k))
    p = np.zeros((len(k), 5))
    p[rows, k] = 0.8
    for step in (-1, 1):
        nb = k + step
        inside = (nb >= 0) & (nb <= 4)
        p[rows[inside], nb[inside]] = 0.1
    out.loc[known] = p / p.sum(axis=1, keepdims=True)
    return out


def climatology(tasks, history):
    """Each area's share of each phase over the rounds published before the forecast date."""
    shares = pd.crosstab(history["task"], history["phase"], normalize="index")
    shares = shares.reindex(columns=PHASES, fill_value=0.0).reindex(tasks.index)
    shares.columns = P_COLS
    return shares


def stale_persistence(tasks, truth):
    """Persistence from the round 12 months before the target month (same season)."""
    year_before = truth.assign(target_month=truth["month"] + 12)
    m = tasks.reset_index().merge(year_before[["fnid", "target_month", "phase"]],
                                  on=["fnid", "target_month"], how="left")
    return around(m.set_index("task")["phase"].reindex(tasks.index))


def fewsnet_ml2(tasks, ml2):
    """The latest ML2 projection published before the forecast date whose window
    contains the target month, converted like persistence. NaN where there is none."""
    pairs = (tasks.reset_index()[["task", "fnid", "forecast_date", "target_month"]]
                  .merge(ml2, on="fnid"))
    pairs = pairs[(pairs["reporting_date"] < pairs["forecast_date"])
                  & (pairs["start"] <= pairs["target_month"])
                  & (pairs["target_month"] <= pairs["end"])]
    latest = (pairs.sort_values("reporting_date")
                   .drop_duplicates("task", keep="last")
                   .set_index("task"))
    return around(latest["phase"].reindex(tasks.index))


def score_rows(p, observed):
    """RPS, log score and Brier score for Phase 3+ for each row of probabilities p (n x 5).
    Probabilities are floored at 0.001 and rescaled to sum to 1, as in the benchmark.
    RPS here is the plain sum over the phases (0 best, 4 worst). Some papers divide it
    by 4, which doesn't change skill."""
    p = np.maximum(np.asarray(p, dtype=float), FLOOR)
    p = p / p.sum(axis=1, keepdims=True)
    obs = np.asarray(observed, dtype=int)
    rows = np.arange(len(obs))
    o = np.zeros_like(p)
    o[rows, obs - 1] = 1.0
    rps = ((np.cumsum(p, axis=1) - np.cumsum(o, axis=1)) ** 2).sum(axis=1)
    log = -np.log(p[rows, obs - 1])
    brier3 = (p[:, 2:].sum(axis=1) - (obs >= 3)) ** 2
    return pd.DataFrame({"rps": rps, "log": log, "brier3": brier3})


def summarise(per_task, by):
    """Mean scores, coverage and skill vs persistence per group and baseline."""
    g = per_task.groupby([by, "baseline"], observed=True)
    out = g[METRICS + ["pers_" + m for m in METRICS]].mean()
    out["n"] = g.size()
    tasks_in_group = out["n"].xs("persistence", level="baseline")  # persistence covers all
    out["coverage"] = out["n"] / tasks_in_group.reindex(out.index.get_level_values(by)).to_numpy()
    for m in METRICS:
        out["skill_" + m] = 1 - out[m] / out["pers_" + m]
    out = out.reset_index().rename(columns={by: "group"})
    return out[["group", "baseline", "n", "coverage"] + METRICS + ["skill_" + m for m in METRICS]]


def main():
    parser = argparse.ArgumentParser(description="Score the benchmark baselines on past Cameroon rounds.")
    parser.add_argument("--truth", default=ROOT / "ASIM_DATA" / "truth_train_CM.csv")
    parser.add_argument("--ml2", default=ROOT / "ASIM_DATA" / "fewsnet_projections_CM.csv")
    parser.add_argument("--out", default=OUTPUTS / "baseline_scores_CM.csv")
    args = parser.parse_args()

    truth = load_truth(args.truth)
    tasks = make_backtest_tasks(truth)
    history = published_rounds(tasks, truth)
    last_phase, _ = latest_phase(tasks, history)

    forecasts = {
        "persistence": around(last_phase),
        "climatology": climatology(tasks, history),
        "fewsnet_ml2": fewsnet_ml2(tasks, load_ml2(args.ml2)),
        "stale_persistence": stale_persistence(tasks, truth),
    }
    names = list(forecasts)

    # What each task is, for the breakdowns. "changed" means the phase FEWS NET recorded
    # differs from the latest phase known at the forecast date: the cases early warning
    # is for, which the benchmark reports separately.
    period = f"{HEADLINE_YEARS[0]}-{HEADLINE_YEARS[-1] % 100}"
    info = pd.DataFrame({"overall": period,
                         "year": tasks["target_month"].dt.year,
                         "round": tasks["target_month"].astype(str),
                         "lead": tasks["lead_months"],
                         "change": np.where(tasks["observed"] == last_phase, "same", "changed")},
                        index=tasks.index)

    per_task = []
    for name, p in forecasts.items():
        has = p.notna().all(axis=1)
        s = score_rows(p[has], tasks.loc[has, "observed"])
        s.index = p.index[has]
        per_task.append(s.assign(baseline=name))
    per_task = pd.concat(per_task)
    per_task["baseline"] = pd.Categorical(per_task["baseline"], categories=names)
    pers = per_task.loc[per_task["baseline"] == "persistence", METRICS].add_prefix("pers_")
    per_task = per_task.join(pers).join(info)

    headline = per_task[per_task["year"].isin(HEADLINE_YEARS)]
    first, last = FIRST_TARGET.year, HEADLINE_YEARS[-1]
    tables = [summarise(headline, by).assign(breakdown=by, period=period)
              for by in ["overall", "lead", "change", "round"]]
    tables.append(summarise(per_task, "year").assign(breakdown="year", period=f"{first}-{last % 100}"))
    scores = pd.concat(tables, ignore_index=True)
    scores = scores[["period", "breakdown"] + [c for c in scores.columns if c not in ("period", "breakdown")]]
    scores.to_csv(args.out, index=False, float_format="%.4f")

    def pivot(by, value="rps"):
        t = scores[scores["breakdown"] == by]
        return t.pivot(index="group", columns="baseline", values=value).reindex(columns=names)

    def show(table):
        print(table.to_string(float_format="%.3f", na_rep="-"))

    n_head = int((headline["baseline"] == "persistence").sum())
    overall = scores[scores["breakdown"] == "overall"].set_index("baseline")
    print(f"Backtest on the {period} rounds: {n_head} tasks (6 rounds x 96 areas x 4 leads)")
    print("Lower scores are better; skill above 0 beats persistence on the same tasks.\n")
    show(overall[["n", "coverage", "rps", "skill_rps", "log", "skill_log", "brier3", "skill_brier3"]])

    print(f"\nRPS by lead time ({period}):")
    show(pivot("lead"))

    print(f"\nRPS where the phase changed vs stayed the same ({period}).")
    print("fewsnet_ml2 has no lead-4 forecasts, so it is scored on fewer of these tasks.")
    by_change = pivot("change")
    by_change.insert(0, "tasks", pivot("change", "n")["persistence"].astype(int))
    show(by_change)

    print(f"\nBy year ({first}-{last}): share of tasks whose phase changed, persistence's RPS,")
    print("and each other baseline's RPS skill vs persistence on the same tasks:")
    by_year = pivot("year", "skill_rps").drop(columns="persistence")
    by_year.insert(0, "persistence_rps", pivot("year")["persistence"])
    changed = per_task[per_task["baseline"] == "persistence"].groupby("year")["change"]
    by_year.insert(0, "changed", changed.apply(lambda c: (c == "changed").mean()))
    show(by_year)
    print(f"\nWrote {len(scores)} rows (also by round) to {Path(args.out).name}")


if __name__ == "__main__":
    main()
