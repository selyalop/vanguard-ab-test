"""Reproducible A/B assignment cleaning and three-dataset merge.

Example (once Alejandro provides web_clean.csv)::

    python maritza_cleaning.py \
      --experiment df_final_experiment_clients.txt \
      --demo demo_clean.csv \
      --web web_clean.csv \
      --out-dir data/clean

Without --web, the script produces the cleaned roster and demographic merge.
Requires pandas. Input files are never modified.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def _read_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"client_id": "string"})
    df.columns = df.columns.str.strip()
    if "client_id" not in df:
        raise ValueError(f"Missing client_id in {path}")
    df["client_id"] = df["client_id"].astype("string").str.strip()
    bad_id = df["client_id"].isna() | ~df["client_id"].str.fullmatch(r"\d+").fillna(False)
    if bad_id.any():
        raise ValueError(f"{path}: {bad_id.sum()} empty or nonnumeric client_id values")
    return df


def clean_experiment(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Keep Control/Test assignments, with one row per client_id."""
    roster = _read_csv(path)
    if "Variation" in roster and "variation" not in roster:
        roster = roster.rename(columns={"Variation": "variation"})
    if "variation" not in roster:
        raise ValueError("Missing Variation/variation column")
    roster["variation"] = roster["variation"].astype("string").str.strip()
    roster["variation"] = roster["variation"].replace("", pd.NA)
    invalid = roster.loc[roster["variation"].notna() & ~roster["variation"].isin(["Control", "Test"])]
    if not invalid.empty:
        raise ValueError(f"Unknown variation values: {invalid['variation'].value_counts().to_dict()}")

    assigned = roster.dropna(subset=["variation"]).copy()
    conflicts = assigned.groupby("client_id")["variation"].nunique()
    if (conflicts > 1).any():
        raise ValueError(f"{(conflicts > 1).sum()} clients were assigned to both groups")
    duplicates = int(assigned["client_id"].duplicated().sum())
    assigned = assigned.drop_duplicates(subset=["client_id"])[["client_id", "variation"]]
    assert assigned["client_id"].is_unique
    audit = {
        "original_rows": len(roster),
        "rows_without_group": int(roster["variation"].isna().sum()),
        "duplicate_assigned_rows_removed": duplicates,
        "assigned_clients": len(assigned),
        "control_clients": int(assigned["variation"].eq("Control").sum()),
        "test_clients": int(assigned["variation"].eq("Test").sum()),
    }
    return assigned.reset_index(drop=True), audit


def merge_with_demo(experiment: pd.DataFrame, demo_path: str | Path) -> tuple[pd.DataFrame, dict]:
    """One row per assigned client; missing demographic profiles stay null."""
    demo = _read_csv(demo_path)
    if not demo["client_id"].is_unique:
        raise ValueError("The demographic table contains duplicate client_id values")
    if "variation" in demo or "Variation" in demo:
        raise ValueError("The demographic table must not contain a variation column")
    result = experiment.merge(demo, on="client_id", how="left", validate="one_to_one", indicator=True)
    missing = int(result["_merge"].eq("left_only").sum())
    result = result.drop(columns="_merge")
    assert len(result) == len(experiment)
    return result, {"assigned_clients_without_demographics": missing, "clients_in_partial_merge": len(result)}


def merge_with_web(experiment: pd.DataFrame, demo_path: str | Path, web_path: str | Path) -> tuple[pd.DataFrame, dict]:
    """One row per assigned client's web event, retaining missing demographics."""
    web = _read_csv(web_path)
    required = {"visitor_id", "visit_id", "process_step", "date_time"}
    if missing := required - set(web.columns):
        raise ValueError(f"Missing web columns: {sorted(missing)}")
    if "variation" in web or "Variation" in web:
        raise ValueError("The web table must not contain a variation column")
    web_with_group = web.merge(experiment, on="client_id", how="left", validate="many_to_one", indicator=True)
    unassigned_events = int(web_with_group["_merge"].eq("left_only").sum())
    assigned_events = web_with_group.loc[web_with_group["_merge"].eq("both")].drop(columns="_merge")

    demo = _read_csv(demo_path)
    if not demo["client_id"].is_unique:
        raise ValueError("The demographic table contains duplicate client_id values")
    if "variation" in demo or "Variation" in demo:
        raise ValueError("The demographic table must not contain a variation column")
    merged = assigned_events.merge(demo, on="client_id", how="left", validate="many_to_one", indicator=True)
    no_demo_events = int(merged["_merge"].eq("left_only").sum())
    merged = merged.drop(columns="_merge")
    if len(merged) != len(assigned_events):
        raise AssertionError("The merge multiplied or lost assigned web events")
    audit = {
        "original_web_events": len(web),
        "web_events_without_experiment_group": unassigned_events,
        "assigned_events_in_final_merge": len(merged),
        "assigned_clients_with_events": merged["client_id"].nunique(),
        "assigned_events_without_demographics": no_demo_events,
        "assigned_clients_without_demographics_with_events": merged.loc[
            merged["client_id"].isin(set(experiment["client_id"]) - set(demo["client_id"])), "client_id"
        ].nunique(),
    }
    return merged, audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, help="Original df_final_experiment_clients.txt file")
    parser.add_argument("--demo", help="Celia's cleaned demographic CSV")
    parser.add_argument("--web", help="Alejandro's combined and cleaned web CSV")
    parser.add_argument("--out-dir", default="data/clean", help="Output directory")
    args = parser.parse_args()
    if args.web and not args.demo:
        parser.error("--web requires --demo to merge all three datasets")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    experiment, audit = clean_experiment(args.experiment)
    experiment.to_csv(out / "experiment_clean.csv", index=False)
    if args.demo:
        partial, info = merge_with_demo(experiment, args.demo)
        audit.update(info)
        partial.to_csv(out / "experiment_demo_clean.csv", index=False)
    if args.web:
        final, info = merge_with_web(experiment, args.demo, args.web)
        audit.update(info)
        final.to_csv(out / "ab_events_clean.csv", index=False)
    (out / "cleaning_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
