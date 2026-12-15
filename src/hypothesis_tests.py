"""Client-level hypothesis tests for Vanguard's A/B experiment.

Run the companion notebook from the project root or from notebooks/.
Only pandas and Python's standard library are required here.
"""

from __future__ import annotations

from math import erfc, sqrt
from pathlib import Path
from statistics import NormalDist

import pandas as pd


REQUIRED_COLUMNS = {"client_id", "visit_id", "variation", "process_step"}
GROUPS = ("Control", "Test")


def load_events(path: str | Path) -> pd.DataFrame:
    """Read only the fields needed for independent client-level outcomes."""
    events = pd.read_csv(
        path,
        usecols=list(REQUIRED_COLUMNS),
        dtype={"client_id": "string", "visit_id": "string", "variation": "string"},
    )
    return events


def client_outcomes(events: pd.DataFrame) -> pd.DataFrame:
    """Return one binary observation per client who reached start.

    A client is completed if at least one of their visits contains both
    'start' and 'confirm'. A confirm in a different visit does not count.
    Use (client_id, visit_id) because visit_id alone is not unique.
    """
    missing = REQUIRED_COLUMNS - set(events.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if events[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Missing values in required event fields")
    unexpected = set(events["variation"].unique()) - set(GROUPS)
    if unexpected:
        raise ValueError(f"Unknown experiment groups: {unexpected}")
    if events.groupby("client_id")["variation"].nunique().gt(1).any():
        raise ValueError("At least one client appears in both experiment groups")

    visits = (
        events.assign(
            has_start=events["process_step"].eq("start"),
            has_confirm=events["process_step"].eq("confirm"),
        )
        .groupby(["client_id", "visit_id"], as_index=False)
        .agg(
            variation=("variation", "first"),
            has_start=("has_start", "max"),
            has_confirm=("has_confirm", "max"),
        )
    )
    visits["completed_in_visit"] = visits["has_start"] & visits["has_confirm"]
    clients = visits.groupby("client_id", as_index=False).agg(
        variation=("variation", "first"),
        has_start=("has_start", "max"),
        completed=("completed_in_visit", "max"),
    )
    clients = clients.loc[clients["has_start"], ["client_id", "variation", "completed"]].copy()
    if not clients["client_id"].is_unique:
        raise AssertionError("Expected one row per client")
    return clients.reset_index(drop=True)


def summarize_clients(clients: pd.DataFrame) -> pd.DataFrame:
    """Counts and proportions by randomized group; no visit-level denominator."""
    summary = clients.groupby("variation")["completed"].agg(
        completed="sum", clients="size"
    ).reindex(GROUPS)
    if summary.isna().any().any() or (summary["clients"] == 0).any():
        raise ValueError("Both Control and Test must contain clients who started")
    summary[["completed", "clients"]] = summary[["completed", "clients"]].astype(int)
    summary["completion_rate"] = summary["completed"] / summary["clients"]
    return summary


def test_difference(summary: pd.DataFrame, margin: float = 0.0, alpha: float = 0.05) -> dict:
    """One-sided H0: p_Test - p_Control <= margin; H1: difference > margin.

    For margin=0, use the pooled two-proportion z test under equality.
    For a positive margin, use the large-sample unpooled Wald z test.
    Report a two-sided Wald confidence interval for the observed difference.
    """
    if not (0 < alpha < 0.5 and 0 <= margin < 1):
        raise ValueError("alpha must be between 0 and 0.5; margin between 0 and 1")
    n_c, n_t = (int(summary.loc[g, "clients"]) for g in GROUPS)
    x_c, x_t = (int(summary.loc[g, "completed"]) for g in GROUPS)
    p_c, p_t = x_c / n_c, x_t / n_t
    difference = p_t - p_c
    se_observed = sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    if margin == 0:
        pooled = (x_c + x_t) / (n_c + n_t)
        se_test = sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
        method = "Pooled two-proportion z test"
    else:
        se_test = se_observed
        method = "Large-sample unpooled Wald z test with superiority margin"
    if se_test == 0 or se_observed == 0:
        raise ValueError("A zero standard error prevents a z test")
    z = (difference - margin) / se_test
    p_value = 0.5 * erfc(z / sqrt(2))  # Stable upper-tail probability.
    z_two_sided = NormalDist().inv_cdf(1 - alpha / 2)
    z_one_sided = NormalDist().inv_cdf(1 - alpha)
    return {
        "method": method,
        "alpha": alpha,
        "margin": margin,
        "control_rate": p_c,
        "test_rate": p_t,
        "difference": difference,
        "z_statistic": z,
        "p_value_one_sided": p_value,
        "ci_two_sided": (
            difference - z_two_sided * se_observed,
            difference + z_two_sided * se_observed,
        ),
        "lower_bound_one_sided": difference - z_one_sided * se_observed,
        "reject_null": p_value < alpha,
    }
