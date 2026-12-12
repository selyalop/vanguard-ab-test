"""KPIs of the A/B test: completion rate (more KPIs share the same visit table)."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from src.eda import GROUP_COLORS

STEP_ORDER = {"start": 0, "step_1": 1, "step_2": 2, "step_3": 3, "confirm": 4}
# Hay visit_id compartidos por varios clientes: una visita es la pareja cliente + visita
VISIT_KEY = ["client_id", "visit_id"]


def load_events(path: str | Path) -> pd.DataFrame:
    """Events of the clients in the experiment, sorted inside each visit."""
    events = pd.read_csv(
        path,
        usecols=["client_id", "visit_id", "process_step", "date_time", "variation"],
        dtype={"client_id": "string", "visit_id": "string"},
        parse_dates=["date_time"],
    )
    events["step_num"] = events["process_step"].map(STEP_ORDER)
    if events["step_num"].isna().any():
        raise ValueError("Unknown process_step values")

    # En empates de segundo se ordena por número de paso
    return events.sort_values([*VISIT_KEY, "date_time", "step_num"]).reset_index(drop=True)


def build_visits(events: pd.DataFrame) -> pd.DataFrame:
    """One row per visit: group, whether it starts and whether it reaches confirm."""
    flags = events.assign(
        has_start=events["process_step"].eq("start"),
        has_confirm=events["process_step"].eq("confirm"),
    )
    # max() deja un solo confirm por visita aunque haya varios
    return flags.groupby(VISIT_KEY, as_index=False).agg(
        variation=("variation", "first"),
        first_event=("date_time", "min"),
        has_start=("has_start", "max"),
        has_confirm=("has_confirm", "max"),
    )


def completion_rate(visits: pd.DataFrame) -> pd.DataFrame:
    """Visits with start that reach confirm, by group (main definition)."""
    rows = {}
    for group in GROUP_COLORS:
        data = visits[visits["variation"] == group]
        started = data[data["has_start"]]
        rows[group] = {
            "visitas": len(data),
            "sin start (excluidas)": int((~data["has_start"]).sum()),
            "de ellas con confirm": int((~data["has_start"] & data["has_confirm"]).sum()),
            "visitas con start": len(started),
            "completadas": int(started["has_confirm"].sum()),
            "completion rate %": round(started["has_confirm"].mean() * 100, 2),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def completion_rate_by_client(visits: pd.DataFrame) -> pd.DataFrame:
    """Same KPI with the client as unit (the randomisation was by client).

    "misma visita": some visit has both start and confirm.
    "cualquier visita": the client has a start and a confirm, maybe in different visits.
    """
    flags = visits.assign(both=visits["has_start"] & visits["has_confirm"])
    clients = flags.groupby("client_id").agg(
        variation=("variation", "first"),
        has_start=("has_start", "max"),
        has_confirm=("has_confirm", "max"),
        both=("both", "max"),
    )
    started = clients[clients["has_start"].astype(bool)]
    by_group = started.groupby("variation")
    return pd.DataFrame({
        "clientes con start": by_group.size(),
        "misma visita %": (by_group["both"].mean().astype(float) * 100).round(2),
        "cualquier visita %": (by_group["has_confirm"].mean().astype(float) * 100).round(2),
    })


def plot_completion_rate(visits: pd.DataFrame) -> plt.Figure:
    """Comparative bar chart of the completion rate, by visit and by client."""
    by_visit = completion_rate(visits)["completion rate %"]
    by_client = completion_rate_by_client(visits)["misma visita %"]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    for ax, (title, values) in zip(axes, [("Por visita", by_visit), ("Por cliente", by_client)]):
        groups = list(GROUP_COLORS)
        bars = ax.bar(groups, [values[g] for g in groups], color=list(GROUP_COLORS.values()), width=0.6)
        ax.bar_label(bars, fmt="%.1f %%", padding=3)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylim(0, 100)
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Completion rate: Control vs Test")
    return fig


def orphan_confirms(visits: pd.DataFrame) -> pd.DataFrame:
    """Where the visits with confirm but without start come from, by group."""
    ordered = visits.sort_values(["client_id", "first_event"]).copy()
    ordered["has_start"] = ordered["has_start"].astype(bool)
    ordered["completed"] = ordered["has_start"] & ordered["has_confirm"].astype(bool)

    # Visitas completadas y con start que el mismo cliente tuvo antes de esta
    by_client = ordered.groupby("client_id")
    completed_before = by_client["completed"].cumsum() - ordered["completed"]
    started_before = by_client["has_start"].cumsum() - ordered["has_start"]

    orphan = ordered["has_confirm"].astype(bool) & ~ordered["has_start"]
    reason = pd.Series("sin ningún start anterior", index=ordered.index, name="origen")
    reason[started_before > 0] = "start anterior sin completar"
    reason[completed_before > 0] = "ya había completado antes"
    return pd.crosstab(reason[orphan], ordered.loc[orphan, "variation"], margins=True, margins_name="Total")


def funnel(events: pd.DataFrame) -> pd.DataFrame:
    """Visits with start that reach each step, by group.

    A visit reaches a step if its furthest step is that one or a later one.
    """
    visits = events.groupby(VISIT_KEY).agg(
        variation=("variation", "first"),
        first_step=("step_num", "min"),
        last_step=("step_num", "max"),
    )
    started = visits[visits["first_step"] == STEP_ORDER["start"]]

    columns = {}
    for group in GROUP_COLORS:
        furthest = started.loc[started["variation"] == group, "last_step"]
        reached = pd.Series({step: int((furthest >= num).sum()) for step, num in STEP_ORDER.items()})
        columns[(group, "visitas")] = reached
        columns[(group, "% sobre start")] = (reached / reached["start"] * 100).round(2)
    return pd.DataFrame(columns)


def abandonment(events: pd.DataFrame) -> pd.DataFrame:
    """Visits lost between each pair of steps, by group.

    "% del paso": share of the visits that reached the first step and not the next one.
    "puntos": share of all the visits with start that are lost there.
    """
    table = funnel(events)
    steps = list(STEP_ORDER)
    pairs = [f"{a} → {b}" for a, b in zip(steps, steps[1:])]

    columns = {}
    for group in GROUP_COLORS:
        reached = table[(group, "visitas")].to_numpy()
        lost = reached[:-1] - reached[1:]
        columns[(group, "visitas perdidas")] = lost
        columns[(group, "% del paso")] = (lost / reached[:-1] * 100).round(2)
        columns[(group, "puntos")] = (lost / reached[0] * 100).round(2)
    return pd.DataFrame(columns, index=pairs)


def plot_funnel(events: pd.DataFrame) -> plt.Figure:
    """Funnel of Control and Test, and abandonment between steps."""
    reached = funnel(events)
    lost = abandonment(events)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    panels = [
        (axes[0], reached, "% sobre start", "Embudo: visitas que llegan a cada paso"),
        (axes[1], lost, "% del paso", "Abandono entre pasos (% de las que llegan al anterior)"),
    ]
    for ax, table, column, title in panels:
        positions = range(len(table))
        for offset, (group, color) in zip([-0.2, 0.2], GROUP_COLORS.items()):
            bars = ax.barh([p + offset for p in positions], table[(group, column)], height=0.37, color=color, label=group)
            ax.bar_label(bars, fmt="%.1f %%", padding=3, fontsize=9)
        ax.set_yticks(list(positions), table.index)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=11)
        ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.margins(x=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="lower right")
    return fig


def mark_backsteps(events: pd.DataFrame) -> pd.DataFrame:
    """Events of the visits with start, flagging every move to an earlier step.

    "from_step" is the step the visit was in before the event.
    """
    has_start = events["process_step"].eq("start").groupby([events[c] for c in VISIT_KEY]).transform("max")
    marked = events[has_start.astype(bool)].copy()
    visit = marked.groupby(VISIT_KEY)
    marked["from_step"] = visit["process_step"].shift()
    marked["is_backstep"] = marked["step_num"] < visit["step_num"].shift()
    return marked


def error_rate(events: pd.DataFrame) -> pd.DataFrame:
    """Share of visits (and of clients) with at least one backstep, by group."""
    marked = mark_backsteps(events)
    visits = marked.groupby(VISIT_KEY).agg(variation=("variation", "first"), error=("is_backstep", "max"))
    visits["error"] = visits["error"].astype(bool)
    clients = visits.groupby(level="client_id").agg(variation=("variation", "first"), error=("error", "max"))

    rows = {}
    for group in GROUP_COLORS:
        of_visits = visits.loc[visits["variation"] == group, "error"]
        of_clients = clients.loc[clients["variation"] == group, "error"].astype(bool)
        rows[group] = {
            "visitas con start": len(of_visits),
            "con retroceso": int(of_visits.sum()),
            "error rate %": round(of_visits.mean() * 100, 2),
            "error rate por cliente %": round(of_clients.mean() * 100, 2),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def backsteps_by_step(events: pd.DataFrame) -> pd.DataFrame:
    """Where the backsteps start: count, and share of the visits that were in that step."""
    marked = mark_backsteps(events)
    steps = list(STEP_ORDER)[1:]

    columns = {}
    for group in GROUP_COLORS:
        data = marked[marked["variation"] == group]
        backs = data[data["is_backstep"]]
        visits_in_step = data.drop_duplicates([*VISIT_KEY, "process_step"])["process_step"].value_counts()
        visits_going_back = backs.drop_duplicates([*VISIT_KEY, "from_step"])["from_step"].value_counts()
        columns[(group, "retrocesos")] = backs["from_step"].value_counts().reindex(steps, fill_value=0)
        columns[(group, "% visitas del paso")] = (visits_going_back / visits_in_step * 100).reindex(steps).round(2)
    return pd.DataFrame(columns, index=steps)


def plot_error_rate(events: pd.DataFrame) -> plt.Figure:
    """Error rate of Control and Test, overall and by the step where the visit goes back."""
    overall = error_rate(events)["error rate %"]
    by_step = backsteps_by_step(events)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained", width_ratios=[1, 2])

    groups = list(GROUP_COLORS)
    bars = axes[0].bar(groups, overall[groups], color=list(GROUP_COLORS.values()), width=0.6)
    axes[0].bar_label(bars, fmt="%.1f %%", padding=3)
    axes[0].set_title("Visitas con algún retroceso", loc="left", fontsize=11)

    positions = range(len(by_step))
    for offset, (group, color) in zip([-0.2, 0.2], GROUP_COLORS.items()):
        bars = axes[1].bar([p + offset for p in positions], by_step[(group, "% visitas del paso")], width=0.37, color=color, label=group)
        axes[1].bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    axes[1].set_xticks(list(positions), [f"desde {step}" for step in by_step.index])
    axes[1].set_title("% de las visitas de cada paso que retroceden desde él", loc="left", fontsize=11)
    axes[1].legend(frameon=False)

    for ax in axes:
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.margins(y=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    return fig


# 30 minutos sin actividad es el corte habitual para dar una sesión web por abandonada
TIMEOUT_SECONDS = 30 * 60


def step_times(events: pd.DataFrame, timeout: float = TIMEOUT_SECONDS) -> pd.DataFrame:
    """Seconds from each step to the next event of the same visit (visits with start).

    The last event of a visit has no time, confirm is not measured and
    intervals longer than the timeout are dropped as abandoned sessions.
    """
    marked = mark_backsteps(events)
    next_time = marked.groupby(VISIT_KEY)["date_time"].shift(-1)
    marked["seconds"] = (next_time - marked["date_time"]).dt.total_seconds()
    keep = marked["seconds"].notna() & marked["process_step"].ne("confirm") & marked["seconds"].le(timeout)
    return marked.loc[keep, [*VISIT_KEY, "variation", "process_step", "seconds"]]


def outliers(events: pd.DataFrame) -> pd.DataFrame:
    """Intervals dropped by the timeout, by group."""
    every = step_times(events, timeout=float("inf"))
    dropped = every["seconds"].gt(TIMEOUT_SECONDS).groupby(every["variation"]).agg(["size", "sum", "mean"])
    dropped["mean"] = (dropped["mean"] * 100).round(2)
    return dropped.rename(columns={"size": "intervalos", "sum": "excluidos", "mean": "% excluido"})


def time_by_step(events: pd.DataFrame, timeout: float = TIMEOUT_SECONDS) -> pd.DataFrame:
    """Median seconds by step and group."""
    times = step_times(events, timeout)
    table = times.groupby(["process_step", "variation"])["seconds"].median().unstack()
    return table.reindex(list(STEP_ORDER)[:-1])[list(GROUP_COLORS)]


def plot_step_times(events: pd.DataFrame) -> plt.Figure:
    """Boxplot of the time per step, Control vs Test (without the extreme points)."""
    times = step_times(events)
    steps = list(STEP_ORDER)[:-1]
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for offset, (group, color) in zip([-0.2, 0.2], GROUP_COLORS.items()):
        data = times[times["variation"] == group]
        boxes = ax.boxplot(
            [data.loc[data["process_step"] == step, "seconds"] for step in steps],
            positions=[p + offset for p in range(len(steps))], widths=0.34,
            patch_artist=True, showfliers=False, medianprops={"color": "black", "linewidth": 1.5},
        )
        for box in boxes["boxes"]:
            box.set_facecolor(color)
        boxes["boxes"][0].set_label(group)
    ax.set_xticks(range(len(steps)), steps)
    ax.set_ylabel("segundos hasta el siguiente evento")
    ax.set_title("Tiempo por paso (sin puntos extremos)", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    return fig
