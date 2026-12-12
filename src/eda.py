"""Exploratory analysis of the clients in the experiment (demographics and behaviour)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, PercentFormatter

GROUP_COLORS = {"Control": "#257de0", "Test": "#f47230"}
SINGLE_COLOR = "#257de0"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#257de0", "#efefef", "#dc3c3d"])
AGE_BINS = [0, 29, 39, 49, 59, 69, np.inf]
AGE_LABELS = ["<30", "30-39", "40-49", "50-59", "60-69", "70+"]
TENURE_BINS = [0, 5, 10, 15, 20, 30, np.inf]
TENURE_LABELS = ["0-5", "6-10", "11-15", "16-20", "21-30", "31+"]
GENDERS = ["Female", "Male", "Unknown"]
NUMERIC_COLUMNS = {
    "clnt_age": "Edad",
    "clnt_tenure_yr": "Antigüedad",
    "num_accts": "Cuentas",
    "bal": "Saldo",
    "calls_6_mnth": "Llamadas 6m",
    "logons_6_mnth": "Logons 6m",
}


def load_clients(path: str | Path) -> pd.DataFrame:
    """One row per assigned client with a demographic profile, plus age and tenure bands."""
    clients = pd.read_csv(path, dtype={"client_id": "string"})

    # 1. Quitar los clientes sin ningún dato demográfico
    clients = clients.dropna(subset=["clnt_age", "clnt_tenure_yr", "bal"], how="all").copy()

    # 2. La antigüedad marcada como no válida en la limpieza no se analiza
    clients["tenure_valid_yr"] = clients["clnt_tenure_yr"].where(clients["tenure_is_valid"].astype(bool))

    # 3. Crear los tramos de edad y antigüedad
    clients["age_band"] = pd.cut(clients["clnt_age"], AGE_BINS, labels=AGE_LABELS)
    clients["tenure_band"] = pd.cut(clients["tenure_valid_yr"], TENURE_BINS, labels=TENURE_LABELS)
    return clients


def summarise(clients: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Mean and median of each column, for the whole sample and for each group."""
    groups = {"Total": clients, **{name: clients[clients["variation"] == name] for name in GROUP_COLORS}}
    rows = {("Clientes", ""): {name: len(df) for name, df in groups.items()}}
    for column in columns:
        label = NUMERIC_COLUMNS.get(column, "Antigüedad válida")
        rows[(label, "media")] = {name: df[column].mean() for name, df in groups.items()}
        rows[(label, "mediana")] = {name: df[column].median() for name, df in groups.items()}
    return pd.DataFrame(rows).T.round(2)


def share_by_group(clients: pd.DataFrame, column: str, order: list) -> pd.DataFrame:
    """Percentage of each group's clients in every category of a column."""
    shares = pd.crosstab(clients[column], clients["variation"], normalize="columns") * 100
    return shares.reindex(order).round(1)


def _style(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def _grouped_bars(ax, shares: pd.DataFrame) -> None:
    positions = np.arange(len(shares))
    for offset, group in zip([-0.2, 0.2], GROUP_COLORS):
        ax.bar(positions + offset, shares[group], width=0.37, color=GROUP_COLORS[group], label=group)
    ax.set_xticks(positions, [str(int(v)) if isinstance(v, float) else v for v in shares.index])
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.margins(y=0.22)  # hueco para que la leyenda no tape las barras
    ax.legend(frameon=False)


def plot_demographics(clients: pd.DataFrame) -> plt.Figure:
    """Age, tenure and gender distribution of Control and Test."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    panels = [
        ("age_band", AGE_LABELS, "Edad", "años"),
        ("tenure_band", TENURE_LABELS, "Antigüedad (solo válida)", "años como cliente"),
        ("gendr", GENDERS, "Género", ""),
    ]
    for ax, (column, order, title, xlabel) in zip(axes, panels):
        _grouped_bars(ax, share_by_group(clients, column, order))
        _style(ax, title, xlabel, "% del grupo" if column == "age_band" else "")
    return fig


def plot_activity(clients: pd.DataFrame) -> plt.Figure:
    """Logons, calls and number of accounts for Control and Test."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    panels = [
        ("logons_6_mnth", "Logons en 6 meses"),
        ("calls_6_mnth", "Llamadas en 6 meses"),
        ("num_accts", "Número de cuentas"),
    ]
    for ax, (column, title) in zip(axes, panels):
        order = sorted(clients[column].dropna().unique())
        _grouped_bars(ax, share_by_group(clients, column, order))
        _style(ax, title, "", "% del grupo" if column == "logons_6_mnth" else "")
    return fig


def plot_balance(clients: pd.DataFrame) -> plt.Figure:
    """Balance distribution (log scale, because a few clients have very large balances)."""
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    bins = np.logspace(np.log10(clients["bal"].min()), np.log10(clients["bal"].max()), 50)
    for group, color in GROUP_COLORS.items():
        values = clients.loc[clients["variation"] == group, "bal"].dropna()
        weights = np.full(len(values), 100 / len(values))
        ax.hist(values, bins=bins, weights=weights, histtype="step", linewidth=2, color=color, label=group)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:g} M" if v >= 1e6 else f"{v / 1e3:g} k"))
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.margins(y=0.22)  # hueco para que la leyenda no tape las barras
    ax.legend(frameon=False)
    _style(ax, "Saldo (escala logarítmica)", "saldo", "% del grupo")
    return fig


def median_by_band(clients: pd.DataFrame) -> pd.DataFrame:
    """Median balance, logons and calls by age band and by tenure band."""
    tables = []
    for column, name in [("age_band", "Edad"), ("tenure_band", "Antigüedad")]:
        table = clients.groupby(column, observed=True)[["bal", "logons_6_mnth", "calls_6_mnth"]].median()
        table.index = pd.MultiIndex.from_product([[name], table.index.astype(str)])
        tables.append(table)
    return pd.concat(tables).rename(columns={"bal": "Saldo", **NUMERIC_COLUMNS}).round(1)


def plot_balance_by_band(clients: pd.DataFrame) -> plt.Figure:
    """Median balance by age band and by tenure band."""
    table = median_by_band(clients)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True, layout="constrained")
    for ax, name in zip(axes, ["Edad", "Antigüedad"]):
        values = table.loc[name, "Saldo"]
        ax.bar(values.index, values, color=SINGLE_COLOR, width=0.7)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e3:g} k"))
        _style(ax, f"Saldo mediano por {name.lower()}", "años", "saldo mediano" if name == "Edad" else "")
    return fig


def plot_correlation(clients: pd.DataFrame) -> plt.Figure:
    """Spearman correlation between the numeric variables."""
    data = clients.assign(clnt_tenure_yr=clients["tenure_valid_yr"])
    corr = data[list(NUMERIC_COLUMNS)].rename(columns=NUMERIC_COLUMNS).corr("spearman")
    fig, ax = plt.subplots(figsize=(7, 5.5), layout="constrained")
    image = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    for (row, column), value in np.ndenumerate(corr.to_numpy()):
        color = "white" if abs(value) > 0.6 else "#191919"
        ax.text(column, row, f"{value:.2f}", ha="center", va="center", color=color)
    ax.set_title("Correlación de Spearman", loc="left", fontsize=11)
    fig.colorbar(image, ax=ax, shrink=0.8)
    return fig
