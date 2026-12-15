"""Evaluation of the A/B test: duration, data gaps, effect size and statistical power.

The unit is the client (the randomisation was by client) and the outcome is the
"misma visita" completion rate: the client has some visit with `start` and `confirm`.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.ticker import PercentFormatter
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportion_effectsize,
    proportions_ztest,
)

GROUP_COLORS = {"Control": "#257de0", "Test": "#f47230"}
VISIT_KEY = ["client_id", "visit_id"]
ALPHA = 0.05
POWER = 0.80
# Umbral de coste-efectividad: +5 puntos porcentuales sobre el Control
THRESHOLD_PP = 0.05


# ---------------------------------------------------------------- base tables

def client_outcomes(visits: pd.DataFrame) -> pd.DataFrame:
    """One row per client with start: group, first event and whether it completed."""
    flags = visits.assign(completed=visits["has_start"].astype(bool) & visits["has_confirm"].astype(bool))
    clients = flags.groupby("client_id").agg(
        variation=("variation", "first"),
        has_start=("has_start", "max"),
        completed=("completed", "max"),
        first_event=("first_event", "min"),
        n_visits=("visit_id", "size"),
    )
    clients = clients[clients["has_start"].astype(bool)].drop(columns="has_start")
    clients["completed"] = clients["completed"].astype(bool)
    return clients.reset_index()


def _counts(clients: pd.DataFrame) -> tuple[int, int, int, int]:
    """Clients and completions of Control and Test: n_c, x_c, n_t, x_t."""
    control = clients.loc[clients["variation"] == "Control", "completed"]
    test = clients.loc[clients["variation"] == "Test", "completed"]
    return len(control), int(control.sum()), len(test), int(test.sum())


# ---------------------------------------------------------------- effect size

def effect_size(clients: pd.DataFrame) -> pd.Series:
    """Observed difference, relative lift, Cohen's h, odds ratio and a Wald 95 % CI."""
    n_c, x_c, n_t, x_t = _counts(clients)
    p_c, p_t = x_c / n_c, x_t / n_t
    low, high = confint_proportions_2indep(x_t, n_t, x_c, n_c, method="wald", compare="diff", alpha=ALPHA)
    z, p_value = proportions_ztest([x_t, x_c], [n_t, n_c])
    return pd.Series({
        "clientes Control": n_c,
        "clientes Test": n_t,
        "tasa Control %": round(p_c * 100, 2),
        "tasa Test %": round(p_t * 100, 2),
        "diferencia (pp)": round((p_t - p_c) * 100, 2),
        "IC 95 % inferior (pp)": round(low * 100, 2),
        "IC 95 % superior (pp)": round(high * 100, 2),
        "mejora relativa %": round((p_t / p_c - 1) * 100, 2),
        "h de Cohen": round(proportion_effectsize(p_t, p_c), 4),
        "odds ratio": round((p_t / (1 - p_t)) / (p_c / (1 - p_c)), 3),
        "z": round(z, 2),
        "p-valor": p_value,
    })


def effect_size_by_visit(visits: pd.DataFrame) -> pd.Series:
    """Same effect with the visit as unit. SE clustered by client (a client can have several visits)."""
    data = visits[visits["has_start"].astype(bool)].copy()
    data["completed"] = data["has_confirm"].astype(int)
    data["test"] = (data["variation"] == "Test").astype(int)
    fit = smf.ols("completed ~ test", data=data).fit(cov_type="cluster", cov_kwds={"groups": data["client_id"]})
    naive = smf.ols("completed ~ test", data=data).fit()
    diff, se = fit.params["test"], fit.bse["test"]
    return pd.Series({
        "visitas con start": len(data),
        "tasa Control %": round(data.loc[data["test"] == 0, "completed"].mean() * 100, 2),
        "tasa Test %": round(data.loc[data["test"] == 1, "completed"].mean() * 100, 2),
        "diferencia (pp)": round(diff * 100, 2),
        "IC 95 % inferior (pp)": round((diff - 1.96 * se) * 100, 2),
        "IC 95 % superior (pp)": round((diff + 1.96 * se) * 100, 2),
        "p-valor (cluster)": fit.pvalues["test"],
        "error estándar x cluster": round(se / naive.bse["test"], 2),
    })


# ---------------------------------------------------------------- power

def _p_from_h(h: float, p_control: float) -> float:
    """Test proportion that gives Cohen's h against the control proportion."""
    return float(np.sin((h + 2 * np.arcsin(np.sqrt(p_control))) / 2) ** 2)


def power_at(h: float, n_control: int, n_test: int) -> float:
    """Power of the two-sided z-test for effect h with the sample we have."""
    return float(NormalIndPower().power(effect_size=abs(h), nobs1=n_control, alpha=ALPHA, ratio=n_test / n_control))


def required_n(h: float, ratio: float = 1.0, power: float = POWER) -> tuple[int, int]:
    """Clients needed in Control and Test to detect effect h."""
    n_control = NormalIndPower().solve_power(effect_size=abs(h), power=power, alpha=ALPHA, ratio=ratio)
    return int(np.ceil(n_control)), int(np.ceil(n_control * ratio))


def minimum_detectable_effect(n_control: int, n_test: int, p_control: float) -> float:
    """Smallest difference (in proportion) detectable with 80 % power."""
    h = NormalIndPower().solve_power(effect_size=None, nobs1=n_control, power=POWER, alpha=ALPHA, ratio=n_test / n_control)
    return _p_from_h(h, p_control) - p_control


def power_table(clients: pd.DataFrame, extra_pp: tuple[float, ...] = (1, 2, 3, 5, 7)) -> pd.DataFrame:
    """Power and sample needed for the observed effect, the 5 % threshold and other effects."""
    n_c, x_c, n_t, x_t = _counts(clients)
    p_c, p_t = x_c / n_c, x_t / n_t
    ratio = n_t / n_c

    scenarios = {"Efecto observado": p_t - p_c}
    scenarios.update({f"+{pp:g} pp": pp / 100 for pp in extra_pp})
    rows = {}
    for name, diff in scenarios.items():
        h = proportion_effectsize(p_c + diff, p_c)
        need_c, need_t = required_n(h, ratio)
        rows[name] = {
            "diferencia (pp)": round(diff * 100, 2),
            "h de Cohen": round(h, 3),
            "potencia con la muestra real %": round(power_at(h, n_c, n_t) * 100, 1),
            "clientes necesarios Control": need_c,
            "clientes necesarios Test": need_t,
            "veces la muestra real": round((need_c + need_t) / (n_c + n_t), 3),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def power_vs_threshold(clients: pd.DataFrame, true_pp: tuple[float, ...] = (5, 5.5, 6, 7, 8)) -> pd.DataFrame:
    """Power of the one-sided test H1: difference > 5 pp, for several true differences."""
    n_c, x_c, _, _ = _counts(clients)
    p_c = x_c / n_c
    n_t = len(clients[clients["variation"] == "Test"])
    rows = {}
    for pp in true_pp:
        p_t = p_c + pp / 100
        se = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
        power = stats.norm.cdf((pp / 100 - THRESHOLD_PP) / se - stats.norm.ppf(1 - ALPHA))
        rows[f"+{pp:g} pp"] = {"potencia para demostrar > 5 pp %": round(float(power) * 100, 1)}
    return pd.DataFrame.from_dict(rows, orient="index")


def plot_power_curve(clients: pd.DataFrame) -> plt.Figure:
    """Power against the true difference, with the observed effect and the 5 % threshold."""
    n_c, x_c, n_t, x_t = _counts(clients)
    p_c, observed = x_c / n_c, x_t / n_t - x_c / n_c
    diffs = np.linspace(0.001, 0.08, 120)
    power = [power_at(proportion_effectsize(p_c + d, p_c), n_c, n_t) * 100 for d in diffs]
    mde = minimum_detectable_effect(n_c, n_t, p_c)

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.plot(diffs * 100, power, color="#257de0", linewidth=2)
    ax.axhline(POWER * 100, color="grey", linestyle=":")
    ax.axvline(observed * 100, color=GROUP_COLORS["Test"], linestyle="--", label=f"Efecto observado: {observed * 100:.1f} pp")
    ax.axvline(THRESHOLD_PP * 100, color="#c0392b", linestyle="--", label="Umbral: 5 pp")
    ax.set_title(f"Potencia con la muestra real (mínimo detectable al 80 %: {mde * 100:.2f} pp)", loc="left", fontsize=11)
    ax.set_xlabel("Diferencia real Test - Control (puntos porcentuales)")
    ax.set_ylabel("Potencia")
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_ylim(0, 102)
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    return fig


# ---------------------------------------------------------------- duration

def cumulative_effect(clients: pd.DataFrame) -> pd.DataFrame:
    """Difference, CI and minimum detectable effect using only the clients seen up to each day."""
    daily = (
        clients.assign(day=clients["first_event"].dt.normalize())
        .groupby(["day", "variation"])["completed"]
        .agg(["size", "sum"])
        .unstack(fill_value=0)
        .sort_index()
        .cumsum()
    )
    n_c, n_t = daily[("size", "Control")], daily[("size", "Test")]
    p_c, p_t = daily[("sum", "Control")] / n_c, daily[("sum", "Test")] / n_t
    se = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    result = pd.DataFrame({
        "clientes Control": n_c,
        "clientes Test": n_t,
        "diferencia (pp)": (p_t - p_c) * 100,
        "IC inferior (pp)": (p_t - p_c - 1.96 * se) * 100,
        "IC superior (pp)": (p_t - p_c + 1.96 * se) * 100,
    })
    # Mínimo detectable aproximado (80 % de potencia) con la tasa del Control de ese día
    result["MDE 80 % (pp)"] = (stats.norm.ppf(1 - ALPHA / 2) + stats.norm.ppf(POWER)) * se * 100
    return result


def days_to_required_sample(clients: pd.DataFrame, target_pp: float = THRESHOLD_PP) -> pd.Series:
    """First day with enough clients to detect `target_pp` with 80 % power."""
    n_c, x_c, n_t, _ = _counts(clients)
    p_c = x_c / n_c
    need_c, need_t = required_n(proportion_effectsize(p_c + target_pp, p_c), n_t / n_c)
    cumulative = cumulative_effect(clients)
    enough = cumulative[(cumulative["clientes Control"] >= need_c) & (cumulative["clientes Test"] >= need_t)]
    start = clients["first_event"].min().normalize()
    first_day = enough.index[0]
    return pd.Series({
        "necesarios Control": need_c,
        "necesarios Test": need_t,
        "primer día suficiente": first_day.date(),
        "días desde el inicio": (first_day - start).days,
        "duración total (días)": (clients["first_event"].max().normalize() - start).days + 1,
    })


def plot_cumulative_effect(clients: pd.DataFrame) -> plt.Figure:
    """How the difference and its CI evolve as clients accumulate."""
    cumulative = cumulative_effect(clients)
    final = cumulative["diferencia (pp)"].iloc[-1]

    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    ax.plot(cumulative.index, cumulative["diferencia (pp)"], color=GROUP_COLORS["Test"], linewidth=2, label="Diferencia acumulada")
    ax.fill_between(cumulative.index, cumulative["IC inferior (pp)"], cumulative["IC superior (pp)"], color=GROUP_COLORS["Test"], alpha=0.2, label="IC 95 %")
    ax.axhline(THRESHOLD_PP * 100, color="#c0392b", linestyle="--", label="Umbral: 5 pp")
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_title(f"Diferencia Test - Control con los clientes acumulados (final: {final:.1f} pp)", loc="left", fontsize=11)
    ax.set_ylabel("Puntos porcentuales")
    ax.legend(frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def weekly_effect(clients: pd.DataFrame) -> pd.DataFrame:
    """Completion rate and difference by the week the client entered the experiment."""
    data = clients.assign(week=clients["first_event"].dt.to_period("W").dt.start_time)
    grouped = data.groupby(["week", "variation"])["completed"].agg(["size", "mean"]).unstack()
    n_c, n_t = grouped[("size", "Control")], grouped[("size", "Test")]
    p_c, p_t = grouped[("mean", "Control")], grouped[("mean", "Test")]
    se = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    return pd.DataFrame({
        "clientes Control": n_c,
        "clientes Test": n_t,
        "tasa Control %": p_c * 100,
        "tasa Test %": p_t * 100,
        "diferencia (pp)": (p_t - p_c) * 100,
        "IC inferior (pp)": (p_t - p_c - 1.96 * se) * 100,
        "IC superior (pp)": (p_t - p_c + 1.96 * se) * 100,
    })


def time_trend_test(clients: pd.DataFrame) -> pd.Series:
    """Does the Test effect change with the entry week? Logit with a group x weeks interaction."""
    data = clients.copy()
    data["test"] = (data["variation"] == "Test").astype(int)
    data["completed"] = data["completed"].astype(int)
    data["weeks"] = (data["first_event"] - data["first_event"].min()).dt.days / 7
    fit = smf.logit("completed ~ test * weeks", data=data).fit(disp=False)
    return pd.Series({
        "efecto Test (log-odds) en la semana 0": round(fit.params["test"], 3),
        "cambio por semana (log-odds)": round(fit.params["test:weeks"], 4),
        "p-valor del cambio por semana": fit.pvalues["test:weeks"],
        "tasa base: cambio por semana (log-odds)": round(fit.params["weeks"], 4),
        "p-valor de la tasa base": fit.pvalues["weeks"],
    })


def effect_by_period(clients: pd.DataFrame, split: str) -> pd.DataFrame:
    """Effect before and after a date. The date is chosen after looking at the data, so it is exploratory."""
    cut = pd.Timestamp(split)
    rows = {}
    for name, part in {f"hasta {cut:%d/%m}": clients[clients["first_event"] < cut],
                       f"desde {cut:%d/%m}": clients[clients["first_event"] >= cut]}.items():
        rows[name] = effect_size(part)[["clientes Control", "clientes Test", "tasa Control %", "tasa Test %",
                                        "diferencia (pp)", "IC 95 % inferior (pp)", "IC 95 % superior (pp)", "p-valor"]]
    return pd.DataFrame(rows).T


def plot_weekly_effect(clients: pd.DataFrame) -> plt.Figure:
    """Weekly completion rates and weekly difference with its CI."""
    weekly = weekly_effect(clients)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")

    for group, column in [("Control", "tasa Control %"), ("Test", "tasa Test %")]:
        axes[0].plot(weekly.index, weekly[column], marker="o", color=GROUP_COLORS[group], label=group)
    axes[0].set_title("Completion rate por semana de entrada", loc="left", fontsize=11)
    axes[0].yaxis.set_major_formatter(PercentFormatter(decimals=0))
    axes[0].legend(frameon=False)

    error = [weekly["diferencia (pp)"] - weekly["IC inferior (pp)"], weekly["IC superior (pp)"] - weekly["diferencia (pp)"]]
    axes[1].errorbar(weekly.index, weekly["diferencia (pp)"], yerr=error, fmt="o-", color=GROUP_COLORS["Test"], capsize=3)
    axes[1].axhline(0, color="grey", linewidth=0.8)
    axes[1].axhline(THRESHOLD_PP * 100, color="#c0392b", linestyle="--", label="Umbral: 5 pp")
    axes[1].set_title("Diferencia Test - Control (pp, IC 95 %)", loc="left", fontsize=11)
    axes[1].legend(frameon=False)

    for ax in axes:
        ax.tick_params(axis="x", rotation=45)
        ax.spines[["top", "right"]].set_visible(False)
    return fig


# ---------------------------------------------------------------- data checks

def sample_ratio_check(visits: pd.DataFrame, expected_test_share: float = 0.5) -> pd.Series:
    """Is the Control/Test split compatible with the planned one? (unknown: 50/50 is an assumption)."""
    by_group = visits.groupby("client_id")["variation"].first().value_counts()
    n_c, n_t = int(by_group["Control"]), int(by_group["Test"])
    expected = [(n_c + n_t) * (1 - expected_test_share), (n_c + n_t) * expected_test_share]
    chi2, p_value = stats.chisquare([n_c, n_t], f_exp=expected)
    return pd.Series({
        "clientes Control": n_c,
        "clientes Test": n_t,
        "% Test": round(n_t / (n_c + n_t) * 100, 2),
        "reparto esperado % Test": expected_test_share * 100,
        "chi2": round(chi2, 1),
        "p-valor": p_value,
    })


def tracking_gaps(events: pd.DataFrame, visits: pd.DataFrame) -> pd.DataFrame:
    """Visits that cannot be classified properly, by group: no `start`, and `confirm` before `start`."""
    first = events.groupby([*VISIT_KEY, "process_step"])["date_time"].min().unstack()
    both = first.dropna(subset=["start", "confirm"])
    reversed_ = (both["confirm"] < both["start"]).groupby(
        visits.set_index(VISIT_KEY)["variation"].reindex(both.index)
    ).agg(["sum", "size"])

    rows = {}
    for group in GROUP_COLORS:
        data = visits[visits["variation"] == group]
        no_start = int((~data["has_start"].astype(bool)).sum())
        rows[group] = {
            "visitas": len(data),
            "sin start": no_start,
            "sin start %": round(no_start / len(data) * 100, 2),
            "confirm antes de start": int(reversed_.loc[group, "sum"]),
            "confirm antes de start % (de visitas con ambos)": round(reversed_.loc[group, "sum"] / reversed_.loc[group, "size"] * 100, 2),
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    chi2, p_value = stats.chi2_contingency(
        [[table.loc[g, "sin start"], table.loc[g, "visitas"] - table.loc[g, "sin start"]] for g in GROUP_COLORS]
    )[:2]
    table.attrs["p_sin_start"] = p_value
    return table


def time_to_confirm(events: pd.DataFrame) -> pd.Series:
    """Minutes from `start` to `confirm` in visits where both exist in the right order."""
    first = events.groupby([*VISIT_KEY, "process_step"])["date_time"].min().unstack()
    minutes = ((first["confirm"] - first["start"]).dt.total_seconds() / 60).dropna()
    minutes = minutes[minutes >= 0]
    return minutes.describe(percentiles=[0.5, 0.9, 0.99]).round(1).rename("minutos de start a confirm")
