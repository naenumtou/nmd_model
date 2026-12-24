
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from matplotlib.gridspec import GridSpec
from scipy import stats
from src.nmd_floor import price_nmd_floor

# Plot data for NMD
def plot_nmd_data(
    df: pd.DataFrame
) -> None:

    """
    Plot data for NMD.

    Description:
        Plot visualise all series of the aggregate NMD data and their correlation matrix.

    Args:
        df (pd.DataFrame): Aggregate NMD data indexed by date.

    Returns:
        Figure: Showing figure from matplotlib.
    """

    fig = plt.figure(figsize = (20, 11))
    gs = GridSpec(2, 3, figure = fig)

    plot_specs = [
        #(row, col, columns_to_plot, ylabel, title)
        (0, 0, ["balance"], "MB", "Deposit Balance"),
        (0, 1, ["market_rate", "deposit_rate", "repo_rate"], "Rate", "Interest Rates"),
        (0, 2, ["unemployment"], "Rate", "Unemployment Rate"),
        (1, 0, ["cds_spread"], "bps", "CDS Spread")
    ]

    colors = ["#2563EB", "#DC2626", "#16A34A", "#9333EA"]
    for row, col, cols, ylabel, title in plot_specs:
        ax = fig.add_subplot(gs[row, col])
        for i, c in enumerate(cols):
            ax.plot(
                df.index, df[c], color = colors[i % len(colors)],
                linewidth = 1.5, label = c
            )
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        if len(cols) > 1:
            ax.legend(loc = "best")

    # Correlation heatmap
    ax_corr = fig.add_subplot(gs[1, 1:])
    corr = df.corr()
    im = ax_corr.imshow(corr, cmap = "RdBu_r", vmin = -1, vmax = 1, aspect = "auto")
    ax_corr.set_xticks(range(len(corr.columns)))
    ax_corr.set_yticks(range(len(corr.columns)))
    ax_corr.set_xticklabels(corr.columns)
    ax_corr.set_yticklabels(corr.columns)
    ax_corr.set_title("Correlation Matrix")
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax_corr.text(
                j, i, f"{corr.iloc[i, j]:.2f}",
                ha = "center", va = "center", fontsize = 10,
                color = "white" if abs(corr.iloc[i, j]) > 0.5 else "black"
            )
    plt.colorbar(im, ax = ax_corr, fraction = 0.02, pad = 0.02)

    fig.suptitle("NMD Synthetic Dataset", fontsize = 14, fontweight = "bold")
    plt.tight_layout()

    return plt.show()

# Plot all analysis for survival model
def plot_survival_results(
    triangle: pd.DataFrame,
    empirical_hazard: pd.DataFrame,
    model: dict,
    base_curve: pd.DataFrame,
    stress_curve: pd.DataFrame,
    max_age_plot: int = 120
) -> None:

    """
    Visualise survival decay model outputs across four panels.

    Description:
        Panel 1 — Survival triangle: share of opening balance still on book, cohort x months on book.
        Panel 2 — Hazard by age: balance-weighted empirical hazard vs the hazard model at average MEVs.
        Panel 3 — Model fit over time: balance-weighted actual vs fitted runoff per calendar month.
        Panel 4 — Survival curve: base vs MEV stress scenario.

    Args:
        triangle (pd.DataFrame)         : Output from build_survival_triangle().
        empirical_hazard (pd.DataFrame) : Output from hazard_by_age().
        model (dict)                    : Output from fit_hazard_model().
        base_curve (pd.DataFrame)       : Output from build_survival_curve() at base conditions.
        stress_curve (pd.DataFrame)     : Output from build_survival_curve() under the stress scenario.
        max_age_plot (int)              : Last month on book shown in panels 2 and 4 (Default: 120).

    Returns:
        Figure: Showing figure from matplotlib.
    """

    fig, axes = plt.subplots(2, 2, figsize = (14, 10))
    fig.suptitle("Survival Decay Model Results", fontsize = 14, fontweight = "bold")

    # Panel 1: Survival triangle
    ax = axes[0, 0]
    im = ax.imshow(
        triangle.values * 100, cmap = "Blues", aspect = "auto",
        vmin = 0, vmax = 100, interpolation = "nearest"
    )
    tick_idx = np.arange(0, len(triangle), 24)
    ax.set_yticks(tick_idx)
    ax.set_yticklabels([triangle.index[i].strftime("%Y-%m") for i in tick_idx])
    ax.set_title("Survival Triangle (% of opening balance)")
    ax.set_xlabel("Months on book")
    ax.set_ylabel("Cohort")
    plt.colorbar(im, ax = ax, fraction = 0.046, pad = 0.04)

    # Panel 2: Hazard by age
    ax = axes[0, 1]
    emp = empirical_hazard.loc[:max_age_plot]
    ax.scatter(
        emp.index, emp["hazard"] * 100, s = 12, color = "#2563EB",
        alpha = 0.6, label = "Empirical (balance-weighted)"
    )
    ax.step(
        base_curve.index[1:max_age_plot + 1], base_curve["hazard"].iloc[1:max_age_plot + 1] * 100,
        where = "mid", color = "#DC2626", linewidth = 2.0, label = "Hazard model (average MEVs)"
    )
    ax.set_title("Monthly Hazard by Age")
    ax.set_xlabel("Months on book")
    ax.set_ylabel("Hazard rate (%)")
    ax.legend(loc = "upper right")

    # Panel 3: Model fit over time
    ax = axes[1, 0]
    fit = model["fitted"]
    by_date = fit.groupby("date").apply(
        lambda g: pd.Series(
            {
                "actual": np.average(g["runoff"], weights = g["lag_balance"]),
                "fitted": np.average(g["fitted"], weights = g["lag_balance"])
            }
        ),
        include_groups = False
    )
    ax.plot(by_date.index, by_date["actual"] * 100, color = "#2563EB", linewidth = 1.5, label = "Actual")
    ax.plot(
        by_date.index, by_date["fitted"] * 100, color = "#DC2626",
        linewidth = 1.5, linestyle = "--", label = "Fitted"
    )
    ax.set_title("Portfolio Runoff Rate: Actual vs Fitted")
    ax.set_ylabel("Runoff rate (%)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.legend(loc = "upper right")

    # Panel 4: Survival curve base vs stress
    ax = axes[1, 1]
    base = base_curve.loc[:max_age_plot]
    stress = stress_curve.loc[:max_age_plot]
    ax.plot(base.index, base["survival"] * 100, color = "#2563EB", linewidth = 2.0, label = "Base")
    ax.plot(
        stress.index, stress["survival"] * 100, color = "#DC2626",
        linewidth = 2.0, linestyle = "--", label = "Stress"
    )
    ax.fill_between(base.index, stress["survival"] * 100, base["survival"] * 100, color = "#DC2626", alpha = 0.08)
    ax.set_title("Survival Curve: Base vs Stress")
    ax.set_xlabel("Months on book")
    ax.set_ylabel("Surviving balance (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc = "upper right")

    plt.tight_layout()

    return plt.show()

# Plot all analysis for stable model
def plot_stable_results(
    balance: pd.Series,
    var_result: dict,
    backtest: dict
) -> None:

    """
    Visualise Volume-at-Risk stable / non-stable results across three panels.

    Description:
        Panel 1 — Balance split: stable and non-stable portions of the balance over time.
        Panel 2 — Monthly log changes: histogram with the fitted normal distribution.
        Panel 3 — Backtest: observed H-month balance changes against the Volume-at-Risk shock.

    Args:
        balance (pd.Series) : Monthly deposit balance indexed by date.
        var_result (dict)   : Output from estimate_volume_at_risk().
        backtest (dict)     : Output from backtest_volume_at_risk().

    Returns:
        Figure: Showing figure from matplotlib.
    """

    fig, axes = plt.subplots(1, 3, figsize = (20, 6))
    fig.suptitle("Stable / Non-Stable Decomposition (Volume-at-Risk)", fontsize = 14, fontweight = "bold")

    fmt = mdates.DateFormatter("%Y")
    loc = mdates.YearLocator(2)

    # Panel 1: Balance split
    ax = axes[0]
    stable = balance * var_result["stable_pct"]
    ax.fill_between(balance.index, 0, stable, color = "#2563EB", alpha = 0.35, label = f"Stable ({var_result['stable_pct']:.1%})")
    ax.fill_between(balance.index, stable, balance, color = "#DC2626", alpha = 0.35, label = f"Non-stable ({var_result['non_stable_pct']:.1%})")
    ax.plot(balance.index, balance, color = "#1E293B", linewidth = 1.2, label = "Balance")
    ax.set_title("Deposit Balance Split")
    ax.set_ylabel("MB")
    ax.set_ylim(0, balance.max() * 1.1)
    ax.legend(loc = "lower right")
    ax.xaxis.set_major_formatter(fmt)
    ax.xaxis.set_major_locator(loc)

    # Panel 2: Monthly log changes
    ax = axes[1]
    x = var_result["log_change"] * 100
    ax.hist(x, bins = 25, density = True, color = "#2563EB", alpha = 0.6, edgecolor = "white", label = "Observed")
    grid = np.linspace(x.min() * 1.2, x.max() * 1.2, 200)
    ax.plot(
        grid, stats.norm.pdf(grid, var_result["mu"] * 100, var_result["sigma"] * 100),
        color = "#DC2626", linewidth = 2.0, label = f"Normal (sigma = {var_result['sigma']:.2%})"
    )
    ax.set_title("Monthly Log Change of Balance")
    ax.set_xlabel("Log change (%)")
    ax.set_ylabel("Density")
    ax.legend(loc = "upper right")

    # Panel 3: Backtest
    ax = axes[2]
    change = backtest["change"] * 100
    ax.plot(change.index, change, color = "#2563EB", linewidth = 1.5, label = f"Observed {var_result['horizon']}-month change")
    ax.axhline(
        var_result["shock"] * 100, color = "#DC2626", linestyle = "--", linewidth = 1.5,
        label = f"VaR {var_result['confidence']:.0%} ({var_result['shock']:.1%})"
    )
    ax.axhline(0, color = "#94A3B8", linewidth = 0.8)
    ax.scatter(
        [backtest["worst_date"]], [backtest["worst_change"] * 100], color = "#1E293B", zorder = 5,
        label = f"Worst observed ({backtest['worst_change']:.1%})"
    )
    ax.set_title(f"Backtest: {var_result['horizon']}-Month Balance Change")
    ax.set_ylabel("Change (%)")
    ax.legend(loc = "upper right")
    ax.xaxis.set_major_formatter(fmt)
    ax.xaxis.set_major_locator(loc)

    plt.tight_layout()

    return plt.show()

# Plot all analysis for deposit rate model
def plot_deposit_rate_results(
    deposit_rate: pd.Series,
    market_rate: pd.Series,
    model: dict
) -> None:

    """
    Visualise asymmetric threshold deposit rate model results across four panels.

    Description:
        Panel 1 — Rates and equilibrium: market rate, deposit rate and the long-run equilibrium beta * r - g.
        Panel 2 — Fit: actual vs one-step fitted deposit rate, months in the "up" regime shaded.
        Panel 3 — Monthly changes: actual vs fitted change in deposit rate.
        Panel 4 — Adjustment speed: share of a gap still open after each month, rate rise vs rate cut.

    Args:
        deposit_rate (pd.Series)    : Client deposit rate indexed by date.
        market_rate (pd.Series)     : Market rate indexed by date.
        model (dict)                : Output from fit_threshold_model().

    Returns:
        Figure: Showing figure from matplotlib.
    """

    fig, axes = plt.subplots(2, 2, figsize = (14, 10))
    fig.suptitle("Deposit Rate Model (Asymmetric Threshold)", fontsize = 14, fontweight = "bold")

    fmt = mdates.DateFormatter("%Y")
    loc = mdates.YearLocator(2)

    # Panel 1: Rates and equilibrium
    ax = axes[0, 0]
    ax.plot(market_rate.index, market_rate * 100, color = "#2563EB", linewidth = 1.5, label = "Market rate")
    ax.plot(deposit_rate.index, deposit_rate * 100, color = "#16A34A", linewidth = 1.5, label = "Deposit rate")
    ax.plot(
        model["equilibrium"].index, model["equilibrium"] * 100, color = "#DC2626",
        linewidth = 1.2, linestyle = "--", label = f"Equilibrium ({model['beta']:.3f} x r - {model['g']:.4f})"
    )
    ax.set_title("Market Rate, Deposit Rate and Equilibrium")
    ax.set_ylabel("Rate (%)")
    ax.legend(loc = "center right", bbox_to_anchor = (1.0, 0.33))
    ax.xaxis.set_major_formatter(fmt)
    ax.xaxis.set_major_locator(loc)

    # Panel 2: Fit with regime shading
    ax = axes[0, 1]
    up = model["regime"] == "up"
    ax.fill_between(
        up.index, 0, 1, where = up.values, transform = ax.get_xaxis_transform(),
        color = "#F59E0B", alpha = 0.12, step = "mid", label = "Up regime (below equilibrium)"
    )
    ax.plot(deposit_rate.index, deposit_rate * 100, color = "#16A34A", linewidth = 1.5, label = "Actual")
    ax.plot(
        model["fitted"].index, model["fitted"] * 100, color = "#DC2626",
        linewidth = 1.2, linestyle = "--", label = "Fitted (one-step)"
    )
    ax.set_title(f"Deposit Rate: Actual vs Fitted | RMSE: {model['rmse'] * 10000:.1f} bps")
    ax.set_ylabel("Rate (%)")
    ax.legend(loc = "upper right")
    ax.xaxis.set_major_formatter(fmt)
    ax.xaxis.set_major_locator(loc)

    # Panel 3: Monthly changes
    ax = axes[1, 0]
    actual_change = deposit_rate.diff().dropna() * 10000
    fitted_change = (model["fitted"] - deposit_rate.shift(1).loc[model["fitted"].index]) * 10000
    ax.plot(actual_change.index, actual_change, color = "#16A34A", linewidth = 1.2, label = "Actual")
    ax.plot(fitted_change.index, fitted_change, color = "#DC2626", linewidth = 1.2, linestyle = "--", label = "Fitted")
    ax.axhline(0, color = "#94A3B8", linewidth = 0.8)
    ax.set_title(f"Monthly Change in Deposit Rate | R-Square: {model['r2']:.1%}")
    ax.set_ylabel("Change (bps)")
    ax.legend(loc = "upper right")
    ax.xaxis.set_major_formatter(fmt)
    ax.xaxis.set_major_locator(loc)

    # Panel 4: Adjustment speed
    ax = axes[1, 1]
    months = np.arange(0, 13)
    for lam, half_life, color, label in [
        (model["lambda_up"], model["half_life_up"], "#F59E0B", "Rate rise"),
        (model["lambda_down"], model["half_life_down"], "#2563EB", "Rate cut")
    ]:
        ax.plot(
            months, (1 - lam) ** months * 100, color = color, linewidth = 2.0, marker = "o", markersize = 4,
            label = f"{label}: lambda = {lam:.3f}, half-life = {half_life:.1f}m"
        )
    ax.axhline(50, color = "#94A3B8", linestyle = ":", linewidth = 1.0)
    ax.set_title("Gap Still Open After Each Month")
    ax.set_xlabel("Months after the market rate move")
    ax.set_ylabel("Remaining gap (%)")
    ax.legend(loc = "upper right")

    plt.tight_layout()

    return plt.show()

# Plot runoff profile
def plot_hist_runoff(
    profile: dict,
    irrbb_buckets: pd.DataFrame,
    stress_profile: dict,
    stress_buckets: pd.DataFrame
) -> None:

    """
    Visualise the runoff profile of core deposits, base vs macro stress.

    Description:
        Panel 1 — Survival of the core balance over the horizon.
        Panel 2 — IRRBB buckets: share of core balance per repricing bucket.

    Args:
        profile (dict)                  : Output from build_runoff_profile() at base conditions.
        irrbb_buckets (pd.DataFrame)    : Output from build_irrbb_buckets() for the base profile.
        stress_profile (dict)           : Output from build_runoff_profile() under stress.
        stress_buckets (pd.DataFrame)   : Output from build_irrbb_buckets() for the stressed profile.

    Returns:
        Figure: Showing figure from matplotlib.
    """

    fig, axes = plt.subplots(2, 1, figsize = (8, 10))
    fig.suptitle("Runoff Profile of Core Deposits", fontsize = 14, fontweight = "bold")
    scenarios = [
        ("Base", profile, irrbb_buckets, "#2563EB", "-"),
        ("Stress", stress_profile, stress_buckets, "#DC2626", "--")
    ]

    # Panel 1: Survival
    ax = axes[0]
    for name, prof, _, color, style in scenarios:
        survival = np.append(prof["survival_prob"], prof["residual"]) * 100
        ax.plot(
            np.arange(len(survival)), survival, color = color, linewidth = 2.0,
            linestyle = style, label = f"{name} (WAL: {prof['wal_years']:.2f} years)"
        )
    ax.set_title("Surviving Core Balance")
    ax.set_xlabel("Month")
    ax.set_ylabel("Survival (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc = "lower left")

    # Panel 2: IRRBB buckets
    ax = axes[1]
    x = np.arange(len(irrbb_buckets))
    width = 0.4
    for i, (name, _, buckets, color, _) in enumerate(scenarios):
        bars = ax.bar(
            x + (i - 0.5) * width, buckets["pct_of_core"], width = width,
            color = color, alpha = 0.8, edgecolor = "white", label = name
        )
        ax.bar_label(bars, fmt = "%.1f", fontsize = 8, padding = 2)
    ax.set_xticks(x)
    ax.set_xticklabels(irrbb_buckets.index)
    ax.set_title("IRRBB Repricing Buckets")
    ax.set_ylabel("Share of core balance (%)")
    ax.legend(loc = "upper left")

    plt.tight_layout()

    return plt.show()

# Plot replicating portfolio
def plot_replicate_port(
    rep_result: dict,
    deposit_rate: pd.Series
) -> None:

    """
    Visualise replicating portfolio.

    Description:
        Panel 1 — Replicating portfolio weights per tenor.
        Panel 2 — Portfolio return vs actual deposit rate (tracking quality).

    Args:
        rep_result (dict)         : Output from static_replicating_portfolio().
        deposit_rate (pd.Series)  : Actual client deposit rate.

    Returns:
        None. Displays matplotlib figure.
    """

    fig, axes = plt.subplots(2, 1, figsize = (7, 10))
    fig.suptitle("Replicating Portfolio", fontsize = 14, fontweight = "bold")
    fmt = mdates.DateFormatter("%Y")
    loc = mdates.YearLocator(2)

    # Panel 1: Replicating portfolio
    ax = axes[0]
    weights = rep_result["weights"]
    bars = ax.bar(
        weights.index, weights.values * 100,
        color = "#16A34A", alpha = 0.8, edgecolor = "white"
    )
    for bar, val in zip(bars, weights.values):
        if val > 0.01:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3, f"{val:.2%}",
                ha = "center", va = "bottom"
            )
    ax.set_title(f"Replicating Portfolio Weights | Margin = {rep_result['margin']:.2%}")
    ax.set_ylabel("Weight (%)")

    # Panel 2: Portfolio return
    ax = axes[1]
    port_ret = rep_result["portfolio_return"]
    dep_aligned = deposit_rate.reindex(port_ret.index)
    ax.plot(
        dep_aligned.index, dep_aligned.values * 100,
        color = "#2563EB", linewidth = 1.5, label = "Deposit rate"
    )
    ax.plot(
        port_ret.index, port_ret.values * 100,
        color = "#DC2626", linewidth = 1.0, linestyle = "--", label = "Portfolio yield less margin"
    )
    ax.set_title(
        f"Tracking Error: {rep_result['tracking_error']:.2%} | Deposit Rate Std: {rep_result['deposit_std']:.2%}"
    )
    ax.set_ylabel("Rate (%)")
    ax.legend()
    ax.xaxis.set_major_formatter(fmt)
    ax.xaxis.set_major_locator(loc)

    plt.tight_layout()

    return plt.show()

# Plot yield curves
def plot_yield_curve(
    yield_curve: pd.DataFrame
) -> None:

    """
    Plot the synthetic yield curve history per tenor.

    Description:
        One line per tenor over time, showing the term structure used by the
        replicating portfolio.

    Args:
        yield_curve (pd.DataFrame): Yield curve indexed by date, one column per tenor.

    Returns:
        Figure: Showing figure from matplotlib.
    """

    fig, ax = plt.subplots(figsize = (10, 6))
    for col in yield_curve.columns:
        ax.plot(yield_curve.index, yield_curve[col] * 100, linewidth = 1.2, label = col)
    ax.set_title("Yield Curves", fontsize = 14, fontweight = "bold")
    ax.set_ylabel("Rate (%)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.legend(loc = "upper right")
    plt.tight_layout()

    return plt.show()

# Plot EVE
def plot_economic_theory_results(
    paths: dict,
    eve: dict,
    n_plot_paths: int = 50
) -> None:

    """
    Visualise economic theory model results across four panels.

    Description:
        Panel 1 — Rate fan chart: simulated rate paths per scenario.
        Panel 2 — Mean cash flow: D x (r - d) / 12 over time per scenario.
        Panel 3 — PV distribution: histogram of path PVs per scenario.
        Panel 4 — Change in EVE of each shocked scenario against the base.

    Args:
        paths (dict)        : Output of simulate_paths() per scenario, keys "Base", "+200bps", "-200bps".
        eve (dict)          : Output of compute_eve() per scenario, same keys.
        n_plot_paths (int)  : Number of paths to show in the fan chart (Default: 50).

    Returns:
        Figure: Showing figure from matplotlib.
    """

    colors = {"Base": "#2563EB", "+200bps": "#DC2626", "-200bps": "#16A34A"}
    fig, axes = plt.subplots(2, 2, figsize = (14, 10))
    fig.suptitle("Economic Theory Model", fontsize = 14, fontweight = "bold")
    months = np.arange(1, paths["Base"]["r"].shape[1] + 1)

    # Panel 1: Rate fan chart
    ax = axes[0, 0]
    for name, color in colors.items():
        r = paths[name]["r"] * 100
        ax.plot(months, r[:n_plot_paths].T, color = color, alpha = 0.2, linewidth = 0.5)
        ax.plot(months, r.mean(axis = 0), color = color, linewidth = 1.8, label = name)
    ax.set_title("Simulated Rate Paths")
    ax.set_xlabel("Month")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(top = ax.get_ylim()[1] * 1.12)
    ax.legend(loc = "upper left", ncol = 3)

    # Panel 2: Mean cash flow
    ax = axes[0, 1]
    for name, color in colors.items():
        ax.plot(months, eve[name]["cf_mean"], color = color, linewidth = 1.8, label = name)
    ax.set_title("Mean Monthly Spread Income")
    ax.set_xlabel("Month")
    ax.set_ylabel("Cash flow (MB)")
    ax.set_ylim(bottom = 0, top = ax.get_ylim()[1] * 1.12)
    ax.legend(loc = "upper left", ncol = 3)

    # Panel 3: PV distribution
    ax = axes[1, 0]
    for name, color in colors.items():
        ax.hist(
            eve[name]["pv_paths"], bins = 40, color = color, alpha = 0.45, density = True,
            label = f"{name}: {eve[name]['eve']:,.0f}"
        )
        ax.axvline(eve[name]["eve"], color = color, linewidth = 1.5, linestyle = "--")
    ax.set_title("Distribution of EVE")
    ax.set_xlabel("PV of spread income (MB)")
    ax.set_ylabel("Density")
    ax.legend(loc = "upper right")

    # Panel 4: Change in EVE
    ax = axes[1, 1]
    shocked = ["-200bps", "+200bps"]
    delta = [eve[name]["eve"] - eve["Base"]["eve"] for name in shocked]
    bars = ax.bar(shocked, delta, color = [colors[n] for n in shocked], alpha = 0.8, width = 0.5)
    ax.bar_label(bars, labels = [f"{v:+,.0f} MB ({v / eve['Base']['eve']:+.1%})" for v in delta], padding = 4)
    ax.axhline(0, color = "grey", linewidth = 0.8)
    ax.margins(y = 0.15)
    ax.set_title("Change in EVE vs Base")
    ax.set_ylabel("ΔEVE (MB)")

    plt.tight_layout()

    return plt.show()

# Plot NMD Floor valuation
def plot_floor_results(
    balance_profile: np.ndarray,
    rate_params: dict,
    deposit_params: dict,
    floor_rate: float,
    floor_table: pd.DataFrame
) -> None:

    """
    Visualise NMD floor valuation results across two panels.

    Description:
        Panel 1 — Long-run deposit rate against the market rate, with and without the floor.
        Panel 2 — Cost of the floor against the level of the market rate, scenarios marked.

    Args:
        balance_profile (np.ndarray)    : Core balance at start of each month (MB).
        rate_params (dict)              : Rate parameters from calibrate_all().
        deposit_params (dict)           : Deposit rate parameters from calibrate_all().
        floor_rate (float)              : Minimum client deposit rate.
        floor_table (pd.DataFrame)      : Output from build_floor_table().

    Returns:
        Figure: Showing figure from matplotlib.
    """

    fig, axes = plt.subplots(1, 2, figsize = (14, 6))
    fig.suptitle("NMD Floor", fontsize = 14, fontweight = "bold")
    beta, g, r0 = deposit_params["beta"], deposit_params["g"], rate_params["r0"]
    strike = (floor_rate + g) / beta
    grid = np.linspace(0.005, r0 + 0.005, 60)

    # Panel 1: Deposit rate and the floor
    ax = axes[0]
    equilibrium = beta * grid - g
    paid = np.maximum(equilibrium, floor_rate)
    ax.plot(grid * 100, paid * 100, color = "#2563EB", linewidth = 2.0, label = "Rate paid (With floor)")
    ax.plot(grid * 100, equilibrium * 100, color = "#64748B", linewidth = 1.5, linestyle = "--", label = "Model rate (No floor)")
    ax.fill_between(grid * 100, equilibrium * 100, paid * 100, color = "#DC2626", alpha = 0.2, label = "Extra cost to the bank")
    ax.axvline(strike * 100, color = "#DC2626", linewidth = 1.0, linestyle = ":", label = f"Strike: {strike:.2%}")
    ax.axvline(r0 * 100, color = "#16A34A", linewidth = 1.0, linestyle = ":", label = f"Current rate: {r0:.2%}")
    ax.set_title("Long-Run Deposit Rate")
    ax.set_xlabel("Market rate (%)")
    ax.set_ylabel("Deposit rate (%)")
    ax.legend(loc = "upper left")

    # Panel 2: Cost against the rate level
    ax = axes[1]
    cost = [
        price_nmd_floor(balance_profile, rate_params, deposit_params, floor_rate, r - r0)["floor_value"]
        for r in grid
    ]
    ax.plot(grid * 100, cost, color = "#2563EB", linewidth = 2.0)
    ax.scatter(floor_table["market_rate"] * 100, floor_table["floor_value"], color = "#DC2626", zorder = 5)
    for shift, row in floor_table.iterrows():
        ax.annotate(
            f"{shift} bps: {row['floor_value']:.1f} MB", (row["market_rate"] * 100, row["floor_value"]),
            xytext = (4, 10), textcoords = "offset points", fontsize = 9
        )
    ax.axvline(strike * 100, color = "#DC2626", linewidth = 1.0, linestyle = ":")
    ax.set_xlim(right = grid[-1] * 100 + 0.6)
    ax.set_title("Cost of the Floor")
    ax.set_xlabel("Market rate (%)")
    ax.set_ylabel("Present value of cost (MB)")

    plt.tight_layout()

    return plt.show()

# Plot visualise caterpillar
def plot_caterpillar_results(
    caterpillar: dict,
    grid: pd.DataFrame,
    hedge_effect: pd.DataFrame,
    wal_base: float,
    wal_stress: float
) -> None:

    """
    Visualise caterpillar structural hedge results across four panels.

    Description:
        Panel 1 — Tranche schedule: remaining maturity and locked yield per tranche.
        Panel 2 — Average maturity per candidate tenor against the liability WAL.
        Panel 3 — Change in economic value of core with and without the hedge.
        Panel 4 — Change in annual NII as the tranches roll.

    Args:
        caterpillar (dict)              : Output from build_caterpillar() for the chosen tenor.
        grid (pd.DataFrame)             : Candidate grid from select_caterpillar().
        hedge_effect (pd.DataFrame)     : Output from compute_hedge_effect().
        wal_base (float)                : Base WAL of the core deposit (years).
        wal_stress (float)              : WAL of the core deposit under macro stress (years).

    Returns:
        Figure: Showing figure from matplotlib.
    """

    fig, axes = plt.subplots(2, 2, figsize = (14, 10))
    fig.suptitle("Structural Hedge - Caterpillar", fontsize = 14, fontweight = "bold")

    # Panel 1: Tranche schedule
    ax = axes[0, 0]
    sched = caterpillar["schedule"].iloc[::-1]
    bars = ax.barh(sched.index, sched["remaining_years"], color = "#2563EB", alpha = 0.8)
    ax.bar_label(bars, labels = [f"{y:.2%}" for y in sched["yield"]], padding = 4)
    ax.axvline(
        caterpillar["avg_maturity"], color = "#16A34A", linewidth = 1.5, linestyle = "--",
        label = f"Average: {caterpillar['avg_maturity']:.2f} years"
    )
    ax.set_xlim(0, caterpillar["tenor"] * 1.15)
    ax.set_title(f"Tranche Schedule ({caterpillar['tranche_size']:,.0f} MB each)")
    ax.set_xlabel("Remaining maturity (years)")
    ax.legend(loc = "lower right")

    # Panel 2: Tenor selection
    ax = axes[0, 1]
    colors = ["#16A34A" if t == caterpillar["tenor"] else "#CBD5E1" for t in grid.index]
    bars = ax.bar(grid.index.astype(str), grid["avg_maturity"], color = colors)
    ax.bar_label(bars, fmt = "%.1f", label_type = "center")
    ax.axhline(wal_base, color = "#2563EB", linewidth = 1.5, label = f"WAL base: {wal_base:.2f} years")
    ax.axhline(wal_stress, color = "#DC2626", linewidth = 1.5, linestyle = "--", label = f"WAL stress: {wal_stress:.2f} years")
    ax.set_title("Average Maturity per Tenor")
    ax.set_xlabel("Tenor = number of tranches (years)")
    ax.set_ylabel("Average remaining maturity (years)")
    ax.legend(loc = "upper left")

    # Panel 3: Hedge effect
    ax = axes[1, 0]
    x = np.arange(len(hedge_effect))
    for offset, col, color, label in [
        (-0.2, "deposit_gain", "#CBD5E1", "Unhedged"),
        (0.2, "net", "#16A34A", "Hedged")
    ]:
        bars = ax.bar(x + offset, hedge_effect[col], 0.4, color = color, label = label)
        ax.bar_label(bars, fmt = "%+.0f", padding = 3)
    ax.axhline(0, color = "grey", linewidth = 0.8)
    ax.margins(y = 0.15)
    ax.set_xticks(x)
    ax.set_xticklabels(hedge_effect.index)
    ax.set_title("Change in Economic Value of Core")
    ax.set_ylabel("ΔEVE (MB)")
    ax.legend(loc = "upper right")

    # Panel 4: NII sensitivity
    ax = axes[1, 1]
    nii = caterpillar["nii_sensitivity"]
    for col, color, style in zip(nii.columns, ["#DC2626", "#DC2626", "#2563EB", "#2563EB"], ["-", "--", "--", "-"]):
        ax.plot(nii.index, nii[col], color = color, linestyle = style, linewidth = 1.8, marker = "o", markersize = 4, label = col)
    ax.axhline(0, color = "grey", linewidth = 0.8)
    ax.set_title("Change in Annual NII as Tranches Roll")
    ax.set_xlabel("Years after the shock")
    ax.set_ylabel("ΔNII (MB)")
    ax.legend(loc = "upper left")

    plt.tight_layout()

    return plt.show()

# Plot visualise wealth allocation
def plot_allocation_results(
    allocation: pd.Series,
    yields: pd.Series,
    deposit_rate: float,
    tradeoff: pd.DataFrame,
    delta_eve: pd.Series,
    delta_eve_unhedged: pd.Series
) -> None:

    """
    Visualise wealth allocation results across four panels.

    Description:
        Panel 1 — Allocation: MB and share per strategy.
        Panel 2 — Net interest income per strategy after the deposit rate.
        Panel 3 — Income against the worst change in EVE for different hedge sizes.
        Panel 4 — Change in EVE per scenario, with and without the caterpillar.

    Args:
        allocation (pd.Series)              : MB per strategy.
        yields (pd.Series)                  : Yield per strategy.
        deposit_rate (float)                : Current client deposit rate.
        tradeoff (pd.DataFrame)             : Output from build_hedge_tradeoff().
        delta_eve (pd.Series)               : Change in EVE per scenario of the optimal allocation.
        delta_eve_unhedged (pd.Series)      : Change in EVE per scenario without the caterpillar.

    Returns:
        Figure: Showing figure from matplotlib.
    """

    colors = ["#2563EB", "#F59E0B", "#16A34A"]
    labels = [name.capitalize() for name in allocation.index]
    fig, axes = plt.subplots(2, 2, figsize = (14, 10))
    fig.suptitle("Wealth Allocation", fontsize = 14, fontweight = "bold")

    # Panel 1: Allocation
    ax = axes[0, 0]
    bars = ax.bar(labels, allocation, color = colors, alpha = 0.85)
    ax.bar_label(bars, labels = [f"{v:,.0f} MB ({v / allocation.sum():.1%})" for v in allocation], padding = 3)
    ax.margins(y = 0.12)
    ax.set_title("Optimal Allocation")
    ax.set_ylabel("MB")

    # Panel 2: Net interest income per strategy
    ax = axes[0, 1]
    income = allocation * (yields[allocation.index] - deposit_rate)
    bars = ax.bar(labels, income, color = colors, alpha = 0.85)
    ax.bar_label(
        bars, padding = 3,
        labels = [f"{v:,.1f} MB (yield {yields[name]:.2%})" for name, v in income.items()]
    )
    ax.margins(y = 0.12)
    ax.set_title(f"Net Interest Income per Year (Total: {income.sum():,.0f} MB)")
    ax.set_ylabel("MB")

    # Panel 3: Trade-off
    ax = axes[1, 0]
    ax.plot(tradeoff["worst_delta_eve"], tradeoff["nii_net"], color = "#2563EB", linewidth = 1.5, marker = "o")
    for share, row in tradeoff.iterrows():
        ax.annotate(
            f"{share:.0%}", (row["worst_delta_eve"], row["nii_net"]),
            xytext = (-8, 8), textcoords = "offset points", ha = "right", fontsize = 9
        )
    ax.margins(x = 0.1, y = 0.12)
    ax.set_title("Income and Risk by Hedge Size (Caterpillar as % of Core)")
    ax.set_xlabel("Worst change in EVE (MB)")
    ax.set_ylabel("Net interest income (MB per year)")

    # Panel 4: Change in EVE per scenario
    ax = axes[1, 1]
    y = np.arange(len(delta_eve))
    for offset, values, color, label in [
        (-0.2, delta_eve_unhedged, "#CBD5E1", "Without caterpillar"),
        (0.2, delta_eve, "#2563EB", "Optimal allocation")
    ]:
        bars = ax.barh(y + offset, values, 0.4, color = color, label = label)
        ax.bar_label(bars, fmt = "%+.0f", padding = 3, fontsize = 9)
    ax.axvline(0, color = "grey", linewidth = 0.8)
    ax.margins(x = 0.12)
    ax.set_yticks(y)
    ax.set_yticklabels(delta_eve.index)
    ax.invert_yaxis()
    ax.set_title("Change in EVE per Scenario")
    ax.set_xlabel("ΔEVE (MB)")
    ax.legend(loc = "lower right")

    plt.tight_layout()

    return plt.show()

# Plot visualise IRRBB report
def plot_irrbb_results(
    eve_table: pd.DataFrame,
    nii_table: pd.DataFrame,
    gap_table: pd.DataFrame
) -> None:

    """
    Visualise the IRRBB report across three panels.

    Description:
        Panel 1 — Change in EVE per scenario under base and stressed runoff.
        Panel 2 — Change in annual NII per year after a parallel shock.
        Panel 3 — Assets and deposits per repricing bucket with the cumulative gap.

    Args:
        eve_table (pd.DataFrame)    : Change in EVE with columns base_runoff and stress_runoff.
        nii_table (pd.DataFrame)    : Output from build_nii_table().
        gap_table (pd.DataFrame)    : Output from build_repricing_gap().

    Returns:
        Figure: Showing figure from matplotlib.
    """

    fig = plt.figure(figsize = (14, 10))
    gs = GridSpec(2, 2, figure = fig)
    fig.suptitle("IRRBB Report", fontsize = 14, fontweight = "bold")

    # Panel 1: Change in EVE
    ax = fig.add_subplot(gs[0, 0])
    y = np.arange(len(eve_table))
    for offset, col, color, label in [
        (-0.2, "base_runoff", "#2563EB", "Base runoff"),
        (0.2, "stress_runoff", "#DC2626", "Stressed runoff")
    ]:
        bars = ax.barh(y + offset, eve_table[col], 0.4, color = color, alpha = 0.85, label = label)
        ax.bar_label(bars, fmt = "%+.0f", padding = 3, fontsize = 9)
    ax.axvline(0, color = "grey", linewidth = 0.8)
    ax.margins(x = 0.12)
    ax.set_yticks(y)
    ax.set_yticklabels(eve_table.index)
    ax.invert_yaxis()
    ax.set_title("Change in EVE per Scenario")
    ax.set_xlabel("ΔEVE (MB)")
    ax.legend(loc = "best")

    # Panel 2: Change in NII
    ax = fig.add_subplot(gs[0, 1])
    shocks = nii_table.index.get_level_values("shock").unique()
    for offset, shock, color in zip([-0.2, 0.2], shocks, ["#DC2626", "#2563EB"]):
        net = nii_table.loc[shock, "net"]
        bars = ax.bar(net.index + offset, net, 0.4, color = color, alpha = 0.85, label = shock)
        ax.bar_label(bars, fmt = "%+.0f", padding = 3)
    ax.axhline(0, color = "grey", linewidth = 0.8)
    ax.margins(y = 0.15)
    ax.set_xticks(net.index)
    ax.set_xticklabels([f"Year {k}" for k in net.index])
    ax.set_title("Change in Net Interest Income")
    ax.set_ylabel("ΔNII (MB per year)")
    ax.legend(loc = "upper left")

    # Panel 3: Repricing gap
    ax = fig.add_subplot(gs[1, :])
    x = np.arange(len(gap_table))
    ax.bar(x, gap_table["assets"], color = "#2563EB", alpha = 0.8, label = "Assets")
    ax.bar(x, -gap_table["deposits"], color = "#F59E0B", alpha = 0.8, label = "Deposits")
    ax.plot(x, gap_table["cumulative_gap"], color = "#1E293B", linewidth = 1.8, marker = "o", label = "Cumulative gap")
    for i, value in enumerate(gap_table["cumulative_gap"].round(0) + 0.0):
        ax.annotate(
            f"{value:,.0f}", (i, value), xytext = (0, 11), textcoords = "offset points", fontsize = 9,
            ha = "center", bbox = {"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1}
        )
    ax.axhline(0, color = "grey", linewidth = 0.8)
    ax.margins(y = 0.1)
    ax.set_xticks(x)
    ax.set_xticklabels(gap_table.index)
    ax.set_title("Repricing Gap")
    ax.set_ylabel("MB")
    ax.legend(loc = "lower center", ncol = 3)

    plt.tight_layout()

    return plt.show()
