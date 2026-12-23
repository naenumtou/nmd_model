
import numpy as np
import pandas as pd
import warnings

from scipy.optimize import minimize

warnings.simplefilter(action = "ignore", category = pd.errors.PerformanceWarning)

# Weighted Average Life (WAL)
def compute_wal(
    cash_flows: np.ndarray,
    residual: float
) -> float:

    """
    Compute Weighted Average Life (WAL) from a runoff profile with a residual.

    Description:
        WAL = sum(t_i * CF_i) + T * residual
        where CF_i is the share of the initial balance leaving in month i,
        t_i = i / 12 (time in years), and the residual is the share still on
        book at the end of the horizon, slotted at the horizon T = n / 12.
        CF_i and the residual add up to 1, so no normalisation is needed.

    Args:
        cash_flows (np.ndarray)    : Share of initial balance leaving each month.
        residual (float)           : Share of initial balance remaining at the horizon.

    Returns:
        float: Weighted average life in years.
    """

    n = len(cash_flows)
    months = np.arange(1, n + 1)

    return float(np.sum((months / 12) * cash_flows) + (n / 12) * residual)

# Build runoff profile
def build_runoff_profile(
    hist_runoff: np.ndarray,
    seed_rate: float,
    n_months: int = 60,
    n_period: int = 24
) -> dict:

    """
    Build a full runoff profile combining the hazard by age and a seed rate.

    Description:
        - Months 1 to n_period : Hazard by months on book from the survival decay model.
        - Months n_period + 1+ : Constant seed rate, the long-run hazard of seasoned balances.

        Survival at the start of each month is the cumulative product of
        (1 - runoff_rate) up to the previous month. The balance still on book
        at the end of the horizon is the residual, slotted at the horizon.
        This caps the average maturity at n_months / 12 years, in line with
        the BCBS 368 cap on the average maturity of core NMD.

    Args:
        hist_runoff (np.ndarray)        : Monthly hazard by months on book (At least n_period values).
        seed_rate (float)               : Constant monthly runoff rate after n_period.
        n_months (int)                  : Total profile horizon in months (Default: 60).
        n_period (int)                  : Months taken from the hazard by age (Default: 24).

    Returns:
        dict: {
            "runoff_rates"  : np.ndarray — monthly runoff rates,
            "survival_prob" : np.ndarray — survival probability at start of each month,
            "cash_flows"    : np.ndarray — share of initial balance leaving each month,
            "residual"      : float      — share of initial balance remaining at the horizon,
            "wal_years"     : float      — weighted average life in years (Residual included),
            "core_pct"      : float      — same as residual, kept for downstream use
        }
    """

    runoff_rates = np.empty(n_months)
    runoff_rates[:n_period] = hist_runoff[:n_period]
    runoff_rates[n_period:] = seed_rate

    survival_prob = np.concatenate([[1.0], np.cumprod(1 - runoff_rates)[:-1]])
    cash_flows = survival_prob * runoff_rates
    residual = float(survival_prob[-1] * (1 - runoff_rates[-1]))

    return {
        "runoff_rates": runoff_rates,
        "survival_prob": survival_prob,
        "cash_flows": cash_flows,
        "residual": residual,
        "wal_years": compute_wal(cash_flows, residual),
        "core_pct": residual
    }

# IRRBB Repricing buckets
def build_irrbb_buckets(
    profile: dict,
    core_balance_mb: float
) -> pd.DataFrame:

    """
    Translate monthly runoff profile into IRRBB quarterly repricing buckets.

    Description:
        Allocates core deposit cash flows into standard IRRBB time buckets.
        Cash flow at month t = survival_prob[t] * runoff_rate[t] * core_balance_mb.
        The residual balance still on book at the end of the 60-month horizon
        is slotted at 5 years and shown in the "5Y+" row.

    Args:
        profile (dict)          : Output from build_runoff_profile().
        core_balance_mb (float) : Core balance in MB.

    Returns:
        pd.DataFrame: IRRBB bucket table with balance_mb and pct_of_core.
    """

    cf_mb = profile["cash_flows"] * core_balance_mb
    bucket_defs = [
        ("1-3M",  1,  3),
        ("3-6M",  4,  6),
        ("6-12M", 7, 12),
        ("1-2Y", 13, 24),
        ("2-3Y", 25, 36),
        ("3-4Y", 37, 48),
        ("4-5Y", 49, 60)
    ]
    rows = []
    total_allocated = 0.0
    for label, m_start, m_end in bucket_defs:
        idx = slice(m_start - 1, min(m_end, len(cf_mb)))
        bucket_mb = float(cf_mb[idx].sum())
        total_allocated += bucket_mb
        rows.append(
            {
                "bucket": label, "months": f"{m_start}-{m_end}",
                "balance_mb": round(bucket_mb, 2),
                "pct_of_core": bucket_mb / core_balance_mb
            }
        )

    residual_mb = max(core_balance_mb - total_allocated, 0)
    rows.append(
        {
            "bucket": "5Y+", "months": "61+",
            "balance_mb": round(residual_mb, 2),
            "pct_of_core": residual_mb / core_balance_mb
        }
    )

    result = pd.DataFrame(rows).set_index("bucket")
    result["pct_of_core"] = (result["pct_of_core"] * 100).round(2)
    
    return result

# Synthetic yield curve
def build_yield_curve(
    market_rate: pd.Series,
    tenors_years: list
) -> pd.DataFrame:

    """
    Construct a synthetic yield curve with realistic term structure dynamics.

    Description:
        Each tenor has its own AR(1) dynamics and idiosyncratic noise,
        producing a yield curve where tenors behave distinctly enough for
        the replicating portfolio optimizer to differentiate between them.

        Key design choices:
            - phi (persistence): short tenors are reactive (low phi), long tenors
              are sticky (high phi). This mimics how short-end rates track the
              central bank more closely than long-end rates.
            - term_premium: calibrated to produce a realistic upward-sloping
              curve with a positive slope from 3M to 10Y.
            - idiosyncratic vol: higher at the short end (monetary policy noise),
              lower at the long end (inflation expectations are sticky).

        These differences in dynamics create sufficient heterogeneity across
        tenors so that the optimizer can assign meaningful weights.

    Args:
        market_rate (pd.Series)  : 10Y market rate series, indexed by date.
        tenors_years (list)      : Tenor lengths in years (e.g., [0.25, 0.5, 1, 2, 3, 5, 10]).

    Returns:
        pd.DataFrame: Yield curve, shape (n_months, n_tenors).
    """

    rng = np.random.default_rng(99)
    r10 = market_rate.values
    n = len(r10)

    # Short rates react fast to market, long rates are sticky
    phi_map = {
        0.25: 0.30,
        0.5: 0.45,
        1: 0.58,
        2: 0.70,
        3: 0.78,
        5: 0.86,
        10: 0.93
    }
    
    # Upward sloping term premium
    tp_map  = {
        0.25: -0.018,
        0.5: -0.014,
        1: -0.010,
        2: -0.006,
        3: -0.003,
        5: 0.002,
        10: 0.006
    }
    
    # Short end more volatile (monetary policy noise)
    vol_map = {
        0.25: 0.0025,
        0.5: 0.0020,
        1: 0.0016,
        2: 0.0012,
        3: 0.0010,
        5: 0.0008,
        10: 0.0005
    }

    def tenor_label(t):
        return f"{int(t * 12)}M" if t < 1 else f"{int(t)}Y"

    curve = {}
    for t in tenors_years:
        phi = phi_map[t]
        tp  = tp_map[t]
        vol = vol_map[t]
        idio = rng.normal(0, vol, n)
        series = np.empty(n)
        long_run = r10 + tp
        series[0] = long_run[0]
        for i in range(1, n):
            series[i] = phi * series[i-1] + (1 - phi) * long_run[i] + idio[i]
        curve[tenor_label(t)] = np.clip(series, 0.001, None)

    return pd.DataFrame(curve, index = market_rate.index)

# Replicating portfolio
def static_replicating_portfolio(
    deposit_rate: pd.Series,
    market_rate: pd.Series,
    core_balance_mb: float,
    tenors_years: list = None,
    max_wal_years: float = 5.0,
    max_weight_per_tenor: float = 0.50
) -> dict:

    """
    Find optimal weights for a static replicating portfolio of fixed-maturity instruments.

    Description:
        The objective is to find weights w_i such that the portfolio yield moves
        together with the deposit rate, the gap between them being a stable margin:
        deposit_rate_t ≈ Σ(w_i x yield_curve_t(tenor_i)) - margin

        This reflects the economic reality that a bank earns the portfolio
        yield on its core deposits and pays the deposit rate to clients,
        retaining the margin as net interest income.

        Objective:
            Minimise tracking_error = std(portfolio_yield - deposit_rate)
        The standard deviation does not depend on a constant, so the margin is
        not a decision variable. It is computed after optimisation as
            margin = mean(portfolio_yield - deposit_rate)

        Constraints:
            sum(w_i) = 1                    (fully invested)
            0 <= w_i <= max_weight_per_tenor (long-only, capped per tenor)
            WAL = sum(w_i * tenor_i) <= max_wal_years  (IRRBB maturity cap)

        The WAL constraint and per-tenor cap prevent degenerate solutions
        where all weight concentrates in the longest tenor.

    Args:
        deposit_rate          (pd.Series) : Client deposit rate (Target to replicate).
        market_rate           (pd.Series) : 10Y market rate (Used to build yield curve).
        core_balance_mb       (float)     : Core balance in MB (For notional allocation).
        tenors_years          (list)      : Tenor list in years (Default: [0.25, 0.5, 1, 2, 3, 5, 10]).
        max_wal_years         (float)     : WAL cap in years (Default: 5.0).
        max_weight_per_tenor  (float)     : Max weight per tenor (Default: 0.50 = 50%).

    Returns:
        dict: {
            "weights"         : Series — optimal weights per tenor,
            "margin"          : float  — bank margin (portfolio yield - deposit rate),
            "notional_mb"     : Series — MB allocated per tenor,
            "tracking_error"  : float  — std of (portfolio_return - margin - deposit_rate),
            "portfolio_return": Series — fitted portfolio return series,
            "yield_curve"     : DataFrame — synthetic yield curve per tenor,
            "wal_years"       : float  — weighted average tenor
        }
    """

    if tenors_years is None:
        tenors_years = [0.25, 0.5, 1, 2, 3, 5, 10]

    yield_curve = build_yield_curve(market_rate, tenors_years)
    combined = pd.concat([deposit_rate, yield_curve], axis = 1).dropna()
    target = combined.iloc[:, 0].values
    X = combined.iloc[:, 1:].values
    n_tenors = X.shape[1]
    tenors_arr = np.array(tenors_years)

    # Params: [w_0 ... w_{n-1}]
    def objective(w):
        te = float(np.std(X @ w - target))
        wal = float(np.dot(w, tenors_arr))
        wal_penalty = max(0, wal - max_wal_years) * 20
        return te + wal_penalty

    constraints = [
        {
            "type": "eq",
            "fun": lambda w: np.sum(w) - 1
        }
    ]
    
    bounds = [(0.0, max_weight_per_tenor)] * n_tenors
    p0 = np.array([1 / n_tenors] * n_tenors)

    result = minimize(
        objective, x0 = p0, method = "SLSQP", bounds = bounds,
        constraints = constraints, options = {"ftol": 1e-12, "maxiter": 3000}
    )

    w_opt = result.x
    margin_opt = float(np.mean(X @ w_opt - target))
    tenor_labels = yield_curve.columns.tolist()
    portfolio_ret = pd.Series(
        X @ w_opt - margin_opt,
        index = combined.index,
        name = "portfolio_return"
    )
    wal = float(np.dot(w_opt, tenors_arr))

    return {
        "weights": pd.Series(w_opt, index = tenor_labels, name = "weight"),
        "margin": margin_opt,
        "notional_mb": pd.Series(w_opt * core_balance_mb, index = tenor_labels, name = "notional_mb"),
        "tracking_error": float(np.std(X @ w_opt - margin_opt - target)),
        "portfolio_return": portfolio_ret,
        "yield_curve": yield_curve,
        "wal_years": wal
    }
# Replicating portfolio table
def build_replicating_table(
    rep_result: dict,
    deposit_rate: pd.Series
) -> pd.DataFrame:

    """
    Build the monthly table of client rate, tenor yields, portfolio yield and margin.

    Description:
        For each month the portfolio yield is the weighted sum of the tenor
        yields with the replicating weights, and the margin is the portfolio
        yield less the client deposit rate.

    Args:
        rep_result (dict)           : Output from static_replicating_portfolio().
        deposit_rate (pd.Series)    : Client deposit rate indexed by date.

    Returns:
        pd.DataFrame: Indexed by date with columns client_rate, one column per tenor,
            portfolio_yield and margin.
    """

    yield_curve = rep_result["yield_curve"]
    portfolio_yield = yield_curve.values @ rep_result["weights"].values
    client_rate = deposit_rate.reindex(yield_curve.index).values

    table = pd.DataFrame({"client_rate": client_rate}, index = yield_curve.index)
    table = table.join(yield_curve)
    table["portfolio_yield"] = portfolio_yield
    table["margin"] = portfolio_yield - client_rate

    return table
