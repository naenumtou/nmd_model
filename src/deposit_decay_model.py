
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
    age_balance: pd.Series,
    hazard_curve: pd.Series,
    n_months: int = 60
) -> dict:

    """
    Build the runoff profile of the existing portfolio from its age structure.

    Description:
        The portfolio today is a mix of accounts of different ages. A group of
        accounts at age a does not restart at age 1: over the next months it
        runs off at h(a + 1), h(a + 2), ... Its survival after t months is
            S_a(t) = prod_{k=1..t} (1 - h(a + k))
        The survival of the whole portfolio is the balance-weighted average
            S(t) = sum_a B_a * S_a(t) / sum_a B_a
        and the implied monthly runoff rate is 1 - S(t) / S(t - 1).

        The balance still on book at the end of the horizon is the residual,
        slotted at the horizon, so the average maturity cannot exceed
        n_months / 12 years.

    Args:
        age_balance (pd.Series)     : Current balance indexed by months on book.
        hazard_curve (pd.Series)    : Monthly hazard indexed by months on book (Must cover the oldest age + n_months).
        n_months (int)              : Profile horizon in months (Default: 60).

    Returns:
        dict: {
            "runoff_rates"  : np.ndarray — portfolio runoff rate of each month,
            "survival_prob" : np.ndarray — survival probability at start of each month,
            "cash_flows"    : np.ndarray — share of initial balance leaving each month,
            "residual"      : float      — share of initial balance remaining at the horizon,
            "wal_years"     : float      — weighted average life in years (Residual included),
            "avg_age"       : float      — balance-weighted average months on book today
        }
    """

    weights = age_balance / age_balance.sum()

    # Balance-weighted survival at the end of each month
    survival_end = np.zeros(n_months)
    for age, weight in weights.items():
        hazard = hazard_curve.loc[age + 1:age + n_months].values
        survival_end += weight * np.cumprod(1 - hazard)

    survival_prob = np.concatenate([[1.0], survival_end[:-1]])
    cash_flows = survival_prob - survival_end
    residual = float(survival_end[-1])

    return {
        "runoff_rates": cash_flows / survival_prob,
        "survival_prob": survival_prob,
        "cash_flows": cash_flows,
        "residual": residual,
        "wal_years": compute_wal(cash_flows, residual),
        "avg_age": float(np.sum(weights.index.values * weights.values))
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
            - term_premium: spread over the medium-term market rate, calibrated to produce a realistic upward-sloping
              curve with a positive slope from 3M to 10Y.
            - idiosyncratic vol: higher at the short end (monetary policy noise),
              lower at the long end (inflation expectations are sticky).

        These differences in dynamics create sufficient heterogeneity across
        tenors so that the optimizer can assign meaningful weights.

    Args:
        market_rate (pd.Series)  : Medium-term market rate series, indexed by date.
        tenors_years (list)      : Tenor lengths in years (e.g., [0.25, 0.5, 1, 2, 3, 5, 10]).

    Returns:
        pd.DataFrame: Yield curve, shape (n_months, n_tenors).
    """

    rng = np.random.default_rng(99)
    r = market_rate.values
    n = len(r)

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
        long_run = r + tp
        series[0] = long_run[0]
        for i in range(1, n):
            series[i] = phi * series[i-1] + (1 - phi) * long_run[i] + idio[i]
        curve[tenor_label(t)] = np.clip(series, 0.001, None)

    return pd.DataFrame(curve, index = market_rate.index)

# Rolling book yield
def build_book_yield(
    yield_curve: pd.DataFrame,
    tenors_years: list
) -> pd.DataFrame:

    """
    Compute the yield earned by a rolling investment book in each tenor.

    Description:
        A book in tenor T is split into equal monthly slices. Every month the
        oldest slice matures and is reinvested at the current yield, so the book
        always holds the last 12 * T monthly investments and earns their average:
            book_yield_t(T) = mean(y_t(T), y_{t-1}(T), ..., y_{t-12T+1}(T))
        The first 12 * T - 1 months of each tenor have no full book and are NaN.

    Args:
        yield_curve (pd.DataFrame)  : Market yields, one column per tenor.
        tenors_years (list)         : Tenor in years of each column, in column order.

    Returns:
        pd.DataFrame: Book yields with the same shape as yield_curve.
    """

    return pd.DataFrame(
        {
            col: yield_curve[col].rolling(int(tenor * 12)).mean()
            for col, tenor in zip(yield_curve.columns, tenors_years)
        }
    )

# Replicating portfolio
def static_replicating_portfolio(
    deposit_rate: pd.Series,
    market_rate: pd.Series,
    core_balance_mb: float,
    tenors_years: list,
    max_wal_years: float = 5.0,
    max_weight_per_tenor: float = 0.50
) -> dict:

    """
    Find optimal weights for a static replicating portfolio of rolling fixed-maturity books.

    Description:
        The weights w_i are chosen so that the portfolio yield moves together
        with the deposit rate, the gap between them being a stable margin:
            deposit_rate_t ≈ sum_i w_i * book_yield_t(tenor_i) - margin
        Each tenor is a rolling book, so it earns the average of past yields
        rather than the current market yield.

        Objective:
            Minimise tracking_error = std(portfolio_yield - deposit_rate)
        The standard deviation does not depend on a constant, so the margin is
        not a decision variable. It is computed after optimisation as
            margin = mean(portfolio_yield - deposit_rate)

        Constraints:
            sum(w_i) = 1                               (Fully invested)
            0 <= w_i <= max_weight_per_tenor           (Long-only, capped per tenor)
            sum(w_i * tenor_i) <= max_wal_years        (Average tenor cap)

        The sample starts once the longest tenor has a full book. The tracking
        error should be read against the volatility of the deposit rate itself,
        which is the error of simply assuming a constant deposit rate.

    Args:
        deposit_rate (pd.Series)        : Client deposit rate (Target to replicate).
        market_rate (pd.Series)         : Market rate (Used to build the yield curve).
        core_balance_mb (float)         : Core balance in MB (For notional allocation).
        tenors_years (list)             : Tenor list in years.
        max_wal_years (float)           : Average tenor cap in years (Default: 5.0).
        max_weight_per_tenor (float)    : Max weight per tenor (Default: 0.50).

    Returns:
        dict: {
            "weights"          : Series — optimal weights per tenor,
            "margin"           : float  — bank margin (Portfolio yield - deposit rate),
            "notional_mb"      : Series — MB allocated per tenor,
            "tracking_error"   : float  — std of (portfolio yield - deposit rate),
            "deposit_std"      : float  — std of the deposit rate over the same months,
            "correlation"      : float  — correlation of portfolio yield and deposit rate,
            "portfolio_return" : Series — portfolio yield less margin,
            "yield_curve"      : DataFrame — market yields per tenor,
            "book_yield"       : DataFrame — rolling book yields per tenor (Estimation sample),
            "wal_years"        : float  — weighted average tenor
        }
    """

    yield_curve = build_yield_curve(market_rate, tenors_years)
    book_yield = build_book_yield(yield_curve, tenors_years).dropna()
    target = deposit_rate.reindex(book_yield.index).values
    X = book_yield.values
    n_tenors = X.shape[1]
    tenors_arr = np.array(tenors_years)

    # Objective in bps so that the solver tolerance is meaningful
    result = minimize(
        fun = lambda w: float(np.std(X @ w - target)) * 10000,
        x0 = np.full(n_tenors, 1 / n_tenors),
        method = "SLSQP",
        bounds = [(0.0, max_weight_per_tenor)] * n_tenors,
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},
            {"type": "ineq", "fun": lambda w: max_wal_years - np.dot(w, tenors_arr)}
        ],
        options = {"ftol": 1e-10, "maxiter": 3000}
    )
    if not result.success:
        raise RuntimeError(f"Replicating portfolio did not converge: {result.message}")

    w_opt = result.x
    portfolio_yield = X @ w_opt
    margin = float(np.mean(portfolio_yield - target))
    labels = yield_curve.columns.tolist()

    return {
        "weights": pd.Series(w_opt, index = labels, name = "weight"),
        "margin": margin,
        "notional_mb": pd.Series(w_opt * core_balance_mb, index = labels, name = "notional_mb"),
        "tracking_error": float(np.std(portfolio_yield - target)),
        "deposit_std": float(np.std(target)),
        "correlation": float(np.corrcoef(portfolio_yield, target)[0, 1]),
        "portfolio_return": pd.Series(portfolio_yield - margin, index = book_yield.index, name = "portfolio_return"),
        "yield_curve": yield_curve,
        "book_yield": book_yield,
        "wal_years": float(np.dot(w_opt, tenors_arr))
    }

# Replicating portfolio table
def build_replicating_table(
    rep_result: dict,
    deposit_rate: pd.Series
) -> pd.DataFrame:

    """
    Build the monthly table of client rate, book yields, portfolio yield and margin.

    Description:
        For each month the portfolio yield is the weighted sum of the rolling
        book yields with the replicating weights, and the margin is the portfolio
        yield less the client deposit rate.

    Args:
        rep_result (dict)           : Output from static_replicating_portfolio().
        deposit_rate (pd.Series)    : Client deposit rate indexed by date.

    Returns:
        pd.DataFrame: Indexed by date with columns client_rate, one column per tenor,
            portfolio_yield and margin.
    """

    table = rep_result["book_yield"].copy()
    portfolio_yield = table.values @ rep_result["weights"].values
    table.insert(0, "client_rate", deposit_rate.reindex(table.index).values)
    table["portfolio_yield"] = portfolio_yield
    table["margin"] = portfolio_yield - table["client_rate"]

    return table
