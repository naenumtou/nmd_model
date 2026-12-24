import numpy as np
import pandas as pd

# Yield of each tranche
def get_tranche_yields(
    yield_curve: pd.DataFrame,
    tenor: int
) -> np.ndarray:

    """
    Yield locked in by each tranche on the date it was invested.

    Description:
        One tranche is invested every 12 months at the target tenor, so the
        tranche that is k years old earns the yield of k * 12 months ago.
        Tenors between two points of the curve are linearly interpolated.

    Args:
        yield_curve (pd.DataFrame)  : Yield curve per date with tenor labels such as "3M" or "5Y".
        tenor (int)                 : Target tenor in years, also the number of tranches.

    Returns:
        np.ndarray: Yield per tranche, newest tranche first.
    """

    tenors = [int(c[:-1]) / 12 if c.endswith("M") else int(c[:-1]) for c in yield_curve.columns]
    history = yield_curve.iloc[[-1 - 12 * k for k in range(tenor)]].values

    return np.array([np.interp(tenor, tenors, row) for row in history])

# Caterpillar table
def build_caterpillar(
    core_balance: float,
    tenor: int,
    yield_curve: pd.DataFrame,
    deposit_rate: float,
    wal_liability: float
) -> dict:

    """
    Build a caterpillar (rolling tranche) structural hedge.

    Description:
        The core balance is split into as many equal tranches as the tenor has
        years. One tranche matures every year and is reinvested at the target
        tenor, so in steady state the remaining maturities are 1, 2, ..., tenor
        and the average remaining maturity stays constant at
            avg_maturity = (tenor + 1) / 2
        Each tranche keeps the yield of its own investment date. Net interest
        income is the average tranche yield less the client deposit rate.

        When rates move by a shock, only the tranche that rolls each year
        reprices, so after k years the income has changed by
            delta_nii(k) = core_balance * shock * min(k, tenor) / tenor
        The client rate is held fixed here because core is by construction the
        share of the balance whose rate does not follow the market, (1 - beta).

    Args:
        core_balance (float)        : Core balance in MB.
        tenor (int)                 : Target tenor in years, also the number of tranches.
        yield_curve (pd.DataFrame)  : Yield curve history per tenor.
        deposit_rate (float)        : Current client deposit rate.
        wal_liability (float)       : Weighted average life of the core deposit (years).

    Returns:
        dict: {
            "tenor"           : int       — target tenor and number of tranches,
            "tranche_size"    : float     — MB per tranche,
            "avg_maturity"    : float     — average remaining maturity (years),
            "maturity_gap"    : float     — avg_maturity - wal_liability,
            "portfolio_yield" : float     — average yield of the tranches,
            "nii_annual"      : float     — annual net interest income (MB),
            "schedule"        : DataFrame — invested date, remaining maturity, balance and yield per tranche,
            "nii_sensitivity" : DataFrame — change in annual NII by year (index) and shock (columns)
        }
    """

    tranche_size = core_balance / tenor
    yields = get_tranche_yields(yield_curve, tenor)
    portfolio_yield = float(yields.mean())
    avg_maturity = (tenor + 1) / 2

    schedule = pd.DataFrame(
        {
            "invested": [yield_curve.index[-1 - 12 * k].date() for k in range(tenor)],
            "remaining_years": [tenor - k for k in range(tenor)],
            "balance_mb": tranche_size,
            "yield": yields
        },
        index = pd.Index([f"T{k + 1}" for k in range(tenor)], name = "tranche")
    )

    years = np.arange(1, tenor + 1)
    nii_sensitivity = pd.DataFrame(
        {
            f"{shock * 10000:+.0f}bps": core_balance * shock * years / tenor
            for shock in [0.02, 0.01, -0.01, -0.02]
        },
        index = pd.Index(years, name = "year")
    )

    return {
        "tenor": int(tenor),
        "tranche_size": float(tranche_size),
        "avg_maturity": float(avg_maturity),
        "maturity_gap": float(avg_maturity - wal_liability),
        "portfolio_yield": portfolio_yield,
        "nii_annual": float(core_balance * (portfolio_yield - deposit_rate)),
        "schedule": schedule,
        "nii_sensitivity": nii_sensitivity
    }

# Select the tenor
def select_caterpillar(
    core_balance: float,
    yield_curve: pd.DataFrame,
    deposit_rate: float,
    wal_liability: float,
    tenor_options: list
) -> dict:

    """
    Select the longest caterpillar that does not outlast the core deposit.

    Description:
        Every candidate tenor is built, and the chosen one has the longest
        average remaining maturity that does not exceed the weighted average
        life of the core deposit:
            max avg_maturity   subject to   avg_maturity <= wal_liability
        Assets that outlast the deposit would have to be refinanced at an
        unknown rate, so the maturity gap is kept at or below zero.

    Args:
        core_balance (float)        : Core balance in MB.
        yield_curve (pd.DataFrame)  : Yield curve history per tenor.
        deposit_rate (float)        : Current client deposit rate.
        wal_liability (float)       : Weighted average life of the core deposit (years).
        tenor_options (list)        : Candidate tenors in whole years.

    Returns:
        dict: {
            "best" : dict      — output from build_caterpillar() for the chosen tenor,
            "grid" : DataFrame — avg_maturity, maturity_gap, yield, net NII and eligibility per tenor
        }
    """

    candidates = {
        tenor: build_caterpillar(core_balance, tenor, yield_curve, deposit_rate, wal_liability)
        for tenor in tenor_options
    }
    grid = pd.DataFrame(
        {
            tenor: {
                "avg_maturity": c["avg_maturity"],
                "maturity_gap": c["maturity_gap"],
                "portfolio_yield": c["portfolio_yield"],
                "nii_annual": c["nii_annual"]
            }
            for tenor, c in candidates.items()
        }
    ).T.rename_axis("tenor")
    grid["eligible"] = grid["maturity_gap"] <= 0
    if not grid["eligible"].any():
        raise ValueError("No candidate tenor is short enough for the liability WAL.")

    return {
        "best": candidates[grid.loc[grid["eligible"], "avg_maturity"].idxmax()],
        "grid": grid
    }

# Hedge effectiveness
def compute_hedge_effect(
    caterpillar: dict,
    profile: dict,
    core_balance: float,
    r0: float,
    shocks: list
) -> pd.DataFrame:

    """
    Change in economic value of the core deposit with and without the hedge.

    Description:
        The core deposit and the tranches are both represented by their principal
        cash flows and discounted on a flat curve:
            PV(s) = sum_i CF_i * exp(-(r0 + s) * t_i)
        A rise in rates lowers the present value of the deposit, a gain for the
        bank, and lowers the value of the tranches, a loss. Unhedged means that
        the core balance is held in overnight assets, whose value does not move:
            unhedged = -(PV_deposit(s) - PV_deposit(0))
            hedged   = unhedged + (PV_tranches(s) - PV_tranches(0))

    Args:
        caterpillar (dict)      : Output from build_caterpillar().
        profile (dict)          : Output from build_runoff_profile().
        core_balance (float)    : Core balance in MB.
        r0 (float)              : Current market rate used for discounting.
        shocks (list)           : Parallel rate shocks, e.g. [0.02, -0.02].

    Returns:
        pd.DataFrame: Indexed by shock with columns deposit_gain, asset_gain and net
            (Gains to the bank in MB; deposit_gain is the unhedged result).
    """

    n = len(profile["cash_flows"])
    t_liab = np.append(np.arange(1, n + 1), n) / 12
    cf_liab = np.append(profile["cash_flows"], profile["residual"]) * core_balance
    t_asset = caterpillar["schedule"]["remaining_years"].values
    cf_asset = caterpillar["schedule"]["balance_mb"].values

    def change(cf, t, shock):
        return float(np.sum(cf * (np.exp(-(r0 + shock) * t) - np.exp(-r0 * t))))

    table = pd.DataFrame(
        {
            f"{shock * 10000:+.0f}bps": {
                "deposit_gain": -change(cf_liab, t_liab, shock),
                "asset_gain": change(cf_asset, t_asset, shock)
            }
            for shock in shocks
        }
    ).T
    table["net"] = table["deposit_gain"] + table["asset_gain"]

    return table
