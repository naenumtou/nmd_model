import numpy as np
import pandas as pd

from scipy.optimize import linprog

from src.rate_scenarios import compute_value_change

# LCR outflow
def compute_lcr_outflow(
    core_balance: float,
    non_core_balance: float,
    stable_share: float = 0.75,
    outflow_stable: float = 0.05,
    outflow_less_stable: float = 0.10,
    outflow_non_core: float = 0.25
) -> dict:

    """
    30-day stressed outflow of the deposits under the Liquidity Coverage Ratio.

    Description:
        outflow = core * [stable_share * 5% + (1 - stable_share) * 10%] + non_core * 25%
        LCR = liquid assets / outflow, so the liquid assets needed for an LCR of
        100% equal the outflow. No inflows are recognised.

    Args:
        core_balance (float)            : Core balance in MB.
        non_core_balance (float)        : Non-core balance in MB.
        stable_share (float)            : Share of core classified as stable retail (Default: 0.75).
        outflow_stable (float)          : Outflow rate of stable retail deposits (Default: 0.05).
        outflow_less_stable (float)     : Outflow rate of less stable retail deposits (Default: 0.10).
        outflow_non_core (float)        : Outflow rate of non-core deposits (Default: 0.25).

    Returns:
        dict: {
            "core"      : float — outflow from core (MB),
            "non_core"  : float — outflow from non-core (MB),
            "total"     : float — total outflow (MB)
        }
    """

    core = core_balance * (stable_share * outflow_stable + (1 - stable_share) * outflow_less_stable)
    non_core = non_core_balance * outflow_non_core

    return {"core": float(core), "non_core": float(non_core), "total": float(core + non_core)}

# NSFR
def compute_nsfr(
    core_balance: float,
    non_core_balance: float,
    allocation: pd.Series,
    stable_share: float = 0.75,
    asf_factors: tuple = (0.95, 0.90, 0.50),
    rsf_factors: dict = None
) -> dict:

    """
    Net Stable Funding Ratio of the deposit book.

    Description:
        NSFR = available stable funding / required stable funding
        Available: stable retail 95%, less stable retail 90%, non-core 50%.
        Required: caterpillar 85%, floating 50%, liquidity 5%. The 85% factor
        treats the caterpillar as loans; government bonds would need far less.

    Args:
        core_balance (float)        : Core balance in MB.
        non_core_balance (float)    : Non-core balance in MB.
        allocation (pd.Series)      : MB per strategy (caterpillar, floating, liquidity).
        stable_share (float)        : Share of core classified as stable retail (Default: 0.75).
        asf_factors (tuple)         : Factors for stable, less stable and non-core deposits (Default: (0.95, 0.90, 0.50)).
        rsf_factors (dict)          : Factor per strategy (Default: 0.85 / 0.50 / 0.05).

    Returns:
        dict: {
            "available" : float — available stable funding (MB),
            "required"  : float — required stable funding (MB),
            "ratio"     : float — NSFR
        }
    """

    rsf_factors = rsf_factors or {"caterpillar": 0.85, "floating": 0.50, "liquidity": 0.05}
    available = (
        core_balance * (stable_share * asf_factors[0] + (1 - stable_share) * asf_factors[1])
        + non_core_balance * asf_factors[2]
    )
    required = float((allocation * pd.Series(rsf_factors)).sum())

    return {"available": float(available), "required": required, "ratio": float(available / required)}

# Rate sensitivity of each strategy
def compute_strategy_sensitivity(
    caterpillar: dict,
    r0: float,
    shocks: dict,
    tenor_floating: float = 0.5,
    tenor_liquidity: float = 0.25
) -> pd.DataFrame:

    """
    Change in value of 1 MB invested in each strategy under each rate scenario.

    Description:
        The caterpillar is represented by its tranches, one per remaining year.
        Floating and liquidity assets are represented by one cash flow at their
        repricing tenor.

    Args:
        caterpillar (dict)          : Output from build_caterpillar().
        r0 (float)                  : Current market rate.
        shocks (dict)               : Output from build_rate_shocks().
        tenor_floating (float)      : Repricing tenor of floating assets in years (Default: 0.5).
        tenor_liquidity (float)     : Repricing tenor of liquid assets in years (Default: 0.25).

    Returns:
        pd.DataFrame: Change in value per MB, index = scenario, one column per strategy.
    """

    remaining = caterpillar["schedule"]["remaining_years"].values

    return pd.DataFrame(
        {
            "caterpillar": compute_value_change(remaining, np.full(len(remaining), 1 / len(remaining)), r0, shocks),
            "floating": compute_value_change([tenor_floating], np.ones(1), r0, shocks),
            "liquidity": compute_value_change([tenor_liquidity], np.ones(1), r0, shocks)
        }
    )

# Optimal allocation
def optimise_allocation(
    yields: pd.Series,
    deposit_rate: float,
    core_balance: float,
    non_core_balance: float,
    min_liquidity: float,
    sensitivity: pd.DataFrame,
    deposit_change: pd.Series,
    eve_limit: float
) -> dict:

    """
    Allocate the whole deposit across three strategies to maximise net interest income.

    Description:
        Decision variables are the MB invested in each strategy, x_i:
            Maximise   sum_i x_i * y_i - D * d
            Subject to sum_i x_i = D                                 (Balance sheet)
                       x_caterpillar <= core                         (Only core funds long assets)
                       x_liquidity >= min_liquidity                  (LCR of at least 100%)
                       change in EVE >= -eve_limit in every scenario
        where the change in EVE is the change in value of the assets less the
        change in value of the deposit. Objective and constraints are linear, so
        the problem is solved exactly by linear programming.

    Args:
        yields (pd.Series)              : Yield per strategy (caterpillar, floating, liquidity).
        deposit_rate (float)            : Current client deposit rate.
        core_balance (float)            : Core balance in MB.
        non_core_balance (float)        : Non-core balance in MB.
        min_liquidity (float)           : Minimum liquid assets in MB.
        sensitivity (pd.DataFrame)      : Output from compute_strategy_sensitivity().
        deposit_change (pd.Series)      : Change in value of the deposit per scenario (MB).
        eve_limit (float)               : Largest accepted loss of economic value in MB.

    Returns:
        dict: {
            "allocation" : Series — MB per strategy,
            "nii_net"    : float  — net interest income per year (MB),
            "delta_eve"  : Series — change in EVE per scenario (MB)
        }
    """

    total = core_balance + non_core_balance
    result = linprog(
        c = -yields.values,
        A_ub = -sensitivity[yields.index].values,
        b_ub = eve_limit - deposit_change.loc[sensitivity.index].values,
        A_eq = np.ones((1, len(yields))),
        b_eq = [total],
        bounds = [(0, core_balance), (0, None), (min_liquidity, None)],
        method = "highs"
    )
    if not result.success:
        raise RuntimeError(f"No feasible allocation: {result.message}")

    allocation = pd.Series(result.x, index = yields.index, name = "allocation_mb")

    return {
        "allocation": allocation,
        "nii_net": float(allocation @ yields - total * deposit_rate),
        "delta_eve": sensitivity[yields.index] @ allocation - deposit_change
    }

# Trade-off table
def build_hedge_tradeoff(
    shares: list,
    yields: pd.Series,
    deposit_rate: float,
    core_balance: float,
    non_core_balance: float,
    min_liquidity: float,
    sensitivity: pd.DataFrame,
    deposit_change: pd.Series
) -> pd.DataFrame:

    """
    Net interest income and EVE risk for different sizes of the caterpillar.

    Description:
        The caterpillar is set to a share of the core balance, liquid assets are
        held at the minimum and the rest is floating. This shows what the hedge
        does to income and risk at the same time.

    Args:
        shares (list)                   : Caterpillar as a share of core, e.g. [0, 0.5, 1].
        yields (pd.Series)              : Yield per strategy (caterpillar, floating, liquidity).
        deposit_rate (float)            : Current client deposit rate.
        core_balance (float)            : Core balance in MB.
        non_core_balance (float)        : Non-core balance in MB.
        min_liquidity (float)           : Minimum liquid assets in MB.
        sensitivity (pd.DataFrame)      : Output from compute_strategy_sensitivity().
        deposit_change (pd.Series)      : Change in value of the deposit per scenario (MB).

    Returns:
        pd.DataFrame: Indexed by share of core with columns caterpillar_mb, nii_net,
            worst_delta_eve and worst_scenario.
    """

    total = core_balance + non_core_balance
    rows = {}
    for share in shares:
        cat = share * core_balance
        x = pd.Series({"caterpillar": cat, "floating": total - cat - min_liquidity, "liquidity": min_liquidity})
        delta = sensitivity[x.index] @ x - deposit_change
        rows[share] = {
            "caterpillar_mb": cat,
            "nii_net": float(x @ yields[x.index] - total * deposit_rate),
            "worst_delta_eve": float(delta.min()),
            "worst_scenario": delta.idxmin()
        }

    return pd.DataFrame(rows).T.rename_axis("share_of_core").infer_objects()
