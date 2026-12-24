import numpy as np
import pandas as pd

# Change in NII
def build_nii_table(
    allocation: pd.Series,
    n_tranches: int,
    deposit_balance: float,
    deposit_params: dict,
    r0: float,
    shocks: list,
    n_years: int = 3,
    tenor_floating: float = 0.5,
    tenor_liquidity: float = 0.25
) -> pd.DataFrame:

    """
    Change in annual net interest income after a parallel rate shock.

    Description:
        Assets reprice as they mature and the balance sheet is held constant.
        Floating and liquidity assets mature evenly over their tenor. One
        caterpillar tranche matures at the end of each year, so none reprices
        during the first year.

        The deposit rate follows the threshold model with the market rate held
        at r0 (base) and r0 + shock:
            d_t = max(d_{t-1} + lambda_t * (beta * r - g - d_{t-1}), 0.001)
        and the change in deposit cost is the balance times the difference
        between the two paths.

    Args:
        allocation (pd.Series)          : MB per strategy (caterpillar, floating, liquidity).
        n_tranches (int)                : Number of caterpillar tranches.
        deposit_balance (float)         : Total deposit balance in MB.
        deposit_params (dict)           : Deposit rate parameters from calibrate_all().
        r0 (float)                      : Current market rate.
        shocks (list)                   : Parallel shocks, e.g. [0.02, -0.02].
        n_years (int)                   : Number of years shown (Default: 3).
        tenor_floating (float)          : Tenor of floating assets in years (Default: 0.5).
        tenor_liquidity (float)         : Tenor of liquid assets in years (Default: 0.25).

    Returns:
        pd.DataFrame: Indexed by (shock, year) with columns assets, deposits and net
            (Change in annual income in MB; a higher deposit cost is negative).
    """

    def deposit_path(rate):
        path = []
        d = deposit_params["d0"]
        for _ in range(12 * n_years):
            gap = deposit_params["beta"] * rate - deposit_params["g"] - d
            lam = deposit_params["lambda_up"] if gap > 0 else deposit_params["lambda_down"]
            d = max(d + lam * gap, 0.001)
            path.append(d)
        return np.array(path)

    mid_month = (np.arange(12 * n_years) + 0.5) / 12
    repriced = (
        allocation["floating"] * np.minimum(mid_month / tenor_floating, 1)
        + allocation["liquidity"] * np.minimum(mid_month / tenor_liquidity, 1)
        + allocation["caterpillar"] * np.minimum(np.floor(mid_month) / n_tranches, 1)
    )

    rows = {}
    for shock in shocks:
        cost = deposit_balance * (deposit_path(r0 + shock) - deposit_path(r0))
        for year in range(1, n_years + 1):
            window = slice(12 * (year - 1), 12 * year)
            assets = float(np.mean(repriced[window]) * shock)
            deposits = -float(np.mean(cost[window]))
            rows[(f"{shock * 10000:+.0f}bps", year)] = {
                "assets": assets, "deposits": deposits, "net": assets + deposits
            }

    table = pd.DataFrame(rows).T
    table.index.names = ["shock", "year"]

    return table

# Repricing gap
def build_repricing_gap(
    allocation: pd.Series,
    caterpillar: dict,
    core_buckets: pd.DataFrame,
    non_core_balance: float
) -> pd.DataFrame:

    """
    Repricing gap between assets and deposits per time bucket.

    Description:
        Gap = assets repricing in the bucket - deposits repricing in the bucket.
        - Deposits: non-core overnight, core by its behavioural runoff profile.
        - Assets: liquidity in 1-3M, floating in 3-6M, caterpillar tranches by
          their remaining maturity.
        Assets and deposits have the same total, so the cumulative gap ends at zero.

    Args:
        allocation (pd.Series)          : MB per strategy (caterpillar, floating, liquidity).
        caterpillar (dict)              : Output from build_caterpillar().
        core_buckets (pd.DataFrame)     : Output from build_irrbb_buckets().
        non_core_balance (float)        : Non-core balance in MB.

    Returns:
        pd.DataFrame: Indexed by bucket with columns assets, deposits, gap, cumulative_gap.
    """

    table = pd.DataFrame(0.0, index = ["Overnight"] + core_buckets.index.tolist(), columns = ["assets", "deposits"])
    table.index.name = "bucket"

    # Deposits
    table.loc["Overnight", "deposits"] = non_core_balance
    table.loc[core_buckets.index, "deposits"] = core_buckets["balance_mb"]

    # Assets
    table.loc["1-3M", "assets"] = allocation["liquidity"]
    table.loc["3-6M", "assets"] = allocation["floating"]
    tranche = allocation["caterpillar"] / caterpillar["tenor"]
    labels = {1: "6-12M", 2: "1-2Y", 3: "2-3Y", 4: "3-4Y", 5: "4-5Y"}
    for remaining in caterpillar["schedule"]["remaining_years"]:
        table.loc[labels.get(remaining, "5Y+"), "assets"] += tranche

    table["gap"] = table["assets"] - table["deposits"]
    table["cumulative_gap"] = table["gap"].cumsum()

    return table
