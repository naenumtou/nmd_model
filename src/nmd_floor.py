import numpy as np
import pandas as pd

from scipy.stats import norm

# Rate distribution
def build_rate_distribution(
    rate_params: dict,
    n_months: int = 60,
    rate_shock: float = 0.0
) -> dict:

    """
    Mean and standard deviation of the future market rate under the AR(1) model.

    Description:
        With r_t = mu + phi * (r_{t-1} - mu) + e_t the rate t months ahead is
        normally distributed with
            F_t = mu + phi^t * (r0 - mu)
            s_t = sigma_r * sqrt((1 - phi^(2t)) / (1 - phi^2))
        Because the rate mean-reverts, s_t levels off instead of growing with
        the square root of time. A shock shifts both r0 and mu, the same
        persistent parallel shift as in the economic theory model.

    Args:
        rate_params (dict)      : Rate parameters {mu, phi, sigma_r, r0} from calibrate_all().
        n_months (int)          : Horizon in months (Default: 60).
        rate_shock (float)      : Parallel shift of the market rate (Default: 0).

    Returns:
        dict: {
            "mean"  : np.ndarray — expected market rate per month,
            "std"   : np.ndarray — standard deviation per month,
            "r0"    : float      — shocked current rate
        }
    """

    t = np.arange(1, n_months + 1)
    mu = rate_params["mu"] + rate_shock
    r0 = rate_params["r0"] + rate_shock
    phi = rate_params["phi"]

    return {
        "mean": mu + phi ** t * (r0 - mu),
        "std": rate_params["sigma_r"] * np.sqrt((1 - phi ** (2 * t)) / (1 - phi ** 2)),
        "r0": float(r0)
    }

# Price the NMD floor
def price_nmd_floor(
    balance_profile: np.ndarray,
    rate_params: dict,
    deposit_params: dict,
    floor_rate: float = 0.001,
    rate_shock: float = 0.0
) -> dict:

    """
    Price the floor on the client deposit rate as a sum of Bachelier floorlets.

    Description:
        Without a floor the deposit rate would settle at beta * r_t - g. The bank
        pays at least the floor rate, so the extra cost per month is
            D_t * max(floor_rate - (beta * r_t - g), 0) / 12
            = D_t * beta * max(K - r_t, 0) / 12,   K = (floor_rate + g) / beta
        K is the floor expressed as a strike on the market rate. With r_t normal,
        mean F_t and standard deviation s_t, each floorlet is a Bachelier put:
            E[max(K - r_t, 0)] = (K - F_t) * N(-d) + s_t * n(d),   d = (F_t - K) / s_t

        The depositor holds the option, so the value is a cost to the bank.
        The gradual adjustment of the deposit rate is ignored, i.e. the deposit
        rate is taken at its long-run equilibrium.

    Args:
        balance_profile (np.ndarray)    : Core balance at start of each month (MB).
        rate_params (dict)              : Rate parameters from calibrate_all().
        deposit_params (dict)           : Deposit rate parameters {beta, g} from calibrate_all().
        floor_rate (float)              : Minimum client deposit rate (Default: 0.001).
        rate_shock (float)              : Parallel shift of the market rate (Default: 0).

    Returns:
        dict: {
            "floor_value"     : float      — cost of the floor (MB),
            "floorlet_values" : np.ndarray — cost per month (MB),
            "strike"          : float      — floor as a strike on the market rate,
            "pct_of_core"     : float      — cost as a share of the core balance
        }
    """

    n_months = len(balance_profile)
    dist = build_rate_distribution(rate_params, n_months, rate_shock)
    beta = deposit_params["beta"]
    strike = (floor_rate + deposit_params["g"]) / beta

    d = (dist["mean"] - strike) / dist["std"]
    payoff = (strike - dist["mean"]) * norm.cdf(-d) + dist["std"] * norm.pdf(d)
    discount = np.exp(-dist["r0"] * np.arange(1, n_months + 1) / 12)
    floorlets = balance_profile * beta * payoff / 12 * discount

    return {
        "floor_value": float(floorlets.sum()),
        "floorlet_values": floorlets,
        "strike": float(strike),
        "pct_of_core": float(floorlets.sum() / balance_profile[0])
    }

# Floor per rate scenario
def build_floor_table(
    balance_profile: np.ndarray,
    rate_params: dict,
    deposit_params: dict,
    floor_rate: float,
    shocks: list,
    bump: float = 0.0001
) -> pd.DataFrame:

    """
    Cost and sensitivities of the floor under parallel rate shifts.

    Description:
        For each shift the floor is repriced and two sensitivities are computed
        by central difference with a 1 bp bump:
            Delta : change in cost per 1 bp rise of the market rate
            Vega  : change in cost per 1 bp rise of the annualised rate volatility,
                    sigma_n = sigma_r * sqrt(12)

    Args:
        balance_profile (np.ndarray)    : Core balance at start of each month (MB).
        rate_params (dict)              : Rate parameters from calibrate_all().
        deposit_params (dict)           : Deposit rate parameters from calibrate_all().
        floor_rate (float)              : Minimum client deposit rate.
        shocks (list)                   : Parallel shifts of the market rate, e.g. [0, -0.01, -0.02].
        bump (float)                    : Bump size (Default: 0.0001).

    Returns:
        pd.DataFrame: Indexed by shift in bps with columns market_rate, floor_value,
            pct_of_core, delta_per_bp, vega_per_bp.
    """

    def cost(shock, params):
        return price_nmd_floor(balance_profile, params, deposit_params, floor_rate, shock)["floor_value"]

    vol_up = {**rate_params, "sigma_r": rate_params["sigma_r"] + bump / np.sqrt(12)}
    vol_down = {**rate_params, "sigma_r": rate_params["sigma_r"] - bump / np.sqrt(12)}

    rows = {}
    for shock in shocks:
        value = cost(shock, rate_params)
        rows[f"{shock * 10000:+.0f}" if shock != 0 else "0"] = {
            "market_rate": rate_params["r0"] + shock,
            "floor_value": value,
            "pct_of_core": value / balance_profile[0],
            "delta_per_bp": (cost(shock + bump, rate_params) - cost(shock - bump, rate_params)) / 2,
            "vega_per_bp": (cost(shock, vol_up) - cost(shock, vol_down)) / 2
        }

    return pd.DataFrame(rows).T.rename_axis("shift_bps")
