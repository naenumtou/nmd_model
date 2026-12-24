import numpy as np
import pandas as pd

# Interest rate shock scenarios
def build_rate_shocks(
    parallel: float = 0.020,
    short: float = 0.030,
    long: float = 0.015
) -> dict:

    """
    Build the six interest rate shock scenarios of the IRRBB standard.

    Description:
        Each scenario is a shift of the zero curve as a function of the time to
        cash flow t (years):
            Parallel up / down : +/- parallel
            Short up / down    : +/- S(t),  S(t) = short * exp(-t / 4)
            Steepener          : -0.65 * S(t) + 0.9 * L(t)
            Flattener          : +0.80 * S(t) - 0.6 * L(t)
        with L(t) = long * (1 - exp(-t / 4)).

        The standard has no shock sizes for THB. The defaults are the USD sizes
        of the original calibration (200 / 300 / 150 bps), used as an illustration.

    Args:
        parallel (float)    : Size of the parallel shock (Default: 0.020).
        short (float)       : Size of the short rate shock (Default: 0.030).
        long (float)        : Size of the long rate shock (Default: 0.015).

    Returns:
        dict: Scenario name mapped to a function that returns the shift for an array of times.
    """

    def s(t):
        return short * np.exp(-np.asarray(t) / 4)

    def l(t):
        return long * (1 - np.exp(-np.asarray(t) / 4))

    return {
        "Parallel up": lambda t: np.full(np.shape(t), parallel),
        "Parallel down": lambda t: np.full(np.shape(t), -parallel),
        "Steepener": lambda t: -0.65 * s(t) + 0.9 * l(t),
        "Flattener": lambda t: 0.8 * s(t) - 0.6 * l(t),
        "Short rate up": lambda t: s(t),
        "Short rate down": lambda t: -s(t)
    }

# Change in present value
def compute_value_change(
    times: np.ndarray,
    cash_flows: np.ndarray,
    r0: float,
    shocks: dict
) -> pd.Series:

    """
    Change in present value of a set of cash flows under each rate scenario.

    Description:
        The base curve is flat at r0 with continuous compounding:
            change = sum_i CF_i * [exp(-(r0 + shift(t_i)) * t_i) - exp(-r0 * t_i)]

    Args:
        times (np.ndarray)          : Time to each cash flow in years.
        cash_flows (np.ndarray)     : Cash flows (MB).
        r0 (float)                  : Current market rate.
        shocks (dict)               : Output from build_rate_shocks().

    Returns:
        pd.Series: Change in present value (MB) indexed by scenario.
    """

    times = np.asarray(times, dtype = float)
    base = np.exp(-r0 * times)

    return pd.Series(
        {
            name: float(np.sum(cash_flows * (np.exp(-(r0 + shift(times)) * times) - base)))
            for name, shift in shocks.items()
        }
    )

# Cash flows of the core deposit
def get_core_cash_flows(
    profile: dict,
    core_balance: float
) -> dict:

    """
    Principal cash flows of the core deposit from its runoff profile.

    Description:
        Monthly runoff over the horizon, with the balance still on book at the
        end slotted at the horizon.

    Args:
        profile (dict)          : Output from build_runoff_profile().
        core_balance (float)    : Core balance in MB.

    Returns:
        dict: {
            "times"      : np.ndarray — time to each cash flow in years,
            "cash_flows" : np.ndarray — cash flows (MB)
        }
    """

    n = len(profile["cash_flows"])

    return {
        "times": np.append(np.arange(1, n + 1), n) / 12,
        "cash_flows": np.append(profile["cash_flows"], profile["residual"]) * core_balance
    }
