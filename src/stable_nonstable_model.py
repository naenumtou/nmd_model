import numpy as np
import pandas as pd

from scipy import stats

# Volume-at-Risk
def estimate_volume_at_risk(
    balance: pd.Series,
    horizon: int = 12,
    confidence: float = 0.99
) -> dict:

    """
    Estimate the stable portion of NMD balance with a Volume-at-Risk approach.

    Description:
        Monthly log changes of the balance are assumed to be i.i.d. normal,
        so the balance follows a geometric Brownian motion:
            ln(B_t / B_{t-1}) ~ N(mu, sigma^2)
        Over a horizon of H months the log change is N(H * mu, H * sigma^2),
        and the worst balance change at the given confidence level is:
            shock = exp(H * mu + z * sigma * sqrt(H)) - 1,   z = Phi^-1(1 - confidence)
        The stable portion is the share of balance that remains even after
        this worst-case outflow:
            stable_pct = 1 + shock,   non_stable_pct = -shock
        The sqrt(H) scaling relies on monthly changes being serially
        uncorrelated, so the lag-1 autocorrelation is reported as a check.

    Args:
        balance (pd.Series) : Monthly deposit balance indexed by date.
        horizon (int)       : Horizon in months (Default: 12).
        confidence (float)  : Confidence level of the worst-case outflow (Default: 0.99).

    Returns:
        dict: {
            "mu"                 : float  — mean monthly log change,
            "sigma"              : float  — std of monthly log changes,
            "autocorr"           : float  — lag-1 autocorrelation of monthly log changes,
            "horizon"            : int    — horizon in months,
            "confidence"         : float  — confidence level,
            "z"                  : float  — standard normal quantile used,
            "shock"              : float  — worst balance change over the horizon (negative),
            "stable_pct"         : float  — stable share of balance,
            "non_stable_pct"     : float  — non-stable share of balance,
            "balance_latest"     : float  — latest balance,
            "stable_balance"     : float  — stable amount of the latest balance,
            "non_stable_balance" : float  — non-stable amount of the latest balance,
            "log_change"         : Series — monthly log changes
        }
    """

    log_change = np.log(balance).diff().dropna()
    mu = float(log_change.mean())
    sigma = float(log_change.std(ddof = 1))
    z = float(stats.norm.ppf(1 - confidence))

    shock = float(np.exp(horizon * mu + z * sigma * np.sqrt(horizon)) - 1)
    stable_pct = 1 + shock
    balance_latest = float(balance.iloc[-1])

    return {
        "mu": mu,
        "sigma": sigma,
        "autocorr": float(log_change.autocorr(lag = 1)),
        "horizon": int(horizon),
        "confidence": float(confidence),
        "z": z,
        "shock": shock,
        "stable_pct": float(stable_pct),
        "non_stable_pct": float(-shock),
        "balance_latest": balance_latest,
        "stable_balance": balance_latest * stable_pct,
        "non_stable_balance": balance_latest * -shock,
        "log_change": log_change
    }

# Backtest
def backtest_volume_at_risk(
    balance: pd.Series,
    var_result: dict
) -> dict:

    """
    Backtest the Volume-at-Risk shock against observed balance changes.

    Description:
        Computes every observed H-month balance change in the sample,
            change_t = B_t / B_{t-H} - 1
        and counts how often it falls below the Volume-at-Risk shock (a breach).
        With a correct model the breach rate should be close to 1 - confidence.
        Windows overlap month by month, so consecutive changes are correlated
        and the breach count is indicative rather than a formal test.

    Args:
        balance (pd.Series) : Monthly deposit balance indexed by date.
        var_result (dict)   : Output from estimate_volume_at_risk().

    Returns:
        dict: {
            "change"        : Series — observed H-month balance changes,
            "worst_change"  : float  — worst observed H-month change,
            "worst_date"    : Timestamp — end date of the worst window,
            "n_windows"     : int    — number of H-month windows,
            "n_breaches"    : int    — number of windows below the shock,
            "breach_rate"   : float  — observed breach rate,
            "expected_rate" : float  — expected breach rate (1 - confidence)
        }
    """

    horizon = var_result["horizon"]
    change = (balance / balance.shift(horizon) - 1).dropna()
    breaches = change < var_result["shock"]

    return {
        "change": change,
        "worst_change": float(change.min()),
        "worst_date": change.idxmin(),
        "n_windows": int(len(change)),
        "n_breaches": int(breaches.sum()),
        "breach_rate": float(breaches.mean()),
        "expected_rate": float(1 - var_result["confidence"])
    }
