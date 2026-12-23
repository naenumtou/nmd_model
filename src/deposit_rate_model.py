import numpy as np
import pandas as pd

from scipy import stats
from scipy.optimize import least_squares

# One-step prediction of the threshold model
def threshold_one_step(
    params: np.ndarray,
    deposit_rate: np.ndarray,
    market_rate: np.ndarray
) -> np.ndarray:

    """
    One-step-ahead prediction of the asymmetric threshold deposit rate model.

    Description:
        The bank moves its deposit rate a fraction lambda of the way toward the
        long-run equilibrium every month:
            d*_t = beta * r_t - g
            gap_t = d*_t - d_{t-1}
            d_t = d_{t-1} + lambda_t * gap_t
        where lambda_t = lambda_up if gap_t > 0 (market rates above equilibrium,
        bank should raise) and lambda_down if gap_t < 0 (bank should cut).

    Args:
        params (np.ndarray)         : Parameters [beta, g, lambda_up, lambda_down].
        deposit_rate (np.ndarray)   : Observed deposit rate series.
        market_rate (np.ndarray)    : Market rate series.

    Returns:
        np.ndarray: Predicted deposit rate for t = 1, ..., n - 1.
    """

    beta, g, lambda_up, lambda_down = params
    d_prev = deposit_rate[:-1]
    gap = beta * market_rate[1:] - g - d_prev
    lam = np.where(gap > 0, lambda_up, lambda_down)

    return d_prev + lam * gap

# Threshold model estimation
def fit_threshold_model(
    deposit_rate: pd.Series,
    market_rate: pd.Series,
    initial: list = None
) -> dict:

    """
    Jointly estimate the asymmetric threshold (partial adjustment) deposit rate model.

    Description:
        All four parameters are estimated together by non-linear least squares
        on the one-step-ahead prediction error:
            d_t = d_{t-1} + lambda_t * (beta * r_t - g - d_{t-1}) + e_t
        - beta        : long-run pass-through of market rates to the deposit rate
        - g           : bank spread retained in equilibrium
        - lambda_up   : monthly adjustment speed when the deposit rate is below equilibrium
        - lambda_down : monthly adjustment speed when the deposit rate is above equilibrium

        Estimating beta jointly with the adjustment speeds avoids the downward
        bias of a static levels regression d_t = alpha + beta * r_t, which
        ignores that the deposit rate only catches up with the market gradually.

        Standard errors come from the Jacobian at the optimum,
            Cov = s^2 * (J'J)^-1,   s^2 = SSE / (n - k)
        The asymmetry is tested with a Wald test of lambda_up = lambda_down.
        The half-life of a gap is ln(0.5) / ln(1 - lambda) months.

    Args:
        deposit_rate (pd.Series)    : Client deposit rate indexed by date.
        market_rate (pd.Series)     : Market rate indexed by date.
        initial (list)              : Starting values [beta, g, lambda_up, lambda_down] (Default: [0.2, 0.0, 0.2, 0.2]).

    Returns:
        dict: {
            "beta"             : float  — long-run pass-through,
            "g"                : float  — equilibrium bank spread,
            "lambda_up"        : float  — adjustment speed below equilibrium,
            "lambda_down"      : float  — adjustment speed above equilibrium,
            "summary"          : DataFrame — estimate, std_error, t_stat, p_value per parameter,
            "half_life_up"     : float  — half-life of a gap in months (rate rise),
            "half_life_down"   : float  — half-life of a gap in months (rate cut),
            "wald_stat"        : float  — Wald statistic for lambda_up = lambda_down,
            "wald_pvalue"      : float  — p-value of the Wald test,
            "rmse"             : float  — root mean squared one-step error,
            "r2"               : float  — R-squared of monthly deposit rate changes,
            "fitted"           : Series — one-step-ahead fitted deposit rate,
            "equilibrium"      : Series — long-run equilibrium beta * r_t - g,
            "regime"           : Series — "up" or "down" adjustment regime per month
        }
    """

    d = deposit_rate.values
    r = market_rate.values
    x0 = np.array(initial if initial is not None else [0.2, 0.0, 0.2, 0.2])

    res = least_squares(
        fun = lambda p: d[1:] - threshold_one_step(p, d, r),
        x0 = x0,
        bounds = ([0.0, -0.05, 0.01, 0.01], [1.0, 0.05, 1.0, 1.0])
    )
    params = res.x
    resid = res.fun

    # Standard errors from the Jacobian
    n, k = len(resid), len(params)
    s2 = np.sum(resid ** 2) / (n - k)
    cov = s2 * np.linalg.inv(res.jac.T @ res.jac)
    se = np.sqrt(np.diag(cov))
    tstat = params / se
    pvalue = 2 * (1 - stats.t.cdf(np.abs(tstat), df = n - k))

    # Wald test of symmetric adjustment
    diff = params[2] - params[3]
    var_diff = cov[2, 2] + cov[3, 3] - 2 * cov[2, 3]
    wald_stat = float(diff ** 2 / var_diff)
    wald_pvalue = float(1 - stats.chi2.cdf(wald_stat, df = 1))

    beta, g, lambda_up, lambda_down = params
    idx = deposit_rate.index[1:]
    fitted = pd.Series(threshold_one_step(params, d, r), index = idx)
    gap = beta * r[1:] - g - d[:-1]

    dd = np.diff(d)
    r2 = 1 - np.sum(resid ** 2) / np.sum((dd - dd.mean()) ** 2)

    names = ["beta", "g", "lambda_up", "lambda_down"]
    summary = pd.DataFrame(
        {
            "estimate": params,
            "std_error": se,
            "t_stat": tstat,
            "p_value": pvalue
        },
        index = names
    )

    return {
        "beta": float(beta),
        "g": float(g),
        "lambda_up": float(lambda_up),
        "lambda_down": float(lambda_down),
        "summary": summary,
        "half_life_up": float(np.log(0.5) / np.log(1 - lambda_up)),
        "half_life_down": float(np.log(0.5) / np.log(1 - lambda_down)),
        "wald_stat": wald_stat,
        "wald_pvalue": wald_pvalue,
        "rmse": float(np.sqrt(np.mean(resid ** 2))),
        "r2": float(r2),
        "fitted": fitted,
        "equilibrium": pd.Series(beta * market_rate.values - g, index = deposit_rate.index),
        "regime": pd.Series(np.where(gap > 0, "up", "down"), index = idx)
    }
