
import numpy as np
import pandas as pd
import warnings

from scipy import stats

warnings.simplefilter(action = "ignore", category = pd.errors.PerformanceWarning)

# Calibration
def calibrate_all(
    market_rate: pd.Series,
    deposit_rate: pd.Series,
    balance: pd.Series,
    cds_spread: pd.Series,
    threshold_model: dict
) -> dict:

    """
    Calibrate all four driver equations from historical data.

    Description:
        Estimates the parameters of each driver and builds the Cholesky factor
        of the residual correlations to preserve co-movement in simulation.

        Equations:
        1. Rate AR(1) on levels:  r_t = mu + phi * (r_{t-1} - mu) + e_r
        2. Deposit rate:          threshold model from the deposit rate notebook,
                                  d_t = d_{t-1} + lambda_t * (beta * r_t - g - d_{t-1}) + e_d
                                  with lambda_t = lambda_up if the gap > 0, lambda_down otherwise
        3. Volume:                dln(D_t) = phi_v + lam * (r_t - d_t) + theta * 1(CDS_t > 100)
                                             + s_q1 * 1(Jan-Mar) + s_q4 * 1(Oct-Dec) + e_v
        4. CDS log AR(1):         dln(CDS_t) = eta - rho * ln(CDS_{t-1}) + e_c

        The deposit rate parameters are taken as estimated; only the residual
        volatility is measured here.

    Args:
        market_rate (pd.Series)     : Market rate series.
        deposit_rate (pd.Series)    : Client deposit rate series.
        balance (pd.Series)         : Deposit balance series.
        cds_spread (pd.Series)      : CDS spread series (bps).
        threshold_model (dict)      : Output from fit_threshold_model().

    Returns:
        dict: {
            "rate"    : dict — {mu, phi, sigma_r, r0},
            "deposit" : dict — {beta, g, lambda_up, lambda_down, sigma_d, d0},
            "volume"  : dict — {phi, lam, theta, s_q1, s_q4, sigma_v, D0, last_month},
            "cds"     : dict — {eta, rho, sigma_c, cds0},
            "chol"    : np.ndarray — lower Cholesky factor of the residual correlations (4x4),
            "volume_summary" : DataFrame — estimate, std_error, t_stat, p_value of the volume equation
        }
    """

    r = market_rate.values
    d = deposit_rate.values
    D = balance.values
    cds = cds_spread.values
    month = market_rate.index.month.values

    # Rate AR(1) on levels
    Xr = np.column_stack([np.ones(len(r) - 1), r[:-1]])
    br = np.linalg.lstsq(Xr, r[1:], rcond = None)[0]
    phi_r = float(br[1])
    mu_r = float(br[0] / (1 - phi_r))
    eps_r = r[1:] - Xr @ br

    # Deposit rate: threshold model residuals
    beta, g = threshold_model["beta"], threshold_model["g"]
    lambda_up, lambda_down = threshold_model["lambda_up"], threshold_model["lambda_down"]
    gap = beta * r[1:] - g - d[:-1]
    lam = np.where(gap > 0, lambda_up, lambda_down)
    eps_d = d[1:] - (d[:-1] + lam * gap)

    # Volume
    dlogD = np.diff(np.log(D))
    Xv = np.column_stack(
        [
            np.ones(len(dlogD)),
            r[1:] - d[1:],
            (cds[1:] > 100).astype(float),
            (month[1:] <= 3).astype(float),
            (month[1:] >= 10).astype(float)
        ]
    )
    bv = np.linalg.lstsq(Xv, dlogD, rcond = None)[0]
    eps_v = dlogD - Xv @ bv

    # Standard errors of the volume equation
    dof = len(dlogD) - Xv.shape[1]
    se_v = np.sqrt(np.diag(np.linalg.inv(Xv.T @ Xv)) * np.sum(eps_v ** 2) / dof)
    t_v = bv / se_v
    volume_summary = pd.DataFrame(
        {
            "estimate": bv,
            "std_error": se_v,
            "t_stat": t_v,
            "p_value": 2 * (1 - stats.t.cdf(np.abs(t_v), df = dof))
        },
        index = ["phi", "lambda", "theta", "s_q1", "s_q4"]
    )

    # CDS log AR(1)
    lc = np.log(cds)
    dlc = np.diff(lc)
    Xc = np.column_stack([np.ones(len(dlc)), lc[:-1]])
    bc = np.linalg.lstsq(Xc, dlc, rcond = None)[0]
    eps_c = dlc - Xc @ bc

    # Cholesky from residuals (All aligned on t = 1, ..., n - 1)
    corr_mat = np.corrcoef(np.column_stack([eps_r, eps_d, eps_v, eps_c]).T)
    chol = np.linalg.cholesky(corr_mat)

    return {
        "rate": {"mu": mu_r, "phi": phi_r, "sigma_r": float(np.std(eps_r)), "r0": float(r[-1])},
        "deposit": {
            "beta": beta, "g": g, "lambda_up": lambda_up, "lambda_down": lambda_down,
            "sigma_d": float(np.std(eps_d)), "d0": float(d[-1])
        },
        "volume": {
            "phi": float(bv[0]), "lam": float(bv[1]), "theta": float(bv[2]),
            "s_q1": float(bv[3]), "s_q4": float(bv[4]),
            "sigma_v": float(np.std(eps_v)), "D0": float(D[-1]),
            "last_month": int(month[-1])
        },
        "cds": {
            "eta": float(bc[0]), "rho": float(-bc[1]),
            "sigma_c": float(np.std(eps_c)), "cds0": float(cds[-1])
        },
        "chol": chol,
        "volume_summary": volume_summary
    }

# Simulation
def simulate_paths(
    params: dict,
    n_paths: int = 1000,
    n_months: int = 60,
    rate_shock: float = 0.0,
    seed: int = 42
) -> dict:

    """
    Simulate Monte Carlo paths for all four NMD drivers.

    Description:
        Generates n_paths x n_months simulations using the calibrated equations:
        1. r_t   = mu' + phi * (r_{t-1} - mu') + e_r,  mu' = mu + shock, r_0 = r0 + shock
        2. d_t   = max(d_{t-1} + lambda_t * (beta * r_t - g - d_{t-1}) + e_d, 0.001)
        3. D_t   = D_{t-1} * exp(phi_v + lam * (r_t - d_t) + theta * 1(CDS_t > 100) + seasonal_t + e_v)
        4. CDS_t = exp(ln CDS_{t-1} + eta - rho * ln CDS_{t-1} + e_c)

        The rate shock moves both the starting rate and the long-run mean, so
        it is a persistent parallel shift rather than a jump that mean-reverts away.
        Correlated shocks: e = sigma * (chol @ z),  z ~ N(0, I_4), so each driver
        keeps its own volatility and the correlations match the calibration.
        Step 0 is the last observed month; step t is t calendar months later.

    Args:
        params (dict)       : Output from calibrate_all().
        n_paths (int)       : Number of simulation paths (Default: 1000).
        n_months (int)      : Horizon in months (Default: 60).
        rate_shock (float)  : Parallel shift of the market rate (Default: 0).
        seed (int)          : Random seed (Default: 42).

    Returns:
        dict: {
            "r"             : np.ndarray — rate paths (n_paths, n_months),
            "d"             : np.ndarray — deposit rate paths,
            "D"             : np.ndarray — balance paths,
            "cds"           : np.ndarray — CDS spread paths,
            "rate_shock"    : float      — shock applied
        }
    """

    rng = np.random.default_rng(seed)
    rp_ = params["rate"]
    dp_ = params["deposit"]
    vp_ = params["volume"]
    cp_ = params["cds"]
    chol = params["chol"]
    sigma = np.array([rp_["sigma_r"], dp_["sigma_d"], vp_["sigma_v"], cp_["sigma_c"]])

    # Calendar month of each simulated step for the seasonal effect
    cal_month = (vp_["last_month"] - 1 + np.arange(n_months)) % 12 + 1
    seasonal = np.where(cal_month <= 3, vp_["s_q1"], np.where(cal_month >= 10, vp_["s_q4"], 0.0))
    mu_r = rp_["mu"] + rate_shock

    r_paths = np.empty((n_paths, n_months))
    d_paths = np.empty((n_paths, n_months))
    D_paths = np.empty((n_paths, n_months))
    c_paths = np.empty((n_paths, n_months))

    for p in range(n_paths):
        z = rng.standard_normal((4, n_months))
        eps = (sigma[:, None] * (chol @ z)).T

        r_p = np.empty(n_months)
        d_p = np.empty(n_months)
        D_p = np.empty(n_months)
        c_p = np.empty(n_months)

        r_p[0] = rp_["r0"] + rate_shock
        d_p[0] = dp_["d0"]
        D_p[0] = vp_["D0"]
        c_p[0] = cp_["cds0"]

        for t in range(1, n_months):
            r_p[t] = mu_r + rp_["phi"] * (r_p[t - 1] - mu_r) + eps[t, 0]

            gap = dp_["beta"] * r_p[t] - dp_["g"] - d_p[t - 1]
            lam = dp_["lambda_up"] if gap > 0 else dp_["lambda_down"]
            d_p[t] = max(d_p[t - 1] + lam * gap + eps[t, 1], 0.001)

            lc_prev = np.log(c_p[t - 1])
            c_p[t] = np.exp(lc_prev + cp_["eta"] - cp_["rho"] * lc_prev + eps[t, 3])

            stress = 1.0 if c_p[t] > 100 else 0.0
            D_p[t] = D_p[t - 1] * np.exp(
                vp_["phi"] + vp_["lam"] * (r_p[t] - d_p[t]) + vp_["theta"] * stress + seasonal[t] + eps[t, 2]
            )

        r_paths[p] = r_p
        d_paths[p] = d_p
        D_paths[p] = D_p
        c_paths[p] = c_p

    return {
        "r": r_paths, "d": d_paths,
        "D": D_paths, "cds": c_paths,
        "rate_shock": rate_shock
    }

# EVE
def compute_eve(
    paths: dict,
    discount_method: str = "fixed"
) -> dict:

    """
    Compute Economic Value of NMD benefits from simulated paths.

    Description:
        The monthly benefit is the spread between the market rate earned on the
        funds and the rate paid to depositors:
            CF_t = D_t * (r_t - d_t) / 12
        Rates are annual and the cash flow is monthly, hence the division by 12.
        Under a rate shock r_t moves by the full shock while d_t follows only
        through the pass-through beta, so the spread itself responds to the shock.

        Two discount methods are supported:
        - fixed : flat curve at starting rate of the scenario (Default)
                  discount_t = (1 + r0/12)^t
        - path  : path-specific cumulative product
                  discount_t = prod(1 + r_s/12) for s=1..t

    Args:
        paths (dict)            : Output from simulate_paths().
        discount_method (str)   : "fixed" or "path" (default: "fixed").

    Returns:
        dict: {
            "eve"      : float      — mean PV of benefits,
            "pv_paths" : np.ndarray — PV per path,
            "cf_mean"  : np.ndarray — mean monthly cash flow,
            "pv_p5"    : float      — 5th percentile PV,
            "pv_p95"   : float      — 95th percentile PV
        }
    """

    r = paths["r"]
    d = paths["d"]
    D = paths["D"]

    # Monthly spread income
    cf = D * (r - d) / 12

    # Discount
    if discount_method == "fixed":
        r0 = float(r[:, 0].mean()) #Starting rate of scenario
        months = np.arange(1, r.shape[1] + 1)
        discount = (1 + r0 / 12) ** months #Shape (n_months,)
        pv_paths = np.sum(cf / discount[None, :], axis = 1)
    else:
        discount = np.cumprod(1 + r / 12, axis = 1)
        pv_paths = np.sum(cf / discount, axis = 1)

    return {
        "eve": float(np.mean(pv_paths)),
        "pv_paths": pv_paths,
        "cf_mean": cf.mean(axis = 0),
        "pv_p5": float(np.percentile(pv_paths, 5)),
        "pv_p95": float(np.percentile(pv_paths, 95))
    }
