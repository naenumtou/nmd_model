
import numpy as np
import pandas as pd
import warnings

warnings.simplefilter(action = "ignore", category = pd.errors.PerformanceWarning)

# Generate a mean-reverting
def generate_ar1(
    n: int,
    mu: float,
    phi: float,
    sigma: float,
    x0: float,
    rng: np.random.Generator
) -> np.ndarray:

    """
    Generate a mean-reverting AR(1) time series.

    Description:
        Simulates the process: x_t = mu + phi * (x_{t-1} - mu) + sigma * eps_t
        where eps_t ~ N(0, 1). This is a discrete-time Ornstein-Uhlenbeck
        process commonly used to model interest rates and spreads.

    Args:
        n (int)                     : Number of periods to simulate.
        mu (float)                  : Long-run mean (level of mean reversion).
        phi (float)                 : Persistence parameter (0 < phi < 1).
        sigma (float)               : Volatility of innovations.
        x0 (float)                  : Initial value at t=0.
        rng (np.random.Generator)   : NumPy random generator instance.

    Returns:
        np.ndarray: Simulated time series of length n.
    """

    x = np.empty(n)
    x[0] = x0
    eps = rng.standard_normal(n)

    for t in range(1, n):
        x[t] = mu + phi * (x[t - 1] - mu) + sigma * eps[t]

    return x

# Generate market rate and repo rate
def generate_market_rates(
    n: int,
    rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:

    """
    Generate correlated market rate and repo rate series.

    Description:
        Both rates follow AR(1) mean-reverting processes and share a common
        innovation component, introducing positive correlation between them.
        - market_rate: 10-year bond yield proxy.
        - repo_rate  : Policy / overnight rate proxy (lower level, tighter range).

    Args:
        n (int)                     : Number of periods.
        rng (np.random.Generator)   : NumPy random generator instance.

    Returns:
        tuple[np.ndarray, np.ndarray]: (market_rate, repo_rate), both in decimal
                                       (e.g., 0.05 = 5%).
    """

    # Shared innovation drives correlation between the two rates
    common_shock = rng.standard_normal(n)
    idio_market = rng.standard_normal(n)
    idio_repo = rng.standard_normal(n)

    corr = 0.80 #Target correlation
    eps_mkt  = corr * common_shock + np.sqrt(1 - corr ** 2) * idio_market
    eps_repo = corr * common_shock + np.sqrt(1 - corr ** 2) * idio_repo

    # Market rate: medium-term market rate (between the 3Y and 5Y points of the curve)
    mkt = np.empty(n)
    mkt[0] = 0.055   # start at 5.5%
    for t in range(1, n):
        mkt[t] = 0.05 + 0.85 * (mkt[t - 1] - 0.05) + 0.004 * eps_mkt[t]
    mkt = np.clip(mkt, 0.005, 0.15)

    # Repo rate: lower level, less volatile
    repo = np.empty(n)
    repo[0] = 0.025
    for t in range(1, n):
        repo[t] = 0.025 + 0.80 * (repo[t - 1] - 0.025) + 0.002 * eps_repo[t]
    repo = np.clip(repo, 0.001, 0.10)

    return mkt, repo

# Generate deposit rate
def generate_deposit_rate(
    market_rate: np.ndarray,
    beta: float,
    lambda_up: float,
    lambda_down: float,
    spread: float,
    rng: np.random.Generator
) -> np.ndarray:

    """
    Generate deposit rate with asymmetric adjustment speed (threshold structure).

    Description:
        Deposit rate follows a partial adjustment model toward an equilibrium
        target defined by the market rate. Adjustment is asymmetric:
        - Banks raise deposit rates slowly (lambda_up is small).
        - Banks lower deposit rates quickly (lambda_down is large).

        Equilibrium: d_eq_t = beta * market_rate_t - spread
        Update rule: d_t = d_{t-1} + lambda * (d_eq_t - d_{t-1}) + eps

    Args:
        market_rate (np.ndarray)    : Market / risk-free rate series.
        beta (float)                : Long-run pass-through coefficient.
        lambda_up (float)           : Adjustment speed when target > current.
        lambda_down (float)         : Adjustment speed when target < current.
        spread (float)              : Bank margin retained (subtracted from target).
        rng (np.random.Generator)   : NumPy random generator instance.

    Returns:
        np.ndarray: Simulated deposit rate series.
    """

    n = len(market_rate)
    d = np.empty(n)
    d[0] = beta * market_rate[0] - spread
    eps = rng.normal(0, 0.0005, n) #Small idiosyncratic noise

    for t in range(1, n):
        d_eq = beta * market_rate[t] - spread
        gap = d_eq - d[t - 1]
        lam = lambda_up if gap > 0 else lambda_down
        d[t] = d[t - 1] + lam * gap + eps[t]

    return np.clip(d, 0.001, None)

# Generate monthly deposit
def generate_balance(
    n: int,
    market_rate: np.ndarray,
    deposit_rate: np.ndarray,
    cds_spread: np.ndarray,
    initial_balance: float,
    trend_monthly: float,
    rng: np.random.Generator
) -> np.ndarray:

    """
    Generate monthly deposit balance series.

    Description:
        Balance evolves as a log-linear process with:
        - A deterministic upward trend (organic growth).
        - Negative sensitivity to opportunity cost (market_rate - deposit_rate):
          when the gap widens, depositors move funds to higher-yielding alternatives.
        - Negative sensitivity to bank stress (high CDS spread):
          a dummy fires when CDS > 100 bps, triggering a deposit outflow shock.
        - Log-normal idiosyncratic noise.

        The underlying model mirrors the economic theory deposit volume equation:
        Delta ln(D_t) = phi + lambda*(d_t - r_t) + theta*1(CDS>100bps) + eps_t

    Args:
        n (int)                     : Number of periods.
        market_rate (np.ndarray)    : Market / risk-free rate series.
        deposit_rate (np.ndarray)   : Client deposit rate series.
        cds_spread (np.ndarray)     : CDS spread series (in bps).
        initial_balance (float)     : Starting balance (MB).
        trend_monthly (float)       : Deterministic monthly growth rate.
        rng (np.random.Generator)   : NumPy random generator instance.

    Returns:
        np.ndarray: Monthly deposit balance series (MB).
    """

    # Model coefficients
    phi = trend_monthly #Baseline growth
    lam = -0.20 #Opportunity cost sensitivity
    theta = -0.025 #CDS stress shock
    sigma = 0.018  #Idiosyncratic noise

    opp_cost  = market_rate - deposit_rate
    cds_dummy = (cds_spread > 100).astype(float) #Stress indicator

    # Seasonal component: Q1 outflow (Jan-Mar), Q4 inflow (Oct-Dec)
    month_idx = np.arange(n) % 12
    seasonal = np.where(
        month_idx < 3,
        -0.012,
        np.where(
            month_idx >= 9,
            0.008, 0.0
        )
    )
    
    log_d = np.empty(n)
    log_d[0] = np.log(initial_balance)
    eps = rng.normal(0, sigma, n)

    for t in range(1, n):
        delta = phi + lam * opp_cost[t] + theta * cds_dummy[t] + seasonal[t] + eps[t]
        log_d[t] = log_d[t - 1] + delta

    return np.exp(log_d)

# Generate unemployment rate (MEV)
def generate_unemployment(
    n: int,
    rng: np.random.Generator
) -> np.ndarray:

    """
    Generate unemployment rate as an independent AR(1) MEV series.

    Description:
        Unemployment follows a slow mean-reverting process with low volatility,
        consistent with typical macroeconomic data. Used as an exogenous
        macro-economic variable (MEV) in the Survival/Decay regression model.

    Args:
        n (int)                     : Number of periods.
        rng (np.random.Generator)   : NumPy random generator instance.

    Returns:
        np.ndarray: Monthly unemployment rate series (decimal).
    """

    return generate_ar1(
        n = n, mu = 0.04, phi = 0.92, sigma = 0.003, x0 = 0.045, rng = rng
    ).clip(0.01, 0.20)

# Generate CDS spread series
def generate_cds_spread(
    n: int,
    rng: np.random.Generator
) -> np.ndarray:

    """
    Generate CDS spread series with stress spikes.

    Description:
        CDS spread follows a log-AR(1) process to ensure non-negativity.
        Occasional stress events are injected by adding a random spike at a
        randomly chosen period, followed by mean reversion.
        Used in the Economic Theory model and as a deposit volume driver.

    Args:
        n (int)                   : Number of periods.
        rng (np.random.Generator) : NumPy random generator instance.

    Returns:
        np.ndarray: CDS spread series in basis points (bps).
    """

    log_cds = generate_ar1(
        n = n, mu = np.log(60), phi = 0.88, sigma = 0.12, x0 = np.log(55), rng = rng
    )

    # Inject one stress episode
    spike_start = rng.integers(40, 90)
    spike_len = rng.integers(6, 15)
    spike_idx = slice(spike_start, spike_start + spike_len)
    log_cds[spike_idx] += rng.uniform(0.6, 1.2, spike_len)

    return np.exp(log_cds).clip(10, 600)

# Combined all series
def generate_nmd_dataset(
    n_months: int,
    start_date: str,
    rng: np.random.Generator
) -> pd.DataFrame:

    """
    Generate the aggregate synthetic NMD dataset for all downstream models.

    Description:
        Orchestrates the individual generator functions and assembles the
        results into a single DataFrame indexed by month-end dates.
        The relationships embedded in the data are:
        - market_rate and repo_rate follow correlated AR(1) processes (corr = 0.80)
        - deposit_rate follows a partial adjustment toward 0.30 * market_rate - 0.005,
          with asymmetric speeds (lambda+ = 0.15, lambda- = 0.45)
        - balance responds to opportunity cost (market_rate - deposit_rate),
          CDS stress (CDS > 100 bps) and a quarterly seasonal pattern
        - unemployment is an independent AR(1) macro-economic variable

    Args:
        n_months (int)              : Number of monthly observations.
        start_date (str)            : Start date in "YYYY-MM-DD" format.
        rng (np.random.Generator)   : NumPy random generator instance.

    Returns:
        pd.DataFrame: Monthly NMD dataset indexed by date with columns:
            balance, deposit_rate, market_rate, repo_rate, unemployment, cds_spread.
    """

    # Rates
    market_rate, repo_rate = generate_market_rates(n_months, rng)

    deposit_rate = generate_deposit_rate(
        market_rate = market_rate,
        beta = 0.30,
        lambda_up = 0.15,
        lambda_down = 0.45,
        spread = 0.005,
        rng = rng
    )

    # Macro variables
    unemployment = generate_unemployment(n_months, rng)
    cds_spread = generate_cds_spread(n_months, rng)

    # Balance
    balance = generate_balance(
        n = n_months,
        market_rate = market_rate,
        deposit_rate = deposit_rate,
        cds_spread = cds_spread,
        initial_balance = 5_000.0,
        trend_monthly = 0.01,
        rng = rng
    )

    # Assemble DataFrame
    dates = pd.date_range(start = start_date, periods = n_months, freq = "ME")

    df = pd.DataFrame(
        {
            "date": dates,
            "balance": balance,
            "deposit_rate": deposit_rate,
            "market_rate": market_rate,
            "repo_rate": repo_rate,
            "unemployment": unemployment,
            "cds_spread": cds_spread
        }
    ).set_index("date")

    return df

# Generate cohort panel
def generate_cohort_panel(
    df: pd.DataFrame,
    rng: np.random.Generator,
    h_start: float = 0.025,
    h_long_run: float = 0.006,
    tau: float = 12.0,
    b_repo: float = 30.0,
    b_unemp: float = 15.0,
    repo_ref: float = 0.025,
    unemp_ref: float = 0.040,
    sigma_cohort: float = 0.10,
    sigma_time: float = 0.10,
    sigma_noise: float = 0.15
) -> pd.DataFrame:

    """
    Generate a deposit cohort panel with a known age- and MEV-driven runoff hazard.

    Description:
        A new cohort of accounts is opened every month. Each cohort is a closed
        group (no further inflows), so its balance can only run off. The opening
        balance is a random 0.4-1.2% share of the aggregate balance in that month, so
        the panel is a sample that stays below the aggregate balance.

        The monthly runoff hazard of cohort c at age a (months on book) in month t is:
            logit h(c, a, t) = logit h0(a)
                               + b_repo  * (repo_t - repo_ref)
                               + b_unemp * (unemp_t - unemp_ref)
                               + u_c + v_t + e_ct
        where
            h0(a) = h_long_run + (h_start - h_long_run) * exp(-(a - 1) / tau)
        is the baseline hazard: new accounts run off quickly and the hazard
        settles at h_long_run once the cohort is seasoned. u_c ~ N(0, sigma_cohort)
        is a persistent cohort effect, v_t ~ N(0, sigma_time) is a common shock shared
        by all cohorts in month t (unexplained by the MEVs), and e_ct ~ N(0, sigma_noise)
        is idiosyncratic monthly noise.

        Balances evolve as B(c, a) = B(c, a - 1) * (1 - h(c, a, t)).

        The reference levels repo_ref and unemp_ref are the long-run means of the
        AR(1) processes that generate the two MEVs.

    Args:
        df (pd.DataFrame)           : Aggregate dataset from generate_nmd_dataset().
        rng (np.random.Generator)   : NumPy random generator instance (Independent of the aggregate stream).
        h_start (float)             : Baseline hazard at age 1 (Default: 0.025).
        h_long_run (float)          : Baseline hazard of seasoned cohorts (Default: 0.006).
        tau (float)                 : Seasoning speed of the baseline hazard in months (Default: 12).
        b_repo (float)              : Logit sensitivity to the repo rate (Default: 30).
        b_unemp (float)             : Logit sensitivity to the unemployment rate (Default: 15).
        repo_ref (float)            : Reference level of the repo rate (Default: 0.025).
        unemp_ref (float)           : Reference level of the unemployment rate (Default: 0.040).
        sigma_cohort (float)        : Std of the cohort effect on the logit scale (Default: 0.10).
        sigma_time (float)          : Std of the common monthly shock on the logit scale (Default: 0.10).
        sigma_noise (float)         : Std of the monthly noise on the logit scale (Default: 0.15).

    Returns:
        pd.DataFrame: Long-format panel with columns:
            cohort (origination month-end), date, mob (months on book), balance.
    """

    dates = df.index
    n = len(dates)
    mev_shift = (
        b_repo * (df["repo_rate"].values - repo_ref)
        + b_unemp * (df["unemployment"].values - unemp_ref)
    )
    time_shock = rng.normal(0, sigma_time, n) #Common to all cohorts in the same month

    rows = []
    for t0 in range(n - 1):
        n_age = n - t0
        age = np.arange(1, n_age)

        # Baseline hazard by age and the MEV shift of each calendar month
        h0 = h_long_run + (h_start - h_long_run) * np.exp(-(age - 1) / tau)
        logit_h = (
            np.log(h0 / (1 - h0))
            + mev_shift[t0 + 1:]
            + time_shock[t0 + 1:]
            + rng.normal(0, sigma_cohort)
            + rng.normal(0, sigma_noise, n_age - 1)
        )
        hazard = 1 / (1 + np.exp(-logit_h))

        # Closed cohort balance path
        bal_0 = df["balance"].iloc[t0] * rng.uniform(0.004, 0.012)
        balance = bal_0 * np.concatenate([[1.0], np.cumprod(1 - hazard)])

        rows.append(
            pd.DataFrame(
                {
                    "cohort": dates[t0],
                    "date": dates[t0:],
                    "mob": np.arange(n_age),
                    "balance": balance
                }
            )
        )

    return pd.concat(rows, ignore_index = True)
