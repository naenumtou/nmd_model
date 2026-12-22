import numpy as np
import pandas as pd
import warnings

from scipy import stats

warnings.simplefilter(action = "ignore", category = pd.errors.PerformanceWarning)

# Cohort runoff rates
def compute_cohort_runoff(
    panel: pd.DataFrame
) -> pd.DataFrame:

    """
    Compute month-over-month runoff rates for every cohort-month.

    Description:
        For cohort c observed in month t at age a (months on book):
            runoff(c, t) = 1 - B(c, t) / B(c, t - 1)
        The lagged balance B(c, t - 1) is the exposure at risk and is kept as
        the weight for hazard aggregation and model estimation. The origination
        month (mob = 0) has no prior balance and is dropped.

    Args:
        panel (pd.DataFrame): Long-format cohort panel with columns cohort, date, mob, balance.

    Returns:
        pd.DataFrame: One row per cohort-month with columns:
            cohort, date, mob, balance, lag_balance, runoff.
    """

    out = panel.sort_values(["cohort", "mob"]).copy()
    out["lag_balance"] = out.groupby("cohort")["balance"].shift(1)
    out = out[out["mob"] >= 1].copy()
    out["runoff"] = 1 - out["balance"] / out["lag_balance"]

    return out.reset_index(drop = True)

# Survival triangle
def build_survival_triangle(
    panel: pd.DataFrame
) -> pd.DataFrame:

    """
    Build the cohort survival triangle (cohort x months on book).

    Description:
        Each cell is the surviving share of the cohort's opening balance:
            S(c, a) = B(c, a) / B(c, 0)
        Rows are cohorts (origination month) and columns are months on book.
        Cells beyond the observation window are NaN, giving the triangle shape.

    Args:
        panel (pd.DataFrame): Long-format cohort panel with columns cohort, date, mob, balance.

    Returns:
        pd.DataFrame: Survival triangle, index = cohort, columns = mob.
    """

    opening = panel[panel["mob"] == 0].set_index("cohort")["balance"]
    share = panel["balance"] / panel["cohort"].map(opening)
    triangle = (
        panel.assign(survival = share)
        .pivot(index = "cohort", columns = "mob", values = "survival")
    )

    return triangle

# Empirical hazard by age
def hazard_by_age(
    runoff_df: pd.DataFrame
) -> pd.DataFrame:

    """
    Compute the balance-weighted empirical hazard rate by months on book.

    Description:
        For each age a, the hazard is the balance lost across all cohorts at
        that age divided by the balance at risk at the start of the month:
            h(a) = sum_c [B(c, a - 1) - B(c, a)] / sum_c B(c, a - 1)
        This is equivalent to the lag-balance weighted mean of the cohort runoff
        rates, so large cohorts count more than small ones. Calendar-time effects
        (MEVs) are averaged out across the cohorts observed at each age.

    Args:
        runoff_df (pd.DataFrame): Output from compute_cohort_runoff().

    Returns:
        pd.DataFrame: Indexed by mob with columns:
            hazard (balance-weighted runoff), exposure (balance at risk),
            n_cohorts (number of cohorts observed).
    """

    grouped = runoff_df.groupby("mob")
    exposure = grouped["lag_balance"].sum()
    lost = grouped.apply(lambda g: (g["lag_balance"] - g["balance"]).sum(), include_groups = False)

    return pd.DataFrame(
        {
            "hazard": lost / exposure,
            "exposure": exposure,
            "n_cohorts": grouped.size()
        }
    )

# Age bucket assignment
def assign_age_bucket(
    mob: pd.Series,
    age_buckets: list
) -> pd.Series:

    """
    Map months on book to age bucket labels.

    Description:
        Each bucket is a (start, end) pair of months on book, inclusive.
        The last bucket may use None as the end to mean "and above".
        Labels follow the form "1-3", "4-6", ..., "61+".

    Args:
        mob (pd.Series)     : Months on book (age >= 1).
        age_buckets (list)  : List of (start, end) tuples, e.g. [(1, 3), (4, 6), (61, None)].

    Returns:
        pd.Series: Age bucket label for every row of mob.
    """

    labels = pd.Series(index = mob.index, dtype = "object")
    for start, end in age_buckets:
        if end is None:
            mask = mob >= start
            labels[mask] = f"{start}+"
        else:
            mask = (mob >= start) & (mob <= end)
            labels[mask] = f"{start}-{end}"

    return labels

# Hazard model
def fit_hazard_model(
    runoff_df: pd.DataFrame,
    mev_df: pd.DataFrame,
    mev_cols: list,
    age_buckets: list
) -> dict:

    """
    Fit a discrete-time hazard model with an age profile and MEV sensitivities.

    Description:
        The cohort-month runoff rate is modelled on the logit scale:
            logit h(c, a, t) = sum_k gamma_k * 1[a in bucket k]
                               + sum_j b_j * (MEV_j,t - mean(MEV_j))
                               + e_ct
        - One dummy per age bucket and no intercept, so gamma_k is the logit
          hazard of bucket k at the average macro environment.
        - MEVs are demeaned over the sample so the age profile is read at
          average conditions; b_j gives the logit change per unit of MEV.

        Estimation is weighted least squares with the lagged balance as weight,
        consistent with the balance-weighted hazard definition.

        Standard errors are clustered by calendar month: all cohorts observed in
        the same month share the same MEV values and common shocks, so treating
        cohort-months as independent would overstate precision.

    Args:
        runoff_df (pd.DataFrame)    : Output from compute_cohort_runoff().
        mev_df (pd.DataFrame)       : Macro-economic variables indexed by date.
        mev_cols (list)             : MEV column names used as regressors.
        age_buckets (list)          : List of (start, end) tuples of months on book; None end = "and above".

    Returns:
        dict: {
            "coefficients" : Series — gamma_k (age buckets) and b_j (MEVs),
            "std_error"    : Series — clustered standard errors,
            "tstat"        : Series — t-statistics,
            "pvalue"       : Series — p-values (t-distribution, G - 1 degrees of freedom),
            "r2"           : float  — weighted R-squared on the logit scale,
            "n_obs"        : int    — number of cohort-months,
            "n_clusters"   : int    — number of calendar months,
            "mev_mean"     : Series — sample means used to demean the MEVs,
            "age_buckets"  : list   — age bucket definition,
            "bucket_labels": list   — age bucket labels in model order,
            "mev_cols"     : list   — MEV column names,
            "fitted"       : DataFrame — date, lag_balance, runoff and fitted hazard per cohort-month
        }
    """

    data = runoff_df.merge(mev_df[mev_cols], left_on = "date", right_index = True, how = "left").dropna()
    data = data[(data["runoff"] > 0) & (data["runoff"] < 1)]

    # Design matrix: age bucket dummies + demeaned MEVs
    data["bucket"] = assign_age_bucket(data["mob"], age_buckets)
    bucket_labels = [f"{s}+" if e is None else f"{s}-{e}" for s, e in age_buckets]
    dummies = pd.get_dummies(data["bucket"])[bucket_labels].astype(float)
    mev_mean = mev_df[mev_cols].mean()
    mev_centered = data[mev_cols] - mev_mean

    X = np.column_stack([dummies.values, mev_centered.values])
    y = np.log(data["runoff"].values / (1 - data["runoff"].values))
    w = data["lag_balance"].values / data["lag_balance"].mean()

    # Weighted least squares
    xtwx = X.T @ (X * w[:, None])
    xtwx_inv = np.linalg.inv(xtwx)
    beta = xtwx_inv @ (X.T @ (w * y))
    resid = y - X @ beta

    # Cluster-robust covariance by calendar month
    scores = pd.DataFrame(X * (w * resid)[:, None]).groupby(data["date"].values).sum().values
    n_obs, k = X.shape
    n_clusters = scores.shape[0]
    correction = (n_clusters / (n_clusters - 1)) * ((n_obs - 1) / (n_obs - k))
    cov = correction * xtwx_inv @ (scores.T @ scores) @ xtwx_inv
    se = np.sqrt(np.diag(cov))
    tstat = beta / se
    pvalue = 2 * (1 - stats.t.cdf(np.abs(tstat), df = n_clusters - 1))

    y_bar = np.sum(w * y) / np.sum(w)
    r2 = 1 - np.sum(w * resid ** 2) / np.sum(w * (y - y_bar) ** 2)

    names = bucket_labels + list(mev_cols)

    return {
        "coefficients": pd.Series(beta, index = names, name = "coefficient"),
        "std_error": pd.Series(se, index = names, name = "std_error"),
        "tstat": pd.Series(tstat, index = names, name = "t_stat"),
        "pvalue": pd.Series(pvalue, index = names, name = "p_value"),
        "r2": float(r2),
        "n_obs": int(n_obs),
        "n_clusters": int(n_clusters),
        "mev_mean": mev_mean,
        "age_buckets": age_buckets,
        "bucket_labels": bucket_labels,
        "mev_cols": list(mev_cols),
        "fitted": pd.DataFrame(
            {
                "date": data["date"].values,
                "lag_balance": data["lag_balance"].values,
                "runoff": data["runoff"].values,
                "fitted": 1 / (1 + np.exp(-(X @ beta)))
            }
        )
    }

# Survival curve from the hazard model
def build_survival_curve(
    model: dict,
    max_age: int,
    mev_shock: dict = None
) -> pd.DataFrame:

    """
    Project the hazard and survival curve by age from the fitted hazard model.

    Description:
        For each age a, the logit hazard is the coefficient of its age bucket
        plus the MEV contribution sum_j b_j * shock_j, where shock_j is the
        deviation of MEV j from its sample mean (zero = base, average conditions):
            h(a) = 1 / (1 + exp(-(gamma_k(a) + sum_j b_j * shock_j)))
        The survival curve is the share of the opening balance still on book:
            S(0) = 1,  S(a) = S(a - 1) * (1 - h(a))

    Args:
        model (dict)        : Output from fit_hazard_model().
        max_age (int)       : Last month on book to project.
        mev_shock (dict)    : MEV deviations from the sample mean, e.g. {"repo_rate": 0.015} (Default: None = base).

    Returns:
        pd.DataFrame: Indexed by mob (0 to max_age) with columns:
            hazard (NaN at mob 0), survival.
    """

    coef = model["coefficients"]
    mev_shock = mev_shock or {}
    shift = sum(coef[col] * mev_shock.get(col, 0.0) for col in model["mev_cols"])

    age = pd.Series(np.arange(1, max_age + 1))
    buckets = assign_age_bucket(age, model["age_buckets"])
    logit_h = coef[buckets].values + shift
    hazard = 1 / (1 + np.exp(-logit_h))
    survival = np.concatenate([[1.0], np.cumprod(1 - hazard)])

    return pd.DataFrame(
        {
            "hazard": np.concatenate([[np.nan], hazard]),
            "survival": survival
        },
        index = pd.Index(np.arange(max_age + 1), name = "mob")
    )
