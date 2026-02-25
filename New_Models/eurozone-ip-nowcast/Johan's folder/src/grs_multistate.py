"""
Multi-State GRS Kalman Filter for Eurozone Q/Q Latent Trend.

State vector: [x_M, x_{M-1}, x_{M-2}, x_{M-3}]
Each slot holds the QAR estimate for that month, in native QAR % units.

Transition (at month boundary):
    F = [[rho, 0, 0, 0],
         [1,   0, 0, 0],
         [0,   1, 0, 0],
         [0,   0, 1, 0]]
    Q = diag(sigma_eta^2, 0, 0, 0)

Observation mapping:
    Daily 13w changes at week w in month M  -> slot 0 (current month)
    PMI Flash for month M (~day 22)         -> slot 0 (current month)
    PMI Final for month M (arrives M+1)     -> slot 1 (previous month)
    Country IP QAR for month M (arrives M+1)-> slot 1 (previous month)

    H = [0, ..., lambda_i, ..., 0]  with lambda_i in the correct slot

Kalman update:
    innovation = y_i - H @ x
    S = H @ P @ H^T + R_i
    K = P @ H^T / S
    x = x + K * innovation
    P = P - K @ S @ K^T  (Joseph form for stability: P = (I - K@H) @ P @ (I - K@H)^T + K*R*K^T)

Key property: updating slot 1 (country IP) also refines slot 0 through the
cross-covariance in P. This is how monthly releases improve the current-month
estimate without directly overwriting it.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

N_STATES = 4  # Current month + 3 lags

# Indicator classification: which month does each indicator refer to?
# "current" = the month the observation week falls in
# "previous" = the month before the observation week's month
INDICATOR_TIMING = {
    # Daily indicators: 13-week change measures current month
    "TRUCK_TOLL_13w": "current",
    "TTF_GAS_13w": "current",
    "S1SIDE_A12TI_MA22_13w": "current",
    "EURO_INDUSTRIAL_EARNINGS_LEVEL_13w": "current",
    # German WEI: weekly composite, measures current economic activity
    "GERMAN_WEI": "current",
    "GERMAN_GRIDLOAD_V3": "current",
    # PMI Flash arrives within the reference month
    "PMI_FLASH_NEW_ORDERS": "current",
    # PMI Final arrives early in the month AFTER the reference month
    "PMI_NEW_ORDERS": "previous",
    # Country IPs arrive ~5-6 weeks after reference month end
    "DE_IP": "previous",
    "FR_IP": "previous",
    "IT_IP": "previous",
    "ES_IP": "previous",
}


@dataclass
class MultiStateParams:
    """Estimated parameters for the multi-state model."""
    rho: float
    sigma_eta: float
    unconditional_mean: float
    lambdas: Dict[str, float] = field(default_factory=dict)
    sigmas: Dict[str, float] = field(default_factory=dict)
    offsets: Dict[str, float] = field(default_factory=dict)


@dataclass
class MultiStateResult:
    """Output of the multi-state filter."""
    flash: pd.Series        # x[0] at each week (current month estimate)
    nearterm: pd.Series     # x[1] at each week (previous month estimate)
    target_step: pd.Series  # Monthly target for chart comparison
    news: List[Dict[str, Any]]  # News decomposition


def estimate_params(
    indicators: Dict[str, pd.Series],
    target_monthly: pd.Series,
    train_end: pd.Timestamp,
    exclude_covid: bool = True,
    covid_start: str = "2020-03-01",
    covid_end: str = "2021-06-30",
) -> MultiStateParams:
    """
    Estimate model parameters from training data using bivariate regressions.

    For each indicator i:
        target_QAR = offset_i + lambda_i * indicator_i + eps_i
        lambda_i = cov(indicator, target) / var(indicator)
        sigma_i = std(residuals)

    All in native QAR % units. No standardisation.
    """
    # Filter to training period
    target_train = target_monthly[target_monthly.index <= train_end].dropna()

    # AR(1) on target
    t_lag = target_train.shift(1)
    ar_df = pd.concat([target_train, t_lag], axis=1).dropna()
    if exclude_covid:
        mask = (ar_df.index >= pd.Timestamp(covid_start)) & (ar_df.index <= pd.Timestamp(covid_end))
        ar_df = ar_df[~mask]

    rho = float(np.clip(ar_df.iloc[:, 0].corr(ar_df.iloc[:, 1]), 0.3, 0.95)) if len(ar_df) > 12 else 0.8
    target_var = float(target_train.var())
    sigma_eta = float(np.sqrt(max(target_var * (1 - rho ** 2), 1.0)))
    unconditional_mean = float(target_train.mean())

    logger.info("AR(1): rho=%.3f, sigma_eta=%.2f, mean=%.2f", rho, sigma_eta, unconditional_mean)

    # Bivariate regressions
    lambdas = {}
    sigmas = {}
    offsets = {}

    for name, series in indicators.items():
        # Aggregate to monthly
        ind_monthly = series.resample("ME").mean()
        df = pd.concat([ind_monthly.rename("x"), target_train.rename("y")], axis=1).dropna()

        if exclude_covid:
            mask = (df.index >= pd.Timestamp(covid_start)) & (df.index <= pd.Timestamp(covid_end))
            df = df[~mask]

        if len(df) < 24:
            logger.warning("  %s: insufficient data (%d obs), skipping", name, len(df))
            continue

        x = df["x"].values
        y = df["y"].values
        var_x = float(np.var(x))

        if var_x < 1e-12:
            logger.warning("  %s: near-zero variance, skipping", name)
            continue

        lam = float(np.cov(x, y)[0, 1] / var_x)
        offset = float(np.mean(y) - lam * np.mean(x))
        resid = y - (offset + lam * x)
        sig = float(np.std(resid))
        sig = max(sig, 1.0)  # Floor: prevent any series from dominating

        lambdas[name] = lam
        sigmas[name] = sig
        offsets[name] = offset

        corr = float(np.corrcoef(x, y)[0, 1])
        logger.info("  %s: lambda=%.4f, sigma=%.2f, offset=%.2f, corr=%.3f",
                     name, lam, sig, offset, corr)

    return MultiStateParams(
        rho=rho,
        sigma_eta=sigma_eta,
        unconditional_mean=unconditional_mean,
        lambdas=lambdas,
        sigmas=sigmas,
        offsets=offsets,
    )


def _get_slot(indicator_name: str) -> int:
    """
    Get the state vector slot for an indicator.
    0 = current month, 1 = previous month.
    """
    timing = INDICATOR_TIMING.get(indicator_name, "current")
    return 0 if timing == "current" else 1


def _detect_new_observations(
    panel: pd.DataFrame,
    week_idx: int,
) -> Dict[str, float]:
    """Detect which series have new data this week."""
    if week_idx < 1:
        row = panel.iloc[0]
        return {col: float(row[col]) for col in panel.columns if pd.notna(row[col])}

    curr = panel.iloc[week_idx]
    prev = panel.iloc[week_idx - 1]

    new_obs = {}
    for col in panel.columns:
        cv = curr[col]
        pv = prev[col]
        if pd.isna(cv):
            continue
        if pd.isna(pv) or abs(float(cv) - float(pv)) > 1e-10:
            new_obs[col] = float(cv)
    return new_obs


def run_multistate_filter(
    panel: pd.DataFrame,
    target_monthly: pd.Series,
    params: MultiStateParams,
    release_lag_days: int = 42,
) -> MultiStateResult:
    """
    Run the 4-state Kalman filter.

    Args:
        panel: Weekly indicator panel. Column names must match INDICATOR_TIMING keys.
               Daily indicators as 13-week log changes, country IPs as 3-month log changes,
               PMIs as level-50. All in native units.
        target_monthly: Monthly target QAR (Henderson-7). Used for chart display only.
        params: Estimated parameters (from training period).
        release_lag_days: Publication lag for target (chart display only).

    Returns:
        MultiStateResult with flash, nearterm, target_step, and news.
    """
    if panel.empty:
        empty = pd.Series(dtype=float)
        return MultiStateResult(empty, empty, empty, [])

    weeks = panel.index
    n_weeks = len(weeks)

    # --- Build transition matrices ---
    F = np.array([
        [params.rho, 0, 0, 0],
        [1,          0, 0, 0],
        [0,          1, 0, 0],
        [0,          0, 1, 0],
    ], dtype=float)

    Q = np.zeros((N_STATES, N_STATES))
    Q[0, 0] = params.sigma_eta ** 2

    # Within-month variance growth (small)
    Q_within = np.zeros((N_STATES, N_STATES))
    Q_within[0, 0] = (params.sigma_eta * 0.1) ** 2  # 10% of monthly innovation per week

    # --- Initialize state ---
    x = np.full(N_STATES, params.unconditional_mean)
    P = np.eye(N_STATES) * (params.sigma_eta ** 2 / (1 - params.rho ** 2))

    # --- Storage ---
    flash_vals = np.full(n_weeks, np.nan)
    near_vals = np.full(n_weeks, np.nan)
    all_news: List[Dict[str, Any]] = []

    current_month = None

    for t in range(n_weeks):
        week = weeks[t]
        week_month = week.to_period("M").to_timestamp("M")

        # === PREDICT ===
        if current_month != week_month:
            # Month boundary: apply full state transition
            current_month = week_month
            x = F @ x
            # Mean-revert the new slot 0 toward unconditional mean
            x[0] = params.rho * x[0] + (1 - params.rho) * params.unconditional_mean
            P = F @ P @ F.T + Q
        else:
            # Within month: small variance growth, no state transition
            P = P + Q_within

        # === UPDATE ===
        new_obs = _detect_new_observations(panel, t)

        for name, obs_val in new_obs.items():
            if name not in params.lambdas:
                continue

            lam = params.lambdas[name]
            sig = params.sigmas[name]
            offset = params.offsets.get(name, 0.0)
            slot = _get_slot(name)

            # Build observation vector H (1 x N_STATES)
            H = np.zeros(N_STATES)
            H[slot] = lam

            # Expected observation
            expected = offset + H @ x
            innovation = obs_val - expected

            # Kalman gain
            R = sig ** 2
            S = float(H @ P @ H + R)
            if S <= 0:
                continue
            K = (P @ H) / S  # (N_STATES,) vector

            # State update
            x = x + K * innovation

            # Covariance update (Joseph form for numerical stability)
            I_KH = np.eye(N_STATES) - np.outer(K, H)
            P = I_KH @ P @ I_KH.T + R * np.outer(K, K)

            # Ensure P stays symmetric
            P = (P + P.T) / 2

            # Record news
            impact_flash = float(K[0] * innovation)  # Impact on current month
            impact_near = float(K[1] * innovation)    # Impact on previous month
            all_news.append({
                "date": week.date().isoformat(),
                "series": name,
                "slot": slot,
                "innovation": float(innovation),
                "impact_flash": impact_flash,
                "impact_near": impact_near,
            })

        # Store state estimates
        flash_vals[t] = float(x[0])
        near_vals[t] = float(x[1])

    flash = pd.Series(flash_vals, index=weeks)
    nearterm = pd.Series(near_vals, index=weeks)

    # Build target step for chart
    target_step = pd.Series(index=weeks, dtype=float)
    if target_monthly is not None and not target_monthly.empty:
        target = target_monthly.dropna().sort_index()
        release_dates = target.index + pd.Timedelta(days=release_lag_days)
        for week in weeks:
            available = target[release_dates <= week]
            if not available.empty:
                target_step.loc[week] = available.iloc[-1]

    return MultiStateResult(
        flash=flash,
        nearterm=nearterm,
        target_step=target_step,
        news=all_news,
    )

