"""
Giannone-Reichlin-Small (GRS) Nowcasting Framework.

Implements a mixed-frequency Dynamic Factor Model with sequential Kalman
filter updating, following:
    Giannone, Reichlin, Small (2008) "Nowcasting: The Real-Time Informational
    Content of Macroeconomic Data"

Architecture:
    1. Latent state x_t follows AR(1): x_t = rho * x_{t-1} + eta_t
    2. Each indicator i is a noisy measurement: y_{i,t} = lambda_i * x_t + eps_{i,t}
    3. Monthly target is also a measurement: y_target,t = x_t + nu_t
    4. Kalman filter processes observations SEQUENTIALLY as they arrive
    5. Each new observation produces an INNOVATION (surprise) that updates the state

Key difference from static factor model:
    - Static: factor = dot(loadings, available_data) at each week
    - GRS: state is UPDATED by the surprise component of each new observation
    - Result: nowcast JUMPS when new data surprises the model
"""

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class GRSParams:
    """Estimated parameters for the GRS model."""
    rho: float  # AR(1) persistence of latent state
    sigma_eta: float  # State innovation std dev
    lambdas: Dict[str, float] = field(default_factory=dict)  # Per-series loadings
    sigma_eps: Dict[str, float] = field(default_factory=dict)  # Per-series measurement noise
    target_lambda: float = 1.0  # Target loading (usually 1)
    target_sigma: float = 0.5  # Target measurement noise

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rho": self.rho,
            "sigma_eta": self.sigma_eta,
            "lambdas": self.lambdas,
            "sigma_eps": self.sigma_eps,
            "target_lambda": self.target_lambda,
            "target_sigma": self.target_sigma,
        }


@dataclass
class GRSNewsItem:
    """One piece of news from a data release."""
    date: pd.Timestamp  # Week of the update
    series: str  # Which indicator
    actual: float  # Observed value
    expected: float  # Model's prediction
    surprise: float  # actual - expected
    gain: float  # Kalman gain for this series
    impact: float  # gain * surprise = contribution to nowcast revision


@dataclass 
class GRSResult:
    """Full output of the GRS model."""
    nowcast: pd.Series  # Weekly nowcast series
    variance: pd.Series  # Filtered state variance
    news: List[GRSNewsItem]  # News decomposition
    params: GRSParams
    target_step: pd.Series  # Target for chart display


# =============================================================================
# PARAMETER ESTIMATION
# =============================================================================


def estimate_grs_params(
    panel: pd.DataFrame,
    target_monthly: pd.Series,
    exclude_covid: bool = True,
    covid_start: str = "2020-03-01",
    covid_end: str = "2021-06-30",
) -> GRSParams:
    """
    Estimate GRS model parameters from panel data and monthly target.

    IMPORTANT: All estimation is done on STANDARDISED variables (zero mean,
    unit variance). The Kalman filter then operates in standardised space,
    and the output is rescaled to target units at the end.

    This ensures Kalman gains are properly calibrated — without this,
    the gains are ~100x too small because indicators and target live on
    very different scales.

    Args:
        panel: Weekly indicator panel (T x N), already transformed to stationary
        target_monthly: Monthly target series (QAR or MoM)
        exclude_covid: Exclude COVID period from estimation
    """
    # Aggregate panel to monthly for estimation
    panel_monthly = panel.resample("ME").mean()

    # Align with target
    df = panel_monthly.join(target_monthly.rename("__target__"), how="inner").dropna(
        subset=["__target__"]
    )

    if exclude_covid:
        mask = (df.index >= pd.Timestamp(covid_start)) & (
            df.index <= pd.Timestamp(covid_end)
        )
        df = df[~mask]

    target = df["__target__"]
    indicators = df.drop(columns=["__target__"])

    # --- Standardise target for estimation ---
    target_mean = float(target.mean())
    target_std = float(target.std())
    if target_std < 1e-8:
        target_std = 1.0
    target_z = (target - target_mean) / target_std

    # --- AR(1) on standardised target ---
    target_lag = target_z.shift(1)
    ar_df = pd.concat([target_z, target_lag], axis=1).dropna()
    if len(ar_df) > 12:
        rho = float(np.clip(ar_df.iloc[:, 0].corr(ar_df.iloc[:, 1]), 0.3, 0.95))
    else:
        rho = 0.7

    # State innovation variance (standardised units, so unconditional var ≈ 1)
    sigma_eta = float(np.sqrt(max(1.0 * (1 - rho ** 2), 1e-8)))

    # --- Per-series loadings and noise (indicator → standardised target) ---
    lambdas: Dict[str, float] = {}
    sigma_eps: Dict[str, float] = {}

    for col in indicators.columns:
        series = indicators[col].dropna()
        common = pd.concat([series.rename("x"), target_z.rename("y")], axis=1).dropna()
        if len(common) < 12:
            continue

        x = common["x"].values
        y = common["y"].values

        var_x = float(np.var(x))
        if var_x < 1e-12:
            continue

        # OLS: y_standardised = lambda * x_indicator + eps
        # This gives lambda in units of "std-target-change per indicator-unit"
        lam = float(np.cov(x, y)[0, 1] / var_x)

        # Residual std
        resid = y - lam * x
        sig = float(np.std(resid))
        sig = max(sig, 0.2)  # Floor: don't let any series dominate completely

        lambdas[col] = lam
        sigma_eps[col] = sig

    if not lambdas:
        logger.warning("GRS: No valid indicator loadings estimated")
        return GRSParams(rho=rho, sigma_eta=sigma_eta)

    # --- Target measurement noise (standardised) ---
    # Target is a direct observation of the state with some noise
    target_sigma = 0.3  # In standardised units: target is fairly precise

    params = GRSParams(
        rho=rho,
        sigma_eta=sigma_eta,
        lambdas=lambdas,
        sigma_eps=sigma_eps,
        target_lambda=1.0,
        target_sigma=target_sigma,
    )

    # Store scaling parameters for de-standardisation
    params._target_mean = target_mean
    params._target_std = target_std

    logger.info(
        "GRS params (standardised): rho=%.3f, sigma_eta=%.3f, %d loadings, "
        "target_mean=%.2f, target_std=%.2f",
        rho, sigma_eta, len(lambdas), target_mean, target_std,
    )

    return params


# =============================================================================
# SEQUENTIAL KALMAN FILTER
# =============================================================================


def _detect_new_observations(
    panel: pd.DataFrame,
    week_idx: int,
) -> Dict[str, float]:
    """
    Detect which series have NEW data this week (i.e. were NaN last week
    but have a value this week, OR the value changed).
    """
    if week_idx < 1:
        # First week: everything available is "new"
        row = panel.iloc[0]
        return {col: float(row[col]) for col in panel.columns if pd.notna(row[col])}

    curr = panel.iloc[week_idx]
    prev = panel.iloc[week_idx - 1]

    new_obs: Dict[str, float] = {}
    for col in panel.columns:
        curr_val = curr[col]
        prev_val = prev[col]

        if pd.isna(curr_val):
            continue

        # New if: was NaN before, or value changed
        if pd.isna(prev_val) or abs(float(curr_val) - float(prev_val)) > 1e-10:
            new_obs[col] = float(curr_val)

    return new_obs


def run_grs_filter(
    panel: pd.DataFrame,
    target_monthly: pd.Series,
    params: GRSParams,
    release_lag_days: int = 45,
) -> GRSResult:
    """
    Run the GRS sequential Kalman filter.

    The state is updated ONLY by timely weekly indicator observations.
    The monthly target is NOT fed into the filter — it arrives too late
    (~45 days) and would make the nowcast lag the actual economy.

    The monthly target is used for:
    - Parameter estimation (training step, before this function)
    - Evaluation (the target_step output for chart comparison)

    At each week:
    1. PREDICT: State evolves via AR(1) at month boundaries
    2. For each NEW indicator observation that arrived this week:
       a. Compute expected value: E[y_i] = lambda_i * x_predicted
       b. Compute surprise: innovation = y_i_actual - E[y_i]
       c. Compute Kalman gain: K = P * lambda_i / (lambda_i^2 * P + sigma_eps_i^2)
       d. UPDATE state: x = x + K * innovation
       e. Record this as a news item

    Args:
        panel: Weekly indicator panel (may have NaN for unreleased data)
        target_monthly: Monthly target series (for evaluation/chart only)
        params: Estimated GRS parameters
        release_lag_days: Publication lag for monthly target

    Returns:
        GRSResult with nowcast, variance, and news decomposition
    """
    if panel.empty:
        return GRSResult(
            nowcast=pd.Series(dtype=float),
            variance=pd.Series(dtype=float),
            news=[],
            params=params,
            target_step=pd.Series(dtype=float),
        )

    weeks = panel.index
    n_weeks = len(weeks)

    # NOTE: Monthly target is NOT used in the filter.
    # It's only used to build the target_step for chart display.

    # Initialize state
    x = 0.0
    P = params.sigma_eta ** 2 / (1 - params.rho ** 2) if abs(params.rho) < 1 else params.sigma_eta ** 2

    filtered_x = np.full(n_weeks, np.nan)
    filtered_P = np.full(n_weeks, np.nan)
    all_news: List[GRSNewsItem] = []

    current_month = None

    for t in range(n_weeks):
        week = weeks[t]
        week_month = week.to_period("M").to_timestamp("M")

        # === PREDICT ===
        if current_month != week_month:
            # New month: AR(1) transition
            current_month = week_month
            x_pred = params.rho * x
            P_pred = params.rho ** 2 * P + params.sigma_eta ** 2
        else:
            # Same month: state persists (no transition noise within month)
            x_pred = x
            P_pred = P

        x = x_pred
        P = P_pred

        # === UPDATE: Process each NEW indicator observation ===
        new_obs = _detect_new_observations(panel, t)

        for series_name, obs_value in new_obs.items():
            if series_name not in params.lambdas:
                continue

            lam = params.lambdas[series_name]
            sig = params.sigma_eps.get(series_name, 1.0)

            # Expected value given current state
            expected = lam * x

            # Innovation (surprise)
            innovation = obs_value - expected

            # Kalman gain
            S = lam ** 2 * P + sig ** 2
            if S > 0:
                K = (P * lam) / S
            else:
                K = 0.0

            # Update state
            impact = K * innovation
            x = x + impact
            P = (1.0 - K * lam) * P

            # Record news
            all_news.append(
                GRSNewsItem(
                    date=week,
                    series=series_name,
                    actual=obs_value,
                    expected=expected,
                    surprise=innovation,
                    gain=K,
                    impact=impact,
                )
            )

        # No monthly target assimilation — target is for evaluation only

        filtered_x[t] = x
        filtered_P[t] = P

    nowcast_z = pd.Series(filtered_x, index=weeks)
    variance_z = pd.Series(filtered_P, index=weeks)

    # Rescale from standardised to target units
    target_mean = getattr(params, '_target_mean', 0.0)
    target_std = getattr(params, '_target_std', 1.0)
    nowcast = nowcast_z * target_std + target_mean
    variance = variance_z * target_std ** 2

    # Also rescale news impacts for interpretability
    for item in all_news:
        item.impact = item.impact * target_std
        item.expected = item.expected  # Keep in standardised space (model-internal)

    # Build target step for chart (evaluation only)
    target_step = _build_target_step(weeks, target_monthly, release_lag_days)

    return GRSResult(
        nowcast=nowcast,
        variance=variance,
        news=all_news,
        params=params,
        target_step=target_step,
    )


def _build_target_step(
    weekly_index: pd.DatetimeIndex,
    target_monthly: pd.Series,
    release_lag_days: int,
) -> pd.Series:
    """Build weekly step function showing latest available monthly target."""
    if target_monthly is None or target_monthly.empty:
        return pd.Series(index=weekly_index, dtype=float)

    target = target_monthly.dropna().sort_index()
    release_dates = target.index + pd.Timedelta(days=release_lag_days)

    out = pd.Series(index=weekly_index, dtype=float)
    for week in weekly_index:
        available = target[release_dates <= week]
        if not available.empty:
            out.loc[week] = available.iloc[-1]

    return out


# =============================================================================
# NEWS SUMMARY
# =============================================================================


def summarize_news(
    news: List[GRSNewsItem],
    week: Optional[pd.Timestamp] = None,
) -> Dict[str, Any]:
    """
    Summarize news decomposition for a specific week or all weeks.

    Returns dict with:
    - total_revision: sum of all impacts
    - by_series: {series_name: total_impact}
    - top_movers: sorted list of (series, impact) by absolute impact
    """
    if week is not None:
        items = [n for n in news if n.date == week]
    else:
        items = news

    by_series: Dict[str, float] = {}
    for item in items:
        by_series[item.series] = by_series.get(item.series, 0.0) + item.impact

    total = sum(by_series.values())
    top_movers = sorted(by_series.items(), key=lambda x: abs(x[1]), reverse=True)

    return {
        "total_revision": total,
        "by_series": by_series,
        "top_movers": top_movers,
        "n_updates": len(items),
    }


def news_to_records(news: List[GRSNewsItem]) -> List[Dict[str, Any]]:
    """Convert news items to JSON-serializable records."""
    records = []
    for item in news:
        val = {
            "date": item.date.date().isoformat() if hasattr(item.date, 'date') else str(item.date),
            "series": item.series,
            "actual": None if (isinstance(item.actual, float) and math.isnan(item.actual)) else item.actual,
            "expected": None if (isinstance(item.expected, float) and math.isnan(item.expected)) else item.expected,
            "surprise": None if (isinstance(item.surprise, float) and math.isnan(item.surprise)) else item.surprise,
            "gain": None if (isinstance(item.gain, float) and math.isnan(item.gain)) else item.gain,
            "impact": None if (isinstance(item.impact, float) and math.isnan(item.impact)) else item.impact,
        }
        records.append(val)
    return records

