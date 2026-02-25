"""
GRS Dual Nowcast: Flash + Near-Term.

Two estimation horizons for Eurozone Q/Q, using REGRESSION not Kalman.

  FLASH (current month):
    - Regression of latent QAR on 13-week log changes of daily indicators + PMI flash level
    - Expanding-window OLS estimated on training period
    - Updated weekly as new indicator data arrives

  NEAR-TERM (previous month):
    - Regression of latent QAR on country IP QARs (DE, FR, IT, ES) + PMI final level
    - Country IPs are already in QAR units (3-month log change)
    - Updated when country IPs arrive (~5-6 weeks after reference month)

Why regression instead of Kalman:
    - Country IPs are directly in QAR units → no frequency bridging needed
    - A weighted combination of 4 country QARs is a natural estimator of EZ QAR
    - Stable, interpretable, no exploding state variance
    - The Kalman filter is the right tool for a multi-period state space model,
      not for a single-state mixed-frequency problem
"""

import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class DualNowcastResult:
    flash: pd.Series
    nearterm: pd.Series
    target_step: pd.Series


def _weekly_13w_log_change(weekly_level: pd.Series) -> pd.Series:
    """Compute 13-week (quarterly) log change from weekly level series."""
    if weekly_level.empty:
        return weekly_level
    s = weekly_level.sort_index()
    shifted = s.shift(13)
    out = pd.Series(index=s.index, dtype=float)
    valid = (s > 0) & (shifted > 0)
    out.loc[valid] = 400.0 * (np.log(s[valid]) - np.log(shifted[valid]))
    return out


def estimate_nearterm_params(
    panel: pd.DataFrame,
    target_monthly: pd.Series,
    country_ip_cols: List[str],
    pmi_col: str = "PMI_NEW_ORDERS",
    exclude_covid: bool = True,
    covid_start: str = "2020-03-01",
    covid_end: str = "2021-06-30",
) -> Tuple[np.ndarray, List[str]]:
    """
    Estimate near-term regression: latent_QAR ~ country_QARs + PMI_level.

    Country IPs are already in QAR units in the panel (3-month log change).
    We regress the monthly target on monthly averages of available country QARs.

    Returns (coefficients, feature_names) where coefficients[0] is intercept.
    """
    # Aggregate panel to monthly
    panel_m = panel.resample("ME").mean()

    # Build feature matrix
    features = panel_m[country_ip_cols + [pmi_col]].copy()
    features = features.join(target_monthly.rename("__target__"), how="inner")
    features = features.dropna()

    if exclude_covid:
        mask = (features.index >= pd.Timestamp(covid_start)) & (
            features.index <= pd.Timestamp(covid_end)
        )
        features = features[~mask]

    if len(features) < 24:
        logger.warning("Insufficient data for near-term regression")
        return np.zeros(len(country_ip_cols) + 2), country_ip_cols + [pmi_col]

    y = features["__target__"].values
    X_cols = country_ip_cols + [pmi_col]
    X = features[X_cols].values
    X = np.column_stack([np.ones(len(X)), X])  # Add intercept

    try:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
    except Exception:
        beta = np.zeros(len(X_cols) + 1)

    # Log the regression quality
    pred = X @ beta
    resid = y - pred
    corr = float(np.corrcoef(pred, y)[0, 1]) if len(y) > 1 else 0
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    logger.info("Near-term regression: corr=%.3f, RMSE=%.2f, N=%d", corr, rmse, len(y))
    for i, name in enumerate(X_cols):
        logger.info("  %s: beta=%.4f", name, beta[i + 1])

    return beta, X_cols


def estimate_flash_params(
    daily_13w: pd.DataFrame,
    pmi_flash_col: str,
    panel: pd.DataFrame,
    target_monthly: pd.Series,
    exclude_covid: bool = True,
    covid_start: str = "2020-03-01",
    covid_end: str = "2021-06-30",
) -> Tuple[np.ndarray, List[str]]:
    """
    Estimate flash regression: latent_QAR ~ 13-week changes of daily indicators + PMI flash.

    The 13-week log change of daily indicators is a quarterly-compatible measure.
    """
    # Combine 13-week daily changes with PMI flash
    features = daily_13w.copy()
    if pmi_flash_col in panel.columns:
        features[pmi_flash_col] = panel[pmi_flash_col]

    # Aggregate to monthly
    features_m = features.resample("ME").mean()
    features_m = features_m.join(target_monthly.rename("__target__"), how="inner")
    features_m = features_m.dropna()

    if exclude_covid:
        mask = (features_m.index >= pd.Timestamp(covid_start)) & (
            features_m.index <= pd.Timestamp(covid_end)
        )
        features_m = features_m[~mask]

    if len(features_m) < 24:
        logger.warning("Insufficient data for flash regression")
        cols = list(daily_13w.columns) + [pmi_flash_col]
        return np.zeros(len(cols) + 1), cols

    X_cols = [c for c in features_m.columns if c != "__target__"]
    y = features_m["__target__"].values
    X = features_m[X_cols].values
    X = np.column_stack([np.ones(len(X)), X])

    try:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
    except Exception:
        beta = np.zeros(len(X_cols) + 1)

    pred = X @ beta
    corr = float(np.corrcoef(pred, y)[0, 1]) if len(y) > 1 else 0
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    logger.info("Flash regression: corr=%.3f, RMSE=%.2f, N=%d", corr, rmse, len(y))
    for i, name in enumerate(X_cols):
        logger.info("  %s: beta=%.4f", name, beta[i + 1])

    return beta, X_cols


def run_dual_nowcast(
    panel: pd.DataFrame,
    raw_daily_levels: Dict[str, pd.Series],
    target_monthly: pd.Series,
    train_end: pd.Timestamp,
    release_lag_days: int = 45,
) -> DualNowcastResult:
    """
    Run the dual nowcast.

    Args:
        panel: Weekly indicator panel (QAR transforms for country IPs, MoM for daily)
        raw_daily_levels: Raw daily level series for computing 13-week changes
        target_monthly: Monthly latent QAR target
        train_end: End of training period
        release_lag_days: Publication lag for EZ headline
    """
    weeks = panel.index
    weekly_rule = pd.infer_freq(weeks) or "W-SUN"

    # --- Build 13-week log changes for daily indicators ---
    daily_13w = pd.DataFrame(index=weeks)
    for name, level_series in raw_daily_levels.items():
        if level_series.empty:
            continue
        # Resample to weekly
        weekly_level = level_series.resample(weekly_rule).mean().reindex(weeks)
        daily_13w[name + "_13w"] = _weekly_13w_log_change(weekly_level)

    daily_13w = daily_13w.dropna(how="all")

    # --- Estimate regressions on training period ---
    panel_train = panel[panel.index <= train_end]
    daily_13w_train = daily_13w[daily_13w.index <= train_end]
    target_train = target_monthly[target_monthly.index <= train_end]

    # Country IP columns (already QAR-compatible in the panel)
    country_cols = [c for c in panel.columns if c in {"DE_IP", "FR_IP", "IT_IP", "ES_IP"}]
    pmi_final = "PMI_NEW_ORDERS" if "PMI_NEW_ORDERS" in panel.columns else None
    pmi_flash = "PMI_FLASH_NEW_ORDERS" if "PMI_FLASH_NEW_ORDERS" in panel.columns else None

    # Near-term regression
    near_cols_available = [c for c in country_cols if c in panel_train.columns]
    if pmi_final and pmi_final in panel_train.columns:
        near_beta, near_features = estimate_nearterm_params(
            panel_train, target_train, near_cols_available, pmi_final
        )
    else:
        near_beta, near_features = np.zeros(len(near_cols_available) + 1), near_cols_available

    # Flash regression
    flash_beta, flash_features = estimate_flash_params(
        daily_13w_train, pmi_flash or "", panel_train, target_train
    )

    # --- Apply regressions on forward-filled weekly data ---
    # The regression weights are already estimated above.
    # At each week: forward-fill all indicators, apply regression.
    # Daily indicators change every week → gentle drift.
    # Country IPs arrive monthly → shift when they update.
    # No Kalman filter. No state. Just regression on latest available data.

    # Build flash features: 13-week daily changes + PMI flash
    flash_X = daily_13w.reindex(weeks).copy()
    if pmi_flash and pmi_flash in panel.columns:
        flash_X[pmi_flash] = panel[pmi_flash].reindex(weeks)
    for col in flash_features:
        if col not in flash_X.columns:
            flash_X[col] = np.nan
    flash_X = flash_X[flash_features].ffill()

    # Build near-term features: country IPs + PMI final
    near_X = pd.DataFrame(index=weeks)
    for col in near_features:
        if col in panel.columns:
            near_X[col] = panel[col].reindex(weeks)
        else:
            near_X[col] = np.nan
    near_X = near_X.ffill()

    # --- Apply flash regression weekly (this is the base signal) ---
    flash_vals = np.full(len(weeks), np.nan)
    for i in range(len(weeks)):
        row = flash_X.iloc[i]
        if row.notna().all():
            x = np.concatenate([[1.0], row.values])
            flash_vals[i] = float(x @ flash_beta)

    flash = pd.Series(flash_vals, index=weeks)

    # --- Near-term: flash as base + country IP correction ---
    # The flash provides weekly variation from daily data.
    # When country IPs arrive, they provide a CORRECTION to the flash estimate.
    # Between country IP releases, the near-term tracks the flash.
    #
    # near_term = flash + correction
    # correction = (country_IP_regression - flash_monthly_avg) when country IPs available
    # correction is held until next country IP release, then updated

    # Compute country IP regression prediction (only when data available)
    near_regression = pd.Series(index=weeks, dtype=float)
    for i in range(len(weeks)):
        row = near_X.iloc[i]
        if row.notna().all():
            x = np.concatenate([[1.0], row.values])
            near_regression.iloc[i] = float(x @ near_beta)

    # Compute correction: difference between country IP regression and flash
    # at the point when country IPs are available
    correction = pd.Series(0.0, index=weeks)
    last_correction = 0.0

    for i in range(len(weeks)):
        near_val = near_regression.iloc[i]
        flash_val = flash_vals[i]

        if pd.notna(near_val) and pd.notna(flash_val):
            # Country IP data available this week — update correction
            last_correction = near_val - flash_val
        correction.iloc[i] = last_correction

    # Near-term = flash + correction (weekly variation from flash, monthly anchor from country IPs)
    nearterm = flash + correction

    logger.info("Near-term: flash base + country IP correction")
    logger.info("  Correction std: %.2f", correction.std())
    logger.info("  Flash weekly change std: %.2f", flash.diff().std())
    logger.info("  Near weekly change std: %.2f", nearterm.diff().std())

    # Build target step for chart
    target_step = pd.Series(index=weeks, dtype=float)
    if target_monthly is not None and not target_monthly.empty:
        target = target_monthly.dropna().sort_index()
        release_dates = target.index + pd.Timedelta(days=release_lag_days)
        for week in weeks:
            available = target[release_dates <= week]
            if not available.empty:
                target_step.loc[week] = available.iloc[-1]

    return DualNowcastResult(
        flash=flash,
        nearterm=nearterm,
        target_step=target_step,
    )
