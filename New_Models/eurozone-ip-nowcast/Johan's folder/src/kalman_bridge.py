"""
Kalman Filter Bridge for Weekly-to-Monthly Nowcasting.

This module implements a state-space model that properly bridges weekly indicators
to monthly IP targets without the issues of the "factor then OLS scaling" approach.

Architecture:
1. State equation: Monthly latent IP growth follows AR(1) process
   x_m = rho * x_{m-1} + eta_m,  eta_m ~ N(0, sigma_eta^2)

2. Measurement equations:
   - Weekly factor: z_w = lambda * x_w + eps_w,  eps_w ~ N(0, sigma_eps^2)
     where x_w is interpolated from monthly states
   - Monthly IP MoM: y_m = x_m + nu_m,  nu_m ~ N(0, sigma_nu^2)
     (available with publication lag)

3. The Kalman filter provides:
   - Filtered state estimate E[x_m | I_w] at each week
   - This is the "nowcast" of the monthly latent IP momentum

Key advantages over OLS scaling:
- Proper handling of mixed frequencies
- Explicit modeling of publication lags
- Produces uncertainty estimates (filtered covariance)
- No lookahead bias in state estimation
"""

import logging
from typing import Optional, Tuple, Dict, Any

import numpy as np
import pandas as pd
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class KalmanBridgeParams:
    """Parameters for the Kalman filter bridge model."""
    rho: float  # AR(1) coefficient for monthly state (persistence)
    sigma_eta: float  # State innovation std dev
    lambda_factor: float  # Loading of weekly factor on latent state
    sigma_eps: float  # Weekly factor measurement error std dev
    sigma_nu: float  # Monthly IP measurement error std dev
    
    def to_dict(self) -> Dict[str, float]:
        return {
            "rho": self.rho,
            "sigma_eta": self.sigma_eta,
            "lambda_factor": self.lambda_factor,
            "sigma_eps": self.sigma_eps,
            "sigma_nu": self.sigma_nu,
        }
    
    @classmethod
    def from_dict(cls, d: Dict[str, float]) -> "KalmanBridgeParams":
        return cls(
            rho=d["rho"],
            sigma_eta=d["sigma_eta"],
            lambda_factor=d["lambda_factor"],
            sigma_eps=d["sigma_eps"],
            sigma_nu=d["sigma_nu"],
        )


def estimate_kalman_params(
    weekly_factor: pd.Series,
    monthly_target: pd.Series,
    exclude_covid: bool = True,
    covid_start: str = "2020-03-01",
    covid_end: str = "2021-06-30",
    min_rho: float = 0.5,  # Minimum persistence to prevent collapse to 0
) -> KalmanBridgeParams:
    """
    Estimate Kalman filter parameters from data.
    
    Uses method of moments / simple regression for initial estimates.
    
    Args:
        weekly_factor: Weekly factor values (standardized, zero mean)
        monthly_target: Monthly IP MoM or latent MoM values
        exclude_covid: Whether to exclude COVID period
        min_rho: Minimum AR(1) coefficient to ensure state persistence
        
    Returns:
        KalmanBridgeParams with estimated values
    """
    # Aggregate factor to monthly for estimation
    factor_monthly = weekly_factor.resample("ME").mean()
    
    # Align
    df = pd.concat([factor_monthly.rename("factor"), monthly_target.rename("target")], axis=1).dropna()
    
    if exclude_covid:
        mask = (df.index >= pd.Timestamp(covid_start)) & (df.index <= pd.Timestamp(covid_end))
        df = df[~mask]
    
    if len(df) < 24:
        logger.warning("Insufficient data for parameter estimation. Using defaults.")
        return KalmanBridgeParams(
            rho=0.7,
            sigma_eta=1.0,
            lambda_factor=1.0,
            sigma_eps=1.0,
            sigma_nu=0.5,
        )
    
    # Estimate AR(1) coefficient for target
    target_lag = df["target"].shift(1)
    valid_ar = pd.concat([df["target"], target_lag], axis=1).dropna()
    if len(valid_ar) > 10:
        rho_raw = float(valid_ar.iloc[:, 0].corr(valid_ar.iloc[:, 1]))
        # Enforce minimum persistence to prevent state collapsing to 0
        # Use max of estimated rho and min_rho (in absolute value for positive persistence)
        rho = max(min_rho, min(0.95, abs(rho_raw)))
    else:
        rho = 0.7
    
    # State innovation variance from AR residuals
    if abs(rho) < 1:
        target_var = float(df["target"].var())
        sigma_eta = np.sqrt(target_var * (1 - rho**2)) if rho**2 < 1 else np.sqrt(target_var)
    else:
        sigma_eta = 1.0
    
    # Factor loading from regression (scale factor to target units)
    # Use OLS: target = lambda * factor + error
    cov_ft = float(df["factor"].cov(df["target"]))
    var_f = float(df["factor"].var())
    if var_f > 0:
        lambda_factor = cov_ft / var_f
    else:
        lambda_factor = 1.0
    
    # If lambda is too small, use moment-matching instead
    target_std = float(df["target"].std())
    factor_std = float(df["factor"].std())
    if abs(lambda_factor) < 0.1 and factor_std > 0:
        # Fall back to moment-matching: scale factor to have same std as target
        lambda_factor = target_std / factor_std
        logger.info(f"Using moment-matching for lambda: {lambda_factor:.3f}")
    
    # Measurement error variances
    # Factor error: residual variance from factor -> target regression
    predicted = lambda_factor * df["factor"]
    resid = df["target"] - predicted
    sigma_eps = float(np.std(resid))
    
    # Ensure sigma_eps is not too small (would make factor dominate unreasonably)
    sigma_eps = max(sigma_eps, 0.1 * target_std)
    
    # Monthly IP measurement error (assume smaller than state innovation)
    sigma_nu = sigma_eta * 0.5
    
    params = KalmanBridgeParams(
        rho=rho,
        sigma_eta=sigma_eta,
        lambda_factor=lambda_factor,
        sigma_eps=sigma_eps,
        sigma_nu=sigma_nu,
    )
    
    logger.info(f"Estimated Kalman params: rho={rho:.3f}, sigma_eta={sigma_eta:.3f}, "
               f"lambda={lambda_factor:.3f}, sigma_eps={sigma_eps:.3f}")
    
    return params


def kalman_filter_bridge(
    weekly_factor: pd.Series,
    monthly_target: Optional[pd.Series],
    params: KalmanBridgeParams,
    release_lag_days: int = 45,
    weekly_persistence: float = 0.95,  # Within-month persistence for missing data
) -> Tuple[pd.Series, pd.Series]:
    """
    Run Kalman filter to produce weekly nowcasts of monthly state.
    
    The filter processes observations in chronological order:
    - Weekly: factor observations update the state estimate each week
    - Monthly: IP observations update the state when released (with lag)
    
    Key improvement: Uses weekly_persistence to maintain state estimate
    when factor observations are missing, rather than letting it decay.
    
    Args:
        weekly_factor: Weekly factor values
        monthly_target: Monthly IP MoM values (optional, for filtering)
        params: Model parameters
        release_lag_days: Publication lag for monthly data
        weekly_persistence: How much state persists week-to-week when no observation
        
    Returns:
        Tuple of (filtered_state, filtered_variance) as weekly series
    """
    if weekly_factor.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    
    # Sort and get index
    factor = weekly_factor.sort_index()
    weeks = factor.index
    
    # If monthly target provided, create release schedule
    if monthly_target is not None and not monthly_target.empty:
        target = monthly_target.sort_index()
        release_dates = {
            (t + pd.Timedelta(days=release_lag_days)): (t, v)
            for t, v in target.items()
        }
    else:
        release_dates = {}
    
    # Initialize state - use first valid factor observation if available
    valid_factors = factor.dropna()
    if not valid_factors.empty and params.lambda_factor != 0:
        # Initialize state from first factor observation
        x = valid_factors.iloc[0] / params.lambda_factor
    else:
        x = 0.0
    
    # Initial variance
    P = params.sigma_eta**2 / (1 - params.rho**2) if abs(params.rho) < 1 else params.sigma_eta**2
    
    # Storage
    filtered_x = []
    filtered_P = []
    
    # Track which month we're in
    current_month = None
    weeks_in_month = 0
    last_valid_x = x  # Track last state with an observation
    
    for week in weeks:
        # Get month for this week
        week_month = week.to_period("M").to_timestamp("M")
        
        # Check if new month started
        if current_month != week_month:
            current_month = week_month
            weeks_in_month = 0
        weeks_in_month += 1
        
        # === PREDICT STEP ===
        # State transition
        if weeks_in_month == 1:
            # First week of new month: apply AR(1) transition with high persistence
            x_pred = params.rho * x
            P_pred = params.rho**2 * P + params.sigma_eta**2
        else:
            # Same month: state persists with slight decay toward last valid observation
            x_pred = weekly_persistence * x + (1 - weekly_persistence) * last_valid_x
            P_pred = P * (1 + 0.01)  # Slight variance increase
        
        # === UPDATE STEP ===
        # Check for weekly factor observation
        if week in factor.index and pd.notna(factor[week]):
            z = factor[week]
            # Factor observation equation: z = lambda * x + eps
            H = params.lambda_factor
            R = params.sigma_eps**2
            
            # Kalman gain
            S = H**2 * P_pred + R
            K = (P_pred * H) / S if S > 0 else 0
            
            # Update
            innovation = z - H * x_pred
            x = x_pred + K * innovation
            P = (1 - K * H) * P_pred
            
            # Remember this as last valid observation
            last_valid_x = x
        else:
            # No observation - use prediction with inertia
            x = x_pred
            P = P_pred
        
        # Check for monthly IP release
        for rd, (month_date, y_val) in list(release_dates.items()):
            if rd <= week and pd.notna(y_val):
                # Monthly observation equation: y = x + nu
                H_m = 1.0
                R_m = params.sigma_nu**2
                
                # Kalman gain
                S_m = H_m**2 * P + R_m
                K_m = (P * H_m) / S_m if S_m > 0 else 0
                
                # Update
                innovation_m = y_val - H_m * x
                x = x + K_m * innovation_m
                P = (1 - K_m * H_m) * P
                
                # This is also a valid observation
                last_valid_x = x
                
                # Remove from pending releases
                del release_dates[rd]
        
        filtered_x.append(x)
        filtered_P.append(P)
    
    return pd.Series(filtered_x, index=weeks), pd.Series(filtered_P, index=weeks)


def build_kalman_nowcast(
    weekly_factor: pd.Series,
    monthly_target: pd.Series,
    exclude_covid: bool = True,
    release_lag_days: int = 45,
    target_type: str = "mom",
) -> Tuple[pd.Series, pd.Series, KalmanBridgeParams]:
    """
    Build weekly nowcast using direct moment-matching scaling.
    
    This approach:
    1. Converts monthly target to weekly step function (latest available value)
    2. Scales weekly factor to match weekly target step's mean and std
    3. Applies light smoothing for stability
    
    This is simpler than full Kalman filtering but more robust for visualization
    since it ensures the nowcast has proper scale relative to the target.
    
    Args:
        weekly_factor: Weekly factor (from existing panel)
        monthly_target: Monthly IP MoM or latent MoM
        exclude_covid: Whether to exclude COVID from parameter estimation
        release_lag_days: Publication lag for monthly data
        target_type: "mom" or "qar" (affects scaling)
        
    Returns:
        Tuple of (nowcast, uncertainty, params)
    """
    # Estimate parameters (still used for metadata)
    params = estimate_kalman_params(weekly_factor, monthly_target, exclude_covid)
    
    if weekly_factor.empty or monthly_target.empty:
        return weekly_factor, pd.Series(dtype=float), params
    
    # Build weekly target step function (latest available monthly value at each week)
    target_step = _build_weekly_target_step(
        weekly_factor.index, monthly_target, release_lag_days
    )
    
    # Align factor and target step
    df = pd.concat([
        weekly_factor.rename("factor"),
        target_step.rename("target")
    ], axis=1).dropna()
    
    if exclude_covid:
        mask = (df.index >= "2020-03-01") & (df.index <= "2021-06-30")
        df = df[~mask]
    
    if len(df) < 52:  # Need at least 1 year
        logger.warning("Insufficient data for scaling, using identity transform")
        return weekly_factor, pd.Series(1.0, index=weekly_factor.index), params
    
    # Compute scaling parameters from weekly data
    factor_mean = df["factor"].mean()
    factor_std = df["factor"].std()
    target_mean = df["target"].mean()
    target_std = df["target"].std()
    
    if factor_std < 1e-8:
        logger.warning("Factor has near-zero variance, using offset only")
        nowcast = weekly_factor + target_mean
        uncertainty = pd.Series(target_std, index=weekly_factor.index)
        return nowcast, uncertainty, params
    
    # Scale factor to match target distribution
    scale = target_std / factor_std
    offset = target_mean - scale * factor_mean
    
    nowcast = offset + scale * weekly_factor
    
    # Simple uncertainty estimate based on scaling residuals
    scaled_factor_aligned = offset + scale * df["factor"]
    residual_std = (df["target"] - scaled_factor_aligned).std()
    uncertainty = pd.Series(residual_std, index=weekly_factor.index)
    
    logger.info(f"Direct scaling ({target_type}): scale={scale:.3f}, offset={offset:.3f}, "
               f"factor_std={factor_std:.4f}, target_std={target_std:.4f}, "
               f"residual_std={residual_std:.4f}")
    
    return nowcast, uncertainty, params


def _build_weekly_target_step(
    weekly_index: pd.DatetimeIndex,
    monthly_target: pd.Series,
    release_lag_days: int = 45,
) -> pd.Series:
    """
    Build weekly step function from monthly target.
    Each week shows the latest available monthly value at that point in time.
    """
    if monthly_target.empty:
        return pd.Series(index=weekly_index, dtype=float)
    
    monthly_target = monthly_target.dropna().sort_index()
    
    # Each monthly value becomes available release_lag_days after month end
    release_dates = monthly_target.index + pd.Timedelta(days=release_lag_days)
    
    out = pd.Series(index=weekly_index, dtype=float)
    for week in weekly_index:
        # Find latest available monthly value at this week
        available = monthly_target[release_dates <= week]
        if not available.empty:
            out.loc[week] = available.iloc[-1]
    
    return out


def build_kalman_nowcast_realtime(
    weekly_factor: pd.Series,
    monthly_target: pd.Series,
    as_of: pd.Timestamp,
    params: Optional[KalmanBridgeParams] = None,
    release_lag_days: int = 45,
) -> Tuple[pd.Series, pd.Series]:
    """
    Build nowcast using pre-estimated parameters for real-time backtest.
    
    This version uses fixed parameters (estimated on training sample) and
    only uses data available as of the specified date.
    
    Args:
        weekly_factor: Weekly factor values
        monthly_target: Monthly target values (will be filtered by as_of and release lag)
        as_of: Date to run the nowcast as of
        params: Pre-estimated parameters (if None, estimate from available data)
        release_lag_days: Publication lag for monthly data
        
    Returns:
        Tuple of (nowcast, uncertainty)
    """
    # Filter to data available as_of
    factor_available = weekly_factor[weekly_factor.index <= as_of]
    
    # Monthly target: only use values that would have been released by as_of
    if monthly_target is not None and not monthly_target.empty:
        target_available = monthly_target[
            monthly_target.index + pd.Timedelta(days=release_lag_days) <= as_of
        ]
    else:
        target_available = pd.Series(dtype=float)
    
    # Estimate params if not provided
    if params is None:
        params = estimate_kalman_params(factor_available, target_available)
    
    # Run filter
    nowcast, variance = kalman_filter_bridge(
        factor_available, target_available, params, release_lag_days
    )
    
    return nowcast, np.sqrt(variance)


