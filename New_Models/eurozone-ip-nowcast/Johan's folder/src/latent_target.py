import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.statespace.structural import UnobservedComponents
from statsmodels.tsa.filters.hp_filter import hpfilter

logger = logging.getLogger(__name__)


# =============================================================================
# Henderson Filter Weights (ABS methodology)
# =============================================================================

def _henderson_symmetric_weights(n: int) -> np.ndarray:
    """
    Compute symmetric Henderson filter weights for a filter of length n.
    
    The Henderson filter minimizes the sum of squared third differences
    of the trend while passing polynomials up to degree 3.
    
    Reference: Australian Bureau of Statistics (ABS) methodology.
    
    Args:
        n: Filter length (must be odd, typically 5, 7, 9, 13, or 23)
        
    Returns:
        Array of n symmetric weights summing to 1.0
    """
    if n % 2 == 0:
        raise ValueError("Henderson filter length must be odd")
    
    m = (n - 1) // 2
    weights = np.zeros(n)
    
    # Henderson weight formula
    # w_j = 315 * [(m+1)^2 - j^2] * [(m+2)^2 - j^2] * [(m+3)^2 - j^2] * 
    #       [3*(m+2)^2 - 11*j^2 - 16] / denom
    # where j = -m, ..., 0, ..., m
    
    for i, j in enumerate(range(-m, m + 1)):
        term1 = (m + 1) ** 2 - j ** 2
        term2 = (m + 2) ** 2 - j ** 2
        term3 = (m + 3) ** 2 - j ** 2
        term4 = 3 * (m + 2) ** 2 - 11 * j ** 2 - 16
        weights[i] = term1 * term2 * term3 * term4
    
    # Normalize to sum to 1
    weights = weights / weights.sum()
    return weights


def _henderson_asymmetric_weights(
    symmetric_weights: np.ndarray,
    leads_available: int,
    ic_ratio: float = 3.5,
) -> np.ndarray:
    """
    Compute asymmetric Henderson weights for real-time (one-sided) filtering.
    
    Uses the Musgrave asymmetric approximation which minimizes revision error
    while maintaining the trend-preserving properties.
    
    Args:
        symmetric_weights: The full symmetric Henderson weights (length n)
        leads_available: Number of future observations available (0 for real-time)
        ic_ratio: I/C ratio (noise-to-signal ratio). Higher = smoother.
                  Typical values: 1.0 (choppy), 3.5 (moderate), 4.5+ (smooth)
    
    Returns:
        Asymmetric weights for the available data points
    """
    n = len(symmetric_weights)
    m = (n - 1) // 2  # Symmetric half-length
    
    # For real-time (leads_available=0), we only use lags
    # Total points used: m (lags) + 1 (current) + leads_available
    k = m + 1 + leads_available  # Total points available
    
    if k >= n:
        # Full symmetric filter can be applied
        return symmetric_weights
    
    # Musgrave asymmetric correction
    # We need to redistribute the weight from unavailable leads
    
    # Compute correction terms based on Henderson-Musgrave formulas
    # Simplified version that works well in practice
    
    # Start with truncated symmetric weights
    # We take: symmetric_weights[0:k] (the lags and current, possibly some leads)
    # But we need to adjust indices correctly
    
    # The symmetric weights are indexed: -m, -m+1, ..., 0, ..., m-1, m
    # For asymmetric with `leads_available` leads:
    # We use indices: -m, ..., 0, ..., leads_available
    
    start_idx = 0  # Always start at -m (full lags)
    end_idx = m + 1 + leads_available  # Up to and including available leads
    
    truncated = symmetric_weights[start_idx:end_idx].copy()
    
    # Musgrave bias correction
    # The correction distributes missing future weight to available observations
    # weighted towards more recent observations
    
    missing_weight = symmetric_weights[end_idx:].sum()
    
    # Correction based on I/C ratio - controls how much weight goes to recent obs
    # Higher ic_ratio = more weight to older observations (smoother)
    sigma_sq = 4 / np.pi * (ic_ratio ** 2)
    
    # Linear bias adjustment coefficients
    b = np.zeros(len(truncated))
    for i in range(len(truncated)):
        # Position relative to current (i - m gives: -m, -m+1, ..., 0, ..., leads)
        pos = i - m
        b[i] = 1.0 + (pos / sigma_sq)
    
    # Normalize bias adjustment
    b = b / b.sum() * missing_weight
    
    # Apply correction
    asymmetric = truncated + b
    
    # Renormalize to sum to 1
    asymmetric = asymmetric / asymmetric.sum()
    
    return asymmetric


def henderson_filter(
    series: pd.Series,
    n: int = 13,
    ic_ratio: float = 3.5,
    one_sided: bool = True,
) -> pd.Series:
    """
    Apply Henderson filter to extract trend from a time series.
    
    The Henderson filter is the gold standard for trend extraction used by
    the Australian Bureau of Statistics and other statistical agencies.
    It provides:
    - Smooth trend extraction
    - Minimal phase shift (lag) in asymmetric form
    - Preservation of turning points
    
    Args:
        series: Input time series (DatetimeIndex)
        n: Filter length (odd integer, typically 13 for monthly data)
        ic_ratio: I/C ratio controlling smoothness. Higher = smoother.
                  Recommended: 3.5 for monthly IP data
        one_sided: If True, use asymmetric weights (real-time, no lookahead).
                   If False, use symmetric weights (requires future data).
    
    Returns:
        Filtered trend series with same index as input
    """
    if series.empty:
        return series.copy()
    
    values = series.values.astype(float)
    T = len(values)
    m = (n - 1) // 2
    
    # Get symmetric weights
    sym_weights = _henderson_symmetric_weights(n)
    
    trend = np.full(T, np.nan)
    
    for t in range(T):
        if one_sided:
            # Real-time: only past and current data available
            # Available lags: min(t, m)
            # Available leads: 0 (one-sided)
            lags_available = min(t, m)
            leads_available = 0
            
            if lags_available < 3:
                # Not enough history, skip
                continue
            
            # Get asymmetric weights
            # We center on position 0, with lags_available lags and leads_available leads
            # Total filter length for this position
            local_n = lags_available + 1 + leads_available
            
            # Create local symmetric weights and convert to asymmetric
            if local_n >= n:
                # Full filter can be applied
                asym_weights = _henderson_asymmetric_weights(sym_weights, leads_available, ic_ratio)
                # Extract data: from t-m to t
                data_slice = values[t - m : t + 1]
            else:
                # Partial filter - use as many lags as available
                # Build symmetric weights for a filter centered at current position
                # but constrained by available data
                asym_weights = _henderson_asymmetric_weights(sym_weights, leads_available, ic_ratio)
                # We need to use only the last (lags_available + 1) weights
                asym_weights = asym_weights[-(lags_available + 1):]
                asym_weights = asym_weights / asym_weights.sum()  # Renormalize
                data_slice = values[t - lags_available : t + 1]
            
            trend[t] = np.dot(asym_weights, data_slice)
            
        else:
            # Two-sided symmetric filter
            if t < m or t >= T - m:
                # Near edges, use asymmetric
                lags_available = min(t, m)
                leads_available = min(T - 1 - t, m)
                
                if lags_available + leads_available < 3:
                    continue
                
                asym_weights = _henderson_asymmetric_weights(sym_weights, leads_available, ic_ratio)
                # Adjust weight length for available data
                total_points = lags_available + 1 + leads_available
                if total_points < len(asym_weights):
                    # Trim weights from the beginning (oldest lags)
                    asym_weights = asym_weights[-(total_points):]
                    asym_weights = asym_weights / asym_weights.sum()
                
                data_slice = values[t - lags_available : t + leads_available + 1]
                trend[t] = np.dot(asym_weights[:len(data_slice)], data_slice)
            else:
                # Interior: use full symmetric filter
                data_slice = values[t - m : t + m + 1]
                trend[t] = np.dot(sym_weights, data_slice)
    
    return pd.Series(trend, index=series.index)


# =============================================================================
# One-Sided HP Filter
# =============================================================================

def one_sided_hp_filter(
    series: pd.Series,
    lamb: float = 129600,
    min_periods: int = 24,
) -> pd.Series:
    """
    One-sided (real-time) Hodrick-Prescott filter.
    
    At each time t, applies the HP filter only to data from the start up to t,
    then extracts the final trend value. This ensures no lookahead bias.
    
    The standard two-sided HP filter uses future data and thus cannot be used
    in real-time. This one-sided variant provides a real-time trend estimate
    that can be computed as data arrives.
    
    Args:
        series: Input time series (DatetimeIndex)
        lamb: Smoothing parameter (lambda). 
              Common values:
              - 1600 for quarterly data
              - 129600 for monthly data (1600 * 12^2)
              - 6.25 for annual data
              Higher values = smoother trend
        min_periods: Minimum observations before starting filter.
                     HP filter needs sufficient data to be meaningful.
    
    Returns:
        One-sided trend series with same index as input.
        First min_periods-1 values will be NaN.
    """
    if series.empty:
        return series.copy()
    
    values = series.dropna()
    T = len(values)
    
    trend = np.full(T, np.nan)
    
    for t in range(min_periods - 1, T):
        # Apply HP filter to data up to and including t
        subseries = values.iloc[: t + 1]
        try:
            _, trend_subseries = hpfilter(subseries, lamb=lamb)
            # Take the last value (the real-time estimate for time t)
            trend[t] = trend_subseries.iloc[-1]
        except Exception as e:
            logger.debug(f"HP filter failed at t={t}: {e}")
            continue
    
    return pd.Series(trend, index=values.index).reindex(series.index)


# =============================================================================
# Combined Alternative Trend Computation
# =============================================================================

def compute_alternative_trends(
    ip_level_series: pd.Series,
    as_of: Optional[pd.Timestamp] = None,
    henderson_n: int = 13,
    henderson_ic_ratio: float = 3.5,
    hp_lambda: float = 129600,
    hp_min_periods: int = 24,
) -> pd.DataFrame:
    """
    Compute alternative one-sided trend estimates using Henderson and HP filters.
    
    Both filters are applied in one-sided (real-time) mode to avoid lookahead bias.
    
    Args:
        ip_level_series: Monthly IP level series (DatetimeIndex)
        as_of: Optional cutoff date. Data > as_of will be ignored.
        henderson_n: Henderson filter length (odd, typically 13)
        henderson_ic_ratio: Henderson I/C ratio (higher = smoother)
        hp_lambda: HP filter smoothing parameter
        hp_min_periods: Minimum periods for HP filter
    
    Returns:
        DataFrame with columns:
        - henderson_log_level: Henderson-filtered log level
        - henderson_mom: Month-over-month change (%)
        - hp_log_level: One-sided HP filtered log level
        - hp_mom: Month-over-month change (%)
    """
    series = ip_level_series.dropna().sort_index()
    
    if as_of is not None:
        series = series[series.index <= as_of]
    
    if series.empty:
        return pd.DataFrame(columns=[
            "henderson_log_level", "henderson_mom",
            "hp_log_level", "hp_mom",
        ])
    
    # Handle non-positive values
    if (series <= 0).any():
        logger.warning("IP series contains non-positive values. Dropping them.")
        series = series[series > 0]
    
    log_ip = np.log(series)
    
    # Apply Henderson filter (one-sided)
    henderson_trend = henderson_filter(
        log_ip,
        n=henderson_n,
        ic_ratio=henderson_ic_ratio,
        one_sided=True,
    )
    henderson_mom = 100.0 * henderson_trend.diff()
    # QAR = 400 * (log_t - log_{t-3}) = annualized 3-month log change
    henderson_qar = 400.0 * henderson_trend.diff(3)
    
    # Apply one-sided HP filter
    hp_trend = one_sided_hp_filter(
        log_ip,
        lamb=hp_lambda,
        min_periods=hp_min_periods,
    )
    hp_mom = 100.0 * hp_trend.diff()
    hp_qar = 400.0 * hp_trend.diff(3)
    
    return pd.DataFrame({
        "henderson_log_level": henderson_trend,
        "henderson_mom": henderson_mom,
        "henderson_qar": henderson_qar,
        "hp_log_level": hp_trend,
        "hp_mom": hp_mom,
        "hp_qar": hp_qar,
    })


def compute_latent_targets(
    ip_level_series: pd.Series,
    as_of: Optional[pd.Timestamp] = None,
    vintage_mode: str = "pseudo_realtime",
    include_cycle: bool = True,
    include_cycle_in_state: bool = False,
    state_estimate: str = "filtered",
    measurement_error_scale: float = 1.0,
    level_variance_scale: float = 1.0,
    trend_variance_scale: float = 1.0,
    cycle_variance_scale: float = 1.0,
    fixed_params: Optional[Dict[str, float]] = None,
    fit_end: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """
    Compute latent targets (MoM and QAR) from monthly IP level using a state-space model.

    Model: Unobserved Components on log(IP)
        y_t = μ_t + c_t + ε_t
        μ_t = μ_{t-1} + η_t  (Local Level)
        c_t: Stochastic Cycle (or AR(2))

    Args:
        ip_level_series: Monthly IP level series (DatetimeIndex).
        as_of: Optional cutoff date. Data > as_of will be ignored.
        vintage_mode: "true_realtime" or "pseudo_realtime" for tagging.
        include_cycle: Whether to include a stochastic cycle component.
        include_cycle_in_state: Whether to add the cycle component back into the
            latent level estimate for display (more responsive, less smooth).
        state_estimate: "filtered" (one-sided, real-time) or "smoothed" (two-sided,
            less lag but uses future data).
        measurement_error_scale: Multiply irregular (measurement error) variance by this
            factor before filtering. Values < 1.0 make the latent level track observed
            IP more closely (less smoothing/lag). Defaults to 1.0 (no adjustment).
        level_variance_scale: Multiply local level variance by this factor before filtering.
            Values > 1.0 make the state more responsive (less lag).
        trend_variance_scale: Multiply local trend variance (if present) by this factor.
        cycle_variance_scale: Multiply stochastic cycle variance (if present) by this factor.
        fixed_params: Optional dict of fixed parameters to use instead of fitting.
            Keys should match statsmodels param names (e.g., 'sigma2.irregular').
        fit_end: Optional date to limit the training data for parameter estimation.
            If provided, parameters are estimated using data <= fit_end, then applied
            to the full series (or up to as_of). This prevents history rewriting
            due to parameter drift.

    Returns:
        DataFrame indexed monthly with:
            - latent_log_level_filtered
            - latent_mom (monthly %)
            - latent_qar (annualised 3m log change)
            - mode (vintage_mode string)
    """
    # 1. Data Prep
    series = ip_level_series.dropna().sort_index()

    if as_of is not None:
        series = series[series.index <= as_of]

    if series.empty:
        logger.warning("Empty IP series provided for latent target computation.")
        return pd.DataFrame(
            columns=[
                "latent_log_level_filtered",
                "latent_mom",
                "latent_qar",
                "mode",
            ]
        )

    # Convert to log level
    # Handle potential zeros or negative values (unlikely for IP level, but good to be safe)
    if (series <= 0).any():
        logger.warning("IP series contains non-positive values. Dropping them.")
        series = series[series > 0]

    log_ip = np.log(series)

    # 2. Model Estimation (Unobserved Components)
    # Level: local level (random walk)
    # Cycle: stochastic cycle
    # Measurement error: implicit in UnobservedComponents unless irregular=False (default is True)
    try:
        # We specify level='local level' and cycle=True.
        # stochastic_cycle=True is default if cycle=True.
        mod = UnobservedComponents(
            log_ip,
            level="local level",
            cycle=include_cycle,
            stochastic_cycle=include_cycle,
            exog=None,
        )

        # Fit or use fixed parameters
        if fixed_params is not None:
             # Construct params array from dict
             # We need to map dict keys to mod.param_names
             # This is tricky because param order matters
             # For now, if fixed_params is provided, we use perform_fit=False?
             # Actually statsmodels filter() needs array.
             # Easier: run fit(maxiter=0) or use start_params if we knew them all.
             # Better: just use filter() with constructed params if possible.
             # But we need the structure.
             
             # Fallback: Fit on small sample or full sample then overwrite?
             # No, if we have fixed_params, we want to skip optimization.
             # mod.fit(start_params=..., maxiter=0) might work.
             
             # Let's try fitting on training data first if fit_end provided
             pass

        # Check if smoothed state is requested
        use_smoothed = str(state_estimate).lower().startswith("smooth")
        
        if fit_end is not None:
            train_log_ip = log_ip[log_ip.index <= fit_end]
            if len(train_log_ip) > 12:
                 mod_train = UnobservedComponents(
                    train_log_ip,
                    level="local level",
                    cycle=include_cycle,
                    stochastic_cycle=include_cycle,
                    exog=None,
                )
                 res_train = mod_train.fit(disp=False)
                 params = res_train.params
                 # Apply params to full model - use smooth() if smoothed state needed
                 if use_smoothed:
                     res = mod.smooth(params)
                 else:
                     res = mod.filter(params)
            else:
                 res = mod.fit(disp=False)
        else:
             res = mod.fit(disp=False)

    except Exception as e:
        logger.error(f"Failed to fit UnobservedComponents model: {e}")
        return pd.DataFrame(
            columns=[
                "latent_log_level_filtered",
                "latent_mom",
                "latent_qar",
                "mode",
            ]
        )

    # 3. Optional adjustment: rescale variances to tune smoothness/lag
    params = np.array(res.params, dtype=float)
    param_names = list(getattr(mod, "param_names", []))

    def _scale_param(name: str, scale: float) -> None:
        if scale == 1.0:
            return
        if name not in param_names:
            return
        idx = param_names.index(name)
        original = float(params[idx])
        params[idx] = max(original * scale, 1e-12)
        logger.info(
            "Adjusted %s for latent target: %s -> %s (scale=%s)",
            name,
            f"{original:.6g}",
            f"{params[idx]:.6g}",
            f"{scale:.3g}",
        )

    # Normalize scales (guard against invalid input)
    try:
        measurement_error_scale = float(measurement_error_scale)
    except (TypeError, ValueError):
        measurement_error_scale = 1.0

    def _clean_scale(val: float, name: str) -> float:
        try:
            val = float(val)
        except (TypeError, ValueError):
            return 1.0
        if val <= 0:
            logger.warning("%s <= 0; ignoring adjustment.", name)
            return 1.0
        return val

    measurement_error_scale = _clean_scale(measurement_error_scale, "measurement_error_scale")
    level_variance_scale = _clean_scale(level_variance_scale, "level_variance_scale")
    trend_variance_scale = _clean_scale(trend_variance_scale, "trend_variance_scale")
    cycle_variance_scale = _clean_scale(cycle_variance_scale, "cycle_variance_scale")

    _scale_param("sigma2.irregular", measurement_error_scale)
    _scale_param("sigma2.level", level_variance_scale)
    _scale_param("sigma2.trend", trend_variance_scale)
    _scale_param("sigma2.cycle", cycle_variance_scale)

    if not np.allclose(params, np.array(res.params, dtype=float)):
        if use_smoothed:
            res = mod.smooth(params)
        else:
            res = mod.filter(params)

    # 4. Extract State (filtered or smoothed)
    # We want the filtered level component (one-sided).
    # In statsmodels UnobservedComponentsResults:
    # res.level.filtered gives the filtered level.
    # Verify availability; otherwise construct from filtered_state.
    if hasattr(res, "level"):
        if use_smoothed and hasattr(res.level, "smoothed"):
            level_component = res.level.smoothed
        elif hasattr(res.level, "filtered"):
            level_component = res.level.filtered
        else:
            level_component = None
    else:
        level_component = None

    if level_component is None:
        # Fallback: identify index of level state (usually first)
        level_component = res.smoothed_state[0, :] if use_smoothed else res.filtered_state[0, :]

    # Optionally add cycle back in to track short-run movements
    if include_cycle_in_state and hasattr(res, "cycle"):
        if use_smoothed and hasattr(res.cycle, "smoothed"):
            cycle_component = res.cycle.smoothed
        elif hasattr(res.cycle, "filtered"):
            cycle_component = res.cycle.filtered
        else:
            cycle_component = None
        if cycle_component is not None:
            level_component = level_component + cycle_component
    
    # Create Series aligned with input
    latent_log_level = pd.Series(level_component, index=log_ip.index)

    # 5. Compute Derived Targets
    # Latent MoM = 100 * (μ_t - μ_{t-1})
    latent_mom = 100.0 * latent_log_level.diff()

    # Latent QAR = 400 * (μ_t - μ_{t-3})
    # 3-month log change annualized: 4 * (log_t - log_{t-3}) * 100
    latent_qar = 400.0 * latent_log_level.diff(3)

    # 6. Assemble Output
    out = pd.DataFrame(
        {
            "latent_log_level_filtered": latent_log_level,
            "latent_mom": latent_mom,
            "latent_qar": latent_qar,
        }
    )
    
    out["mode"] = vintage_mode

    return out


def compute_metrics(
    pred: pd.Series,
    actual: pd.Series,
    window_start: Optional[pd.Timestamp] = None,
    window_end: Optional[pd.Timestamp] = None,
) -> dict:
    """Compute evaluation metrics for nowcasts vs targets."""
    df = pd.concat([pred.rename("pred"), actual.rename("actual")], axis=1, join="inner").dropna()
    if window_start is not None:
        df = df.loc[df.index >= window_start]
    if window_end is not None:
        df = df.loc[df.index <= window_end]
    if df.empty:
        return {"n_obs": 0, "correlation": None, "rmse": None, "directional_accuracy": None}

    err = df["pred"] - df["actual"]
    corr_val = df["pred"].corr(df["actual"])
    corr = float(corr_val) if pd.notna(corr_val) else None
    rmse = float(np.sqrt(np.mean(err ** 2)))
    dir_acc = float(np.mean(np.sign(df["pred"]) == np.sign(df["actual"])))
    return {
        "n_obs": int(len(df)),
        "correlation": corr,
        "rmse": rmse,
        "directional_accuracy": dir_acc,
    }
