"""
Post-Processing Module for Nowcast Output.

IMPORTANT METHODOLOGICAL DISTINCTION:

This module provides smoothing and interpretation layers that should ONLY be
applied AFTER the nowcast is generated. These functions must NOT be used to:

1. Create training targets for the nowcast model
2. Evaluate nowcast accuracy against smoothed targets
3. Generate "latent" targets that are then used for model fitting

The correct workflow is:

    RAW DATA → NOWCAST MODEL → RAW NOWCAST → POST-PROCESSING → VISUALIZATION
                   ↑                              ↓
          (trained on raw IP MoM)        (Henderson smooth for
                                          interpretation only)

If you want to train against a latent/smoothed target, you MUST:
1. Build the target in TRUE vintage time (vintage-by-vintage)
2. Store the filtered state for each as_of date
3. Evaluate against the same real-time filtered state
4. Accept that this requires significant infrastructure

Since that infrastructure doesn't exist, use raw first-release targets
and apply smoothing as post-processing only.
"""

import logging
from typing import Optional, Tuple, Dict

import numpy as np
import pandas as pd

from src.latent_target import henderson_filter

logger = logging.getLogger(__name__)


# =============================================================================
# POST-PROCESSING SMOOTHING FUNCTIONS
# =============================================================================


def smooth_nowcast_henderson(
    nowcast: pd.Series,
    n: int = 13,
    ic_ratio: float = 3.5,
    aggregate_to_monthly: bool = True,
) -> pd.Series:
    """
    Apply Henderson filter to smooth nowcast output for visualization.
    
    ⚠️ WARNING: This is for VISUALIZATION/INTERPRETATION ONLY.
    Do NOT use the smoothed output for:
    - Training the nowcast model
    - Evaluating nowcast accuracy
    - Comparing against official statistics
    
    The Henderson filter is one-sided (no lookahead) but still:
    - Reduces variance artificially
    - Introduces lag compared to raw signal
    - Hides turning points until several periods later
    
    Args:
        nowcast: Raw weekly or monthly nowcast series
        n: Henderson filter length (odd, typically 13 for monthly)
        ic_ratio: I/C ratio (higher = smoother)
        aggregate_to_monthly: If True and input is weekly, aggregate first
    
    Returns:
        Henderson-smoothed nowcast (same frequency as input)
    """
    if nowcast.empty:
        return nowcast.copy()
    
    # Determine if we need to aggregate
    freq = pd.infer_freq(nowcast.index)
    is_weekly = freq and "W" in str(freq).upper()
    
    if is_weekly and aggregate_to_monthly:
        # Aggregate weekly to monthly, smooth, then expand back
        monthly = nowcast.resample("ME").mean().dropna()
        
        if len(monthly) < n:
            logger.warning(f"Insufficient monthly data for Henderson ({len(monthly)} < {n})")
            return nowcast.copy()
        
        smoothed_monthly = henderson_filter(monthly, n=n, ic_ratio=ic_ratio, one_sided=True)
        
        # Forward-fill back to weekly
        return smoothed_monthly.reindex(nowcast.index, method="ffill")
    
    elif len(nowcast) >= n:
        # Apply directly
        return henderson_filter(nowcast, n=n, ic_ratio=ic_ratio, one_sided=True)
    
    else:
        logger.warning(f"Insufficient data for Henderson smoothing ({len(nowcast)} < {n})")
        return nowcast.copy()


def compute_nowcast_uncertainty_band(
    nowcast: pd.Series,
    historical_rmse: float,
    confidence: float = 0.68,
) -> Tuple[pd.Series, pd.Series]:
    """
    Compute uncertainty bands around nowcast.
    
    Uses historical RMSE to construct approximate confidence intervals.
    For 68% CI, bands are +/- 1 RMSE (assuming normality).
    
    Args:
        nowcast: Nowcast series
        historical_rmse: RMSE from backtest evaluation
        confidence: Confidence level (0.68 = ~1 std, 0.95 = ~2 std)
    
    Returns:
        (lower_band, upper_band) series
    """
    from scipy.stats import norm
    
    z = norm.ppf((1 + confidence) / 2)
    width = z * historical_rmse
    
    lower = nowcast - width
    upper = nowcast + width
    
    return lower, upper


def format_nowcast_for_display(
    nowcast: pd.Series,
    precision: int = 2,
    unit: str = "%",
) -> pd.DataFrame:
    """
    Format nowcast for display with helpful metadata.
    
    Returns DataFrame with:
    - date: Date string
    - nowcast: Formatted value with unit
    - direction: "↑" / "↓" / "→" based on change
    """
    df = pd.DataFrame({
        "date": nowcast.index.strftime("%Y-%m-%d"),
        "value": nowcast.round(precision),
    })
    
    df["nowcast"] = df["value"].apply(lambda x: f"{x:+.{precision}f}{unit}" if pd.notna(x) else "N/A")
    
    changes = nowcast.diff()
    df["direction"] = changes.apply(
        lambda x: "↑" if x > 0.01 else ("↓" if x < -0.01 else "→") if pd.notna(x) else ""
    )
    
    return df[["date", "nowcast", "direction"]]


# =============================================================================
# INTERPRETATION HELPERS
# =============================================================================


def classify_growth_regime(
    nowcast: pd.Series,
    thresholds: Optional[Dict[str, float]] = None,
) -> pd.Series:
    """
    Classify nowcast into growth regimes for interpretation.
    
    Default thresholds for IP MoM (%):
    - Strong contraction: < -1.0
    - Contraction: -1.0 to -0.2
    - Stagnation: -0.2 to +0.2
    - Expansion: +0.2 to +1.0
    - Strong expansion: > +1.0
    
    Args:
        nowcast: Nowcast series (in % units)
        thresholds: Optional custom thresholds dict
    
    Returns:
        Categorical series with regime labels
    """
    if thresholds is None:
        thresholds = {
            "strong_contraction": -1.0,
            "contraction": -0.2,
            "stagnation": 0.2,
            "expansion": 1.0,
        }
    
    def classify(x):
        if pd.isna(x):
            return "unknown"
        elif x < thresholds["strong_contraction"]:
            return "strong_contraction"
        elif x < thresholds["contraction"]:
            return "contraction"
        elif x < thresholds["stagnation"]:
            return "stagnation"
        elif x < thresholds["expansion"]:
            return "expansion"
        else:
            return "strong_expansion"
    
    return nowcast.apply(classify)


def compute_trend_signal(
    nowcast: pd.Series,
    short_window: int = 4,
    long_window: int = 13,
) -> pd.Series:
    """
    Compute trend signal from short vs long moving average.
    
    Positive = short MA > long MA (momentum improving)
    Negative = short MA < long MA (momentum deteriorating)
    
    This is for INTERPRETATION only - do not use for trading or
    definitive cycle dating.
    
    Args:
        nowcast: Weekly nowcast series
        short_window: Short MA window (weeks)
        long_window: Long MA window (weeks)
    
    Returns:
        Trend signal series
    """
    short_ma = nowcast.rolling(short_window, min_periods=1).mean()
    long_ma = nowcast.rolling(long_window, min_periods=1).mean()
    
    return short_ma - long_ma


# =============================================================================
# COMPARISON UTILITIES
# =============================================================================


def compare_raw_vs_smoothed(
    raw_nowcast: pd.Series,
    smoothed_nowcast: pd.Series,
    target: pd.Series,
) -> pd.DataFrame:
    """
    Create comparison table showing raw vs smoothed nowcast against target.
    
    This helps demonstrate why smoothed targets are problematic for training:
    - Raw nowcast tracks turning points faster
    - Smoothed nowcast has artificial lag
    - Metrics against raw target will differ from metrics against smoothed target
    
    Args:
        raw_nowcast: Unsmoothed nowcast
        smoothed_nowcast: Henderson-smoothed nowcast (POST-PROCESSING)
        target: Actual target values (should be RAW, not smoothed)
    
    Returns:
        DataFrame with comparison statistics
    """
    df = pd.concat([
        raw_nowcast.rename("raw_nowcast"),
        smoothed_nowcast.rename("smoothed_nowcast"),
        target.rename("target"),
    ], axis=1).dropna()
    
    if df.empty:
        return pd.DataFrame()
    
    raw_error = df["raw_nowcast"] - df["target"]
    smooth_error = df["smoothed_nowcast"] - df["target"]
    
    comparison = pd.DataFrame({
        "metric": [
            "N observations",
            "Raw RMSE",
            "Smoothed RMSE",
            "Raw MAE",
            "Smoothed MAE",
            "Raw correlation",
            "Smoothed correlation",
            "Raw dir accuracy",
            "Smoothed dir accuracy",
        ],
        "value": [
            len(df),
            float(np.sqrt(np.mean(raw_error ** 2))),
            float(np.sqrt(np.mean(smooth_error ** 2))),
            float(np.mean(np.abs(raw_error))),
            float(np.mean(np.abs(smooth_error))),
            float(df["raw_nowcast"].corr(df["target"])),
            float(df["smoothed_nowcast"].corr(df["target"])),
            float(np.mean(np.sign(df["raw_nowcast"]) == np.sign(df["target"]))),
            float(np.mean(np.sign(df["smoothed_nowcast"]) == np.sign(df["target"]))),
        ],
    })
    
    return comparison


# =============================================================================
# DOCUMENTATION
# =============================================================================

METHODOLOGY_NOTE = """
POST-PROCESSING vs TRAINING TARGETS: A Critical Distinction
============================================================

This module provides smoothing functions for VISUALIZATION and INTERPRETATION.
These should NEVER be used to create training targets.

WHY SMOOTHED TARGETS ARE PROBLEMATIC FOR TRAINING:

1. Look-Ahead Bias (even with "one-sided" filters)
   - Henderson and HP filters use future data implicitly through parameter estimation
   - The filter is re-applied each time new data arrives, revising historical values
   - Evaluation against today's smoothed series != evaluation at the time

2. Vintage Inconsistency
   - True real-time evaluation requires storing the filtered state at each as_of date
   - Current infrastructure doesn't support this
   - Comparing nowcast at date W against today's filtered value at W is contaminated

3. Variance Compression
   - Smoothed targets have lower variance than raw data
   - Nowcasts trained on smoothed targets appear more accurate than they are
   - Real-time forecasting ability is overstated

4. Lag Amplification
   - One-sided filters have inherent lag (by construction)
   - Nowcasts targeting lagged signals will also lag
   - This lag compounds with the nowcast's own signal extraction lag

CORRECT METHODOLOGY:

For training:
    target = RAW IP MoM (first-release or current vintage)
    
For evaluation:
    compare nowcast against RAW target (same vintage alignment)
    
For visualization:
    Apply Henderson post-processing to NOWCAST OUTPUT (not target)
    Display both raw and smoothed for transparency
    
For latent analysis (if infrastructure exists):
    Store filtered state at each as_of date
    Evaluate against that exact stored state
    Accept reduced responsiveness as a design choice
"""










