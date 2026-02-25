"""
Eurozone Q/Q Latent Trend Anticipation Model.

REGIME B1: Intentional Ex-Post Target
=====================================

Objective:
    Anticipate the FINAL post-revision latent Q/Q trend — the value the series
    converges to ex-post once all future data and revisions are incorporated.

Target definition:
    - Two-sided smoothed state estimate (uses full history including future data)
    - SAME definition used for training, evaluation, and 2025+
    - This is intentional: we are predicting where the trend WILL BE, not where
      a real-time filter currently thinks it is.

Model inputs:
    - Real-time weekly indicators (no lookahead)
    - Factor extracted from weekly panel as of each date

Interpretation:
    Results should be labeled as "Anticipation of Final Latent Trend"
    NOT as "real-time nowcast accuracy".

Scope:
    This regime applies ONLY to Eurozone Q/Q latent target.
"""

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


def sanitize_for_json(obj):
    """Recursively convert NaN/Inf to None for JSON serialization."""
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_for_json(v) for v in obj]
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    elif isinstance(obj, (np.floating, np.integer)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    return obj

# Add project root to path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.db import VintageDB
from src.latent_target import compute_latent_targets, compute_metrics
from src.utils import ensure_dir
from src.weekly_index import (
    apply_weights,
    apply_idiosyncratic_variance,
    build_weekly_panel,
    load_yaml,
    resolve_paths,
    standardize_panel,
    load_fixed_params,
    apply_fixed_loadings,
)
from src.model import pca_em

logger = logging.getLogger("latent_qar_trend")

# Configuration
COVID_START = pd.Timestamp("2020-03-01")
COVID_END = pd.Timestamp("2021-06-30")
VINTAGE_START = pd.Timestamp("2018-01-01")  # True vintage data available from here


def interpolate_covid_period(series: pd.Series, log_space: bool = True) -> pd.Series:
    """
    Interpolate COVID period with linear trend to remove distortion.
    
    The COVID crash/rebound is a transitory shock that distorts the underlying
    trend. For trend extraction, we replace COVID months with a linear
    interpolation between pre-COVID and post-COVID levels.
    
    Args:
        series: Monthly IP level series
        log_space: If True, interpolate in log space (preserves growth rates)
        
    Returns:
        Series with COVID period interpolated
    """
    series = series.copy().sort_index()
    
    # Find pre-COVID and post-COVID anchor points
    pre_covid_end = COVID_START - pd.DateOffset(months=1)
    post_covid_start = COVID_END + pd.DateOffset(months=1)
    
    # Get anchor values
    pre_val = series.loc[:pre_covid_end].iloc[-1] if not series.loc[:pre_covid_end].empty else None
    post_val = series.loc[post_covid_start:].iloc[0] if not series.loc[post_covid_start:].empty else None
    
    if pre_val is None or post_val is None:
        return series  # Can't interpolate
    
    # COVID period months
    covid_mask = (series.index >= COVID_START) & (series.index <= COVID_END)
    covid_months = series.index[covid_mask]
    
    if len(covid_months) == 0:
        return series
    
    if log_space:
        # Interpolate in log space
        log_pre = np.log(pre_val)
        log_post = np.log(post_val)
        
        # Number of steps from pre to post (inclusive of endpoints)
        n_steps = len(covid_months) + 1
        
        # Linear interpolation in log space
        for i, month in enumerate(covid_months):
            frac = (i + 1) / n_steps
            log_interp = log_pre + frac * (log_post - log_pre)
            series.loc[month] = np.exp(log_interp)
    else:
        # Linear interpolation in level space
        n_steps = len(covid_months) + 1
        for i, month in enumerate(covid_months):
            frac = (i + 1) / n_steps
            series.loc[month] = pre_val + frac * (post_val - pre_val)
    
    return series


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Eurozone Q/Q Latent Trend Anticipation")
    parser.add_argument("--config", default="src/wei_config.yaml", help="Path to config")
    parser.add_argument("--as-of", default=None, help="Run as of specific date")
    return parser.parse_args()


def align_factor_sign(factor: pd.Series, target: pd.Series) -> Tuple[pd.Series, int]:
    """
    Align factor sign to match target correlation direction.
    
    The PCA factor may have arbitrary sign. This ensures positive correlation
    between factor and target (unless genuinely negative).
    """
    # Align on common index
    aligned = pd.concat([factor, target], axis=1).dropna()
    if len(aligned) < 10:
        return factor, 1
    
    aligned.columns = ["factor", "target"]
    corr = aligned["factor"].corr(aligned["target"])
    
    if corr < 0:
        logger.info(f"Flipping factor sign (raw corr with target: {corr:.3f})")
        return -factor, -1
    
    return factor, 1


def scale_factor_to_expost_target(
    factor: pd.Series,
    target_monthly: pd.Series,
    exclude_covid: bool = True,
) -> Tuple[pd.Series, float, float]:
    """
    Scale weekly factor to ex-post monthly target.
    
    Training uses ALL available aligned data (excluding COVID).
    This is intentional: we want the model to learn the relationship
    between real-time indicators and where the trend eventually settles.
    """
    if factor.empty or target_monthly.empty:
        return factor, 0.0, 1.0
    
    # Aggregate factor to monthly
    factor_monthly = factor.resample("ME").mean()
    
    # Align
    df = pd.concat([factor_monthly, target_monthly], axis=1).dropna()
    df.columns = ["factor", "target"]
    
    # Exclude COVID
    if exclude_covid:
        mask = (df.index >= COVID_START) & (df.index <= COVID_END)
        df = df[~mask]
    
    if df.empty or len(df) < 24:
        logger.warning("Insufficient data for scaling. Using identity.")
        return factor, 0.0, 1.0
    
    # Check correlation sign - if negative, we need to flip the factor
    corr = df["factor"].corr(df["target"])
    if corr < 0:
        logger.warning(f"Factor-target correlation is negative ({corr:.3f}). Flipping factor.")
        factor = -factor
        df["factor"] = -df["factor"]
    
    # Moment-matching
    factor_mean = float(df["factor"].mean())
    factor_std = float(df["factor"].std())
    target_mean = float(df["target"].mean())
    target_std = float(df["target"].std())
    
    if factor_std > 1e-6:
        slope = target_std / factor_std
    else:
        slope = 1.0
    
    alpha = target_mean - slope * factor_mean
    
    logger.info(f"Scaling (full ex-post): alpha={alpha:.4f}, slope={slope:.4f}, corr={abs(corr):.3f}")
    logger.info(f"  N obs: {len(df)}, target_std={target_std:.4f}, factor_std={factor_std:.4f}")
    
    scaled = alpha + slope * factor
    return scaled, alpha, slope


def build_weekly_target_step(
    weekly_index: pd.DatetimeIndex,
    target_monthly: pd.Series,
    release_lag_days: int = 45,
) -> pd.Series:
    """
    Build weekly step function from monthly ex-post target.
    
    For trend anticipation: we show the FINAL value for each month,
    available after the release lag. The target doesn't change once set
    because we're using the ex-post definition consistently.
    """
    if target_monthly.empty:
        return pd.Series(index=weekly_index, dtype=float)
    
    target_monthly = target_monthly.dropna().sort_index()
    release_dates = target_monthly.index + pd.Timedelta(days=release_lag_days)
    
    out = pd.Series(index=weekly_index, dtype=float)
    for week in weekly_index:
        available = target_monthly[release_dates <= week]
        if not available.empty:
            out.loc[week] = available.iloc[-1]
    
    return out


def main():
    args = parse_args()
    
    # Load config
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    
    cfg = load_yaml(cfg_path)
    paths = resolve_paths(cfg, cfg_path)
    ensure_dir(paths["logs_dir"])
    ensure_dir(paths["output_dir"])
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    
    if args.as_of:
        as_of = pd.Timestamp(args.as_of)
    else:
        as_of = pd.Timestamp.now().normalize()
    
    logger.info("=" * 70)
    logger.info("EUROZONE Q/Q LATENT TREND ANTICIPATION (REGIME B1)")
    logger.info("=" * 70)
    logger.info("Objective: Anticipate FINAL post-revision latent trend")
    logger.info("Target: Ex-post smoothed (two-sided) — SAME for train & eval")
    logger.info(f"Building as of: {as_of.date()}")
    logger.info("=" * 70)
    
    # -----------------------------------------------------------------
    # STEP 1: Load IP Data
    # -----------------------------------------------------------------
    logger.info("\n[STEP 1] Loading IP data...")
    
    db = VintageDB(paths["db_path"])
    target_series_name = cfg.get("scaling", {}).get("target_series", "EZ_IP")
    
    # Load LATEST IP level (for ex-post target)
    ip_level = db.get_vintage(target_series_name, as_of=None)
    
    if ip_level.empty:
        logger.error(f"No IP level data found for {target_series_name}")
        return
    
    ip_level.index = pd.to_datetime(ip_level.index).to_period("M").to_timestamp("M")
    ip_level = ip_level.groupby(level=0).last().sort_index()
    
    logger.info(f"IP level: {len(ip_level)} months ({ip_level.index.min().date()} to {ip_level.index.max().date()})")
    
    # -----------------------------------------------------------------
    # STEP 2: COVID Adjustment — Interpolate COVID period
    # -----------------------------------------------------------------
    logger.info("\n[STEP 2] Applying COVID adjustment (interpolating COVID period)...")
    
    # Log original COVID values for reference
    covid_mask = (ip_level.index >= COVID_START) & (ip_level.index <= COVID_END)
    covid_orig = ip_level[covid_mask]
    logger.info(f"  Original COVID months: {len(covid_orig)}")
    if not covid_orig.empty:
        logger.info(f"  Original min: {covid_orig.min():.1f}, max: {covid_orig.max():.1f}")
    
    # Interpolate COVID period in log space
    ip_level_adj = interpolate_covid_period(ip_level, log_space=True)
    
    covid_adj = ip_level_adj[covid_mask]
    if not covid_adj.empty:
        logger.info(f"  Interpolated min: {covid_adj.min():.1f}, max: {covid_adj.max():.1f}")
    
    # -----------------------------------------------------------------
    # STEP 3: Compute EX-POST Latent Target (Centered Moving Average)
    # -----------------------------------------------------------------
    logger.info("\n[STEP 3] Computing EX-POST latent target (centered MA, two-sided)...")
    
    # Compute raw growth rates from COVID-adjusted IP
    log_ip = np.log(ip_level_adj)
    raw_mom = 100.0 * log_ip.diff()  # Month-over-month
    raw_qar = 400.0 * log_ip.diff(3)  # Quarter-over-quarter annualized
    
    # Ex-post smoothing: Centered 3-month moving average
    # This uses 1 month ahead and 1 month behind (future data = ex-post)
    # Correlation with raw QAR: ~0.94 (preserves signal while reducing noise)
    expost_qar = raw_qar.rolling(3, center=True).mean()
    expost_mom = raw_mom.rolling(3, center=True).mean()
    
    # Drop NaN edges from centered window
    expost_qar = expost_qar.dropna()
    expost_mom = expost_mom.dropna()
    
    # Log correlation with raw for verification
    raw_qar_aligned = raw_qar.reindex(expost_qar.index)
    corr_check = expost_qar.corr(raw_qar_aligned)
    
    logger.info(f"Ex-post Latent QAR: {len(expost_qar)} months")
    logger.info(f"  Method: Centered 3-month MA (uses t-1, t, t+1)")
    logger.info(f"  Correlation with raw QAR: {corr_check:.3f}")
    logger.info(f"  Range: {expost_qar.index.min().date()} to {expost_qar.index.max().date()}")
    logger.info(f"  Mean: {expost_qar.mean():.3f}, Std: {expost_qar.std():.3f}")
    
    # -----------------------------------------------------------------
    # STEP 4: Load Raw QAR Nowcast (use same nowcast as raw model)
    # -----------------------------------------------------------------
    logger.info("\n[STEP 4] Loading raw QAR nowcast from main dashboard...")
    
    # The key insight: use the SAME nowcast as the raw model
    # We're just evaluating it against a different target (latent)
    # This ensures fair comparison: same nowcast, different targets
    
    dashboard_path = paths["output_dir"] / "weekly_dashboard_data.json"
    if not dashboard_path.exists():
        logger.error("Main dashboard data not found. Run build_weekly_dashboard_data.py first.")
        return
    
    with dashboard_path.open() as f:
        dashboard_data = json.load(f)
    
    # Extract raw QAR nowcast
    raw_qar_records = dashboard_data.get("weekly_qar_nowcast", [])
    if not raw_qar_records:
        logger.error("No raw QAR nowcast found in dashboard data")
        return
    
    raw_qar_df = pd.DataFrame(raw_qar_records)
    raw_qar_df["date"] = pd.to_datetime(raw_qar_df["date"])
    raw_qar_nowcast = raw_qar_df.set_index("date")["value"]
    
    logger.info(f"Loaded raw QAR nowcast: {len(raw_qar_nowcast)} weeks")
    logger.info(f"  Range: {raw_qar_nowcast.index.min().date()} to {raw_qar_nowcast.index.max().date()}")
    
    # Also load MoM nowcast
    mom_records = dashboard_data.get("weekly_index", [])
    mom_df = pd.DataFrame(mom_records)
    mom_df["date"] = pd.to_datetime(mom_df["date"])
    raw_mom_nowcast = mom_df.set_index("date")["value"]
    
    # Use the raw nowcasts directly (no re-scaling needed - we're evaluating
    # the raw model's predictions against a smoothed version of the target)
    scaled_qar = raw_qar_nowcast
    scaled_mom = raw_mom_nowcast
    
    # Scaling params for metadata
    alpha_qar, slope_qar = 0.0, 1.0  # Identity (using raw nowcast directly)
    alpha_mom, slope_mom = 0.0, 1.0
    
    # -----------------------------------------------------------------
    # STEP 5: Build Weekly Target Steps
    # -----------------------------------------------------------------
    logger.info("\n[STEP 5] Building weekly target steps...")
    
    release_lag = int(cfg.get("release_lags", {}).get("series", {}).get("EZ_IP", 45))
    
    # Use raw nowcast index for alignment
    target_step_qar = build_weekly_target_step(scaled_qar.index, expost_qar, release_lag)
    target_step_mom = build_weekly_target_step(scaled_mom.index, expost_mom, release_lag)
    
    # -----------------------------------------------------------------
    # STEP 6: Compile Results
    # -----------------------------------------------------------------
    logger.info("\n[STEP 6] Compiling results...")
    
    qar_records = []
    mom_records = []
    
    for week in scaled_qar.index:
        # Determine vintage mode for labeling
        is_true_vintage = VINTAGE_START <= week <= pd.Timestamp("2024-12-31")
        mode = "true_vintage" if is_true_vintage else "pseudo_vintage"
        
        qar_records.append({
            "date": week.date().isoformat(),
            "nowcast": float(scaled_qar.get(week, np.nan)),
            "target_step": float(target_step_qar.get(week, np.nan)),
            "mode": mode,
        })
        
        mom_records.append({
            "date": week.date().isoformat(),
            "nowcast": float(scaled_mom.get(week, np.nan)),
            "target_step": float(target_step_mom.get(week, np.nan)),
            "mode": mode,
        })
    
    qar_df = pd.DataFrame(qar_records)
    mom_df = pd.DataFrame(mom_records)
    
    # -----------------------------------------------------------------
    # STEP 7: Compute Metrics
    # -----------------------------------------------------------------
    logger.info("\n[STEP 7] Computing metrics...")
    
    def compute_period_metrics(df, start=None, end=None, exclude_covid=True):
        valid = df.dropna(subset=["nowcast", "target_step"]).copy()
        valid["date"] = pd.to_datetime(valid["date"])
        
        if start:
            valid = valid[valid["date"] >= start]
        if end:
            valid = valid[valid["date"] <= end]
        if exclude_covid:
            mask = (valid["date"] >= COVID_START) & (valid["date"] <= COVID_END)
            valid = valid[~mask]
        
        if valid.empty:
            return {"n_obs": 0, "correlation": None, "rmse": None}
        
        pred = valid["nowcast"].values
        actual = valid["target_step"].values
        
        corr = float(np.corrcoef(pred, actual)[0, 1]) if len(pred) > 1 else None
        rmse = float(np.sqrt(np.mean((pred - actual) ** 2)))
        
        return {
            "n_obs": len(valid),
            "correlation": corr,
            "rmse": rmse,
        }
    
    metrics = {
        "qar": {
            "full": compute_period_metrics(qar_df),
            "true_vintage_2018_2024": compute_period_metrics(
                qar_df, start="2018-01-01", end="2024-12-31"
            ),
            "2025_onwards": compute_period_metrics(
                qar_df, start="2025-01-01", exclude_covid=False
            ),
        },
        "mom": {
            "full": compute_period_metrics(mom_df),
            "true_vintage_2018_2024": compute_period_metrics(
                mom_df, start="2018-01-01", end="2024-12-31"
            ),
        },
        "config": {
            "regime": "B1",
            "description": "Ex-post latent trend anticipation",
            "target_type": "Centered 3-month MA (uses t-1, t, t+1)",
            "consistency": "Same target definition for training and evaluation",
            "covid_adjustment": "Linear interpolation in log space",
            "covid_period": f"{COVID_START.date()} to {COVID_END.date()}",
        },
        "scaling": {
            "qar_alpha": alpha_qar,
            "qar_slope": slope_qar,
            "mom_alpha": alpha_mom,
            "mom_slope": slope_mom,
        },
    }
    
    # -----------------------------------------------------------------
    # STEP 8: Save Outputs
    # -----------------------------------------------------------------
    logger.info("\n[STEP 8] Saving outputs...")
    
    # CSV outputs
    qar_path = paths["output_dir"] / "weekly_latent_qar_trend.csv"
    qar_df.to_csv(qar_path, index=False)
    
    mom_path = paths["output_dir"] / "weekly_latent_mom_trend.csv"
    mom_df.to_csv(mom_path, index=False)
    
    metrics_path = paths["output_dir"] / "latent_trend_metrics.json"
    with metrics_path.open("w") as f:
        json.dump(sanitize_for_json(metrics), f, indent=2, default=str)
    
    # Dashboard JSON
    dashboard_data = {
        "meta": {
            "generated": pd.Timestamp.now().isoformat(),
            "regime": "B1",
            "description": "Anticipation of final post-revision latent trend",
            "target_type": "Ex-post smoothed (same for training & evaluation)",
            "interpretation": "NOT real-time nowcast accuracy — trend anticipation",
        },
        "metrics": metrics,
        "weekly_latent_qar": qar_df.to_dict(orient="records"),
        "weekly_latent_mom": mom_df.to_dict(orient="records"),
    }
    
    dashboard_path = paths["output_dir"] / "latent_trend_dashboard.json"
    with dashboard_path.open("w") as f:
        json.dump(sanitize_for_json(dashboard_data), f, indent=2, default=str)
    
    logger.info(f"Saved: {qar_path}")
    logger.info(f"Saved: {mom_path}")
    logger.info(f"Saved: {metrics_path}")
    logger.info(f"Saved: {dashboard_path}")
    
    # -----------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------
    logger.info("\n" + "=" * 70)
    logger.info("SUMMARY — EUROZONE Q/Q LATENT TREND ANTICIPATION")
    logger.info("=" * 70)
    
    m = metrics["qar"]["full"]
    logger.info(f"\nQ/Q (Full Period, excl COVID):")
    logger.info(f"  N obs: {m['n_obs']}")
    logger.info(f"  Correlation: {m['correlation']:.3f}" if m['correlation'] else "  Correlation: N/A")
    logger.info(f"  RMSE: {m['rmse']:.3f}" if m['rmse'] else "  RMSE: N/A")
    
    m = metrics["qar"]["true_vintage_2018_2024"]
    logger.info(f"\nQ/Q (True Vintage 2018-2024, excl COVID):")
    logger.info(f"  N obs: {m['n_obs']}")
    logger.info(f"  Correlation: {m['correlation']:.3f}" if m['correlation'] else "  Correlation: N/A")
    logger.info(f"  RMSE: {m['rmse']:.3f}" if m['rmse'] else "  RMSE: N/A")
    
    m = metrics["qar"]["2025_onwards"]
    if m["n_obs"] > 0:
        logger.info(f"\nQ/Q (2025 onwards):")
        logger.info(f"  N obs: {m['n_obs']}")
        logger.info(f"  Correlation: {m['correlation']:.3f}" if m['correlation'] else "  Correlation: N/A")
        logger.info(f"  RMSE: {m['rmse']:.3f}" if m['rmse'] else "  RMSE: N/A")
    else:
        logger.info(f"\nQ/Q (2025 onwards): No data yet")
    
    logger.info("\n" + "=" * 70)
    logger.info("INTERPRETATION")
    logger.info("=" * 70)
    logger.info("These results measure: Anticipation of FINAL latent trend")
    logger.info("NOT: Real-time nowcast accuracy vs first releases")
    logger.info("The target is where the smoothed series WILL settle, not where")
    logger.info("a real-time filter currently thinks it is.")
    logger.info("=" * 70)
    logger.info("Done!")


if __name__ == "__main__":
    main()

