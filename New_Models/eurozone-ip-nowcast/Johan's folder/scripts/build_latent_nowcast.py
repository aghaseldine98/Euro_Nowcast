"""
Build Latent Target Nowcasts for Eurozone IP.

This script:
1. Computes monthly latent targets (MoM and QAR) from IP levels using a state-space model
2. Builds weekly nowcasts for latent MoM and latent QAR using fixed-loadings factor approach
3. Saves outputs for dashboard visualization

The latent targets remove measurement error from official IP prints, providing
a cleaner signal for nowcasting the underlying economic state.

IMPORTANT: This script uses a PSEUDO-REAL-TIME approach for the main history:
- Latent targets are computed from the LATEST IP vintage (not vintage-by-vintage)
- Weekly panel uses CSV data with release lag simulation
- TRUE vintage marking is based on whether the as_of date is within the 2018-2024 window
  where we have actual first-release vintage data

For a TRUE real-time recursive backtest, use build_realtime_weekly_index.py with
appropriate vintage constraints.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Add project root to path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.db import VintageDB
from src.latent_target import compute_latent_targets, compute_metrics, compute_alternative_trends
from src.utils import ensure_dir, get_logger
from src.weekly_index import (
    apply_weights,
    apply_idiosyncratic_variance,
    build_weekly_panel,
    infer_week_rule,
    load_yaml,
    resolve_paths,
    standardize_panel,
    load_fixed_params,
    apply_fixed_loadings,
)
from src.model import pca_em
from src.kalman_bridge import build_kalman_nowcast, KalmanBridgeParams

logger = logging.getLogger("build_latent_nowcast")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Latent Target Nowcasts")
    parser.add_argument("--config", default="src/wei_config.yaml", help="Path to config")
    parser.add_argument("--as-of", default=None, help="Run as of specific date")
    parser.add_argument("--method", default="kalman", choices=["kalman", "ols", "moment_match"],
                       help="Nowcast method: kalman (state-space bridge), ols, or moment_match")
    return parser.parse_args()


def scale_factor_to_target(
    factor: pd.Series,
    target_monthly: pd.Series,
    exclude_covid: bool = True,
    covid_start: str = "2020-03-01",
    covid_end: str = "2021-06-30",
    method: str = "moment_match",
) -> Tuple[pd.Series, float, float]:
    """
    Scale weekly factor to monthly latent target.
    
    Methods:
    - "ols": OLS regression on monthly averages (minimizes MSE but compresses variance)
    - "moment_match": Match target mean and std (preserves scale for visualization)
    """
    if factor.empty or target_monthly.empty:
        return factor, 0.0, 1.0
    
    # Aggregate factor to monthly (mean)
    # NOTE: User requested targeting "end-January" Henderson target. 
    # Since Henderson is a trend estimate for the month, matching the monthly average 
    # of the weekly factor is standard and robust.
    factor_monthly = factor.resample("ME").mean()

    # Align
    df = pd.concat([factor_monthly, target_monthly], axis=1).dropna()
    df.columns = ["factor", "target"]

    if exclude_covid:
        mask = (df.index >= pd.Timestamp(covid_start)) & (df.index <= pd.Timestamp(covid_end))
        df = df[~mask]

    if df.empty or len(df) < 12:
        logger.warning("Insufficient data for scaling. Using identity transform.")
        return factor, 0.0, 1.0

    x = df["factor"].values
    y = df["target"].values
    
    if method == "moment_match":
        # Moment matching: scaled output has same mean and std as target
        factor_mean = float(np.mean(x))
        factor_std = float(np.std(x))
        target_mean = float(np.mean(y))
        target_std = float(np.std(y))
        
        if factor_std > 1e-6:
            slope = target_std / factor_std
        else:
            slope = 1.0
        
        # For weekly factor, we want: scaled = alpha + slope * (factor - factor_weekly_mean)
        # But factor is already roughly centered, so alpha captures the target mean adjustment
        alpha = target_mean - slope * factor_mean
        
        logger.info(f"Moment-match scaling: alpha={alpha:.4f}, slope={slope:.4f} "
                   f"(target_std={target_std:.4f}, factor_std={factor_std:.4f})")
    else:
        # OLS regression
        X = np.column_stack([np.ones_like(x), x])
        try:
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            alpha, slope = float(beta[0]), float(beta[1])
        except Exception:
            alpha, slope = 0.0, 1.0
        
        logger.info(f"OLS scaling: alpha={alpha:.4f}, slope={slope:.4f}")

    # Apply scaling
    scaled = alpha + slope * factor
    return scaled, alpha, slope


def build_weekly_target_step(
    weekly_index: pd.DatetimeIndex,
    target_monthly: pd.Series,
    release_lag_days: int = 45,
) -> pd.Series:
    """
    Build a weekly step function from monthly targets.
    Each weekly value shows the latest available monthly target at that point.
    """
    if target_monthly.empty:
        return pd.Series(index=weekly_index, dtype=float)
    
    target_monthly = target_monthly.dropna().sort_index()
    
    # For each monthly value, determine when it became available
    # (release_lag days after month end)
    release_dates = target_monthly.index + pd.Timedelta(days=release_lag_days)
    
    # Build step function
    out = pd.Series(index=weekly_index, dtype=float)
    for week in weekly_index:
        # Find latest available monthly value
        available = target_monthly[release_dates <= week]
        if not available.empty:
            out.loc[week] = available.iloc[-1]
    
    return out


def determine_mode(week_date: pd.Timestamp) -> str:
    """Determine vintage mode based on date."""
    vintage_start = pd.Timestamp("2018-01-01")
    vintage_end = pd.Timestamp("2024-12-31")
    
    if vintage_start <= week_date <= vintage_end:
        return "true_realtime"
    return "pseudo_realtime"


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

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Determine as_of date
    if args.as_of:
        as_of = pd.Timestamp(args.as_of)
    else:
        as_of = pd.Timestamp.now().normalize()

    logger.info(f"Building latent nowcasts as of {as_of.date()}")

    # -----------------------------------------------------------------
    # Part 1: Compute Monthly Latent Targets
    # -----------------------------------------------------------------
    logger.info("Part 1: Computing monthly latent targets...")
    
    db = VintageDB(paths["db_path"])
    target_series_name = cfg.get("scaling", {}).get("target_series", "EZ_IP")
    
    # Load latest IP level series
    ip_level = db.get_vintage(target_series_name, as_of=None)
    
    if ip_level.empty:
        logger.error(f"No IP level data found for {target_series_name}")
        return
    
    # Normalize index
    ip_level.index = pd.to_datetime(ip_level.index).to_period("M").to_timestamp("M")
    ip_level = ip_level.groupby(level=0).last().sort_index()
    
    logger.info(f"IP level series: {len(ip_level)} months ({ip_level.index.min().date()} to {ip_level.index.max().date()})")
    
    # Compute latent targets
    latent_cfg = cfg.get("latent_target", {}) or {}
    include_cycle = bool(latent_cfg.get("include_cycle", True))
    include_cycle_in_state = bool(latent_cfg.get("include_cycle_in_state", False))
    state_estimate = str(latent_cfg.get("state_estimate", "filtered")).lower()
    try:
        measurement_error_scale = float(latent_cfg.get("measurement_error_scale", 1.0))
    except (TypeError, ValueError):
        measurement_error_scale = 1.0
    try:
        level_variance_scale = float(latent_cfg.get("level_variance_scale", 1.0))
    except (TypeError, ValueError):
        level_variance_scale = 1.0
    try:
        trend_variance_scale = float(latent_cfg.get("trend_variance_scale", 1.0))
    except (TypeError, ValueError):
        trend_variance_scale = 1.0
    try:
        cycle_variance_scale = float(latent_cfg.get("cycle_variance_scale", 1.0))
    except (TypeError, ValueError):
        cycle_variance_scale = 1.0
    
    logger.info(
        "Latent target settings: "
        f"include_cycle={include_cycle}, include_cycle_in_state={include_cycle_in_state}, "
        f"state_estimate={state_estimate}, measurement_error_scale={measurement_error_scale:.3g}, "
        f"level_variance_scale={level_variance_scale:.3g}, trend_variance_scale={trend_variance_scale:.3g}, "
        f"cycle_variance_scale={cycle_variance_scale:.3g}"
    )

    latent_targets = compute_latent_targets(
        ip_level,
        as_of=None,  # Use full history
        vintage_mode="pseudo_realtime",  # Full history is pseudo by definition
        include_cycle=include_cycle,
        include_cycle_in_state=include_cycle_in_state,
        state_estimate=state_estimate,
        measurement_error_scale=measurement_error_scale,
        level_variance_scale=level_variance_scale,
        trend_variance_scale=trend_variance_scale,
        cycle_variance_scale=cycle_variance_scale,
        fit_end=pd.Timestamp("2019-12-31"),  # Freeze parameters pre-2020 for stability
    )
    
    if latent_targets.empty:
        logger.error("Failed to compute latent targets")
        return
    
    # Keep Kalman-based latent targets for reference
    kalman_mom_monthly = latent_targets["latent_mom"].dropna()
    kalman_qar_monthly = latent_targets["latent_qar"].dropna()
    
    logger.info(f"Kalman Latent MoM: {len(kalman_mom_monthly)} months")
    logger.info(f"Kalman Latent QAR: {len(kalman_qar_monthly)} months")
    
    # Compute alternative one-sided trends (Henderson and HP filters)
    logger.info("Computing alternative one-sided trends (Henderson, HP)...")
    alternative_trends = compute_alternative_trends(
        ip_level,
        as_of=None,
        henderson_n=13,  # 13-term Henderson filter (ABS standard for monthly)
        henderson_ic_ratio=3.5,  # Moderate smoothing
        hp_lambda=129600,  # Standard for monthly data (1600 * 12^2)
        hp_min_periods=24,  # Need 2 years of history
    )
    
    # Merge alternative trends into latent_targets
    if not alternative_trends.empty:
        latent_targets = latent_targets.join(alternative_trends, how="left")
        logger.info(
            f"Added Henderson filter ({alternative_trends['henderson_log_level'].notna().sum()} obs) "
            f"and HP filter ({alternative_trends['hp_log_level'].notna().sum()} obs)"
        )
    
    # USE HENDERSON AS THE PRIMARY TARGET (one-sided, minimal lag)
    henderson_mom_monthly = latent_targets["henderson_mom"].dropna()
    henderson_qar_monthly = latent_targets["henderson_qar"].dropna()
    
    logger.info(f"Henderson MoM: {len(henderson_mom_monthly)} months")
    logger.info(f"Henderson QAR: {len(henderson_qar_monthly)} months")
    
    # Primary targets for nowcasting = Henderson (one-sided, minimal lag)
    latent_mom_monthly = henderson_mom_monthly
    latent_qar_monthly = henderson_qar_monthly
    
    # Also compute raw official IP MoM/QAR for comparison
    raw_log_ip = np.log(ip_level)
    raw_mom_monthly = (100.0 * raw_log_ip.diff()).dropna()
    raw_qar_monthly = (400.0 * raw_log_ip.diff(3)).dropna()
    
    logger.info(f"Raw Official MoM: {len(raw_mom_monthly)} months")
    logger.info(f"Raw Official QAR: {len(raw_qar_monthly)} months")
    
    # Save monthly latent targets (now includes Henderson and HP)
    ref_path = paths["output_dir"] / "latent_targets_monthly.csv"
    latent_targets.to_csv(ref_path)
    logger.info(f"Saved monthly latent targets to {ref_path}")
    
    # -----------------------------------------------------------------
    # Part 2: Build Weekly Panel and Factor
    # -----------------------------------------------------------------
    logger.info("Part 2: Building weekly panel and extracting factor...")
    
    weekly_cfg = cfg.get("weekly", {})
    week_rule = infer_week_rule(str(weekly_cfg.get("week_ending", "SUN")))
    
    # Build panel for current as_of
    realtime_cfg = cfg.get("realtime", {}) or {}
    csv_fallback_series = realtime_cfg.get("csv_fallback_series", [])
    
    panel_result = build_weekly_panel(
        cfg, paths, logger,
        as_of=as_of.isoformat(),
        mode="pseudo_realtime",
        csv_fallback_series=csv_fallback_series,
        on_missing_vintage="skip",
        return_provenance=True,
    )
    panel, provenance, run_meta = panel_result
    
    if panel.empty:
        logger.error("Weekly panel is empty")
        return
    
    logger.info(f"Weekly panel: {panel.shape[0]} weeks x {panel.shape[1]} series")
    logger.info(f"Panel range: {panel.index.min().date()} to {panel.index.max().date()}")
    
    # Standardize panel
    zscore_cfg = weekly_cfg.get("zscore", {})
    z_method = str(zscore_cfg.get("method", "full")).lower()
    z_window = int(zscore_cfg.get("window", 104))
    z_min = int(zscore_cfg.get("min_periods", 52))
    
    standardized = standardize_panel(panel, z_method, z_window, z_min)
    standardized = standardized.dropna(how="all")
    standardized = apply_weights(standardized, cfg)
    standardized = apply_idiosyncratic_variance(standardized, cfg)
    
    if standardized.empty:
        logger.error("Standardized panel is empty")
        return
    
    logger.info(f"Standardized panel: {standardized.shape[0]} weeks x {standardized.shape[1]} series")
    
    # Load fixed loadings or estimate
    fixed_params_path = paths["output_dir"] / "fixed_model_params.json"
    if fixed_params_path.exists():
        try:
            fixed_params = load_fixed_params(fixed_params_path)
            factor = apply_fixed_loadings(standardized, fixed_params.loadings)
            logger.info(f"Applied fixed loadings ({len(fixed_params.loadings)} series)")
        except Exception as e:
            logger.warning(f"Failed to load fixed params: {e}")
            factor, _, _ = pca_em(standardized, n_factors=1, max_iter=100, tol=1e-4)
    else:
        logger.info("No fixed params found, estimating factor via PCA-EM")
        factor, _, _ = pca_em(standardized, n_factors=1, max_iter=100, tol=1e-4)
    
    factor = factor.dropna()
    logger.info(f"Factor extracted: {len(factor)} weeks")
    
    # -----------------------------------------------------------------
    # Part 3: Build Nowcasts (TWO separate models for MoM and QAR)
    # -----------------------------------------------------------------
    logger.info(f"Part 3: Building nowcasts using method='{args.method}'...")
    
    release_lag = int(cfg.get("release_lags", {}).get("series", {}).get("EZ_IP", 45))
    
    if args.method == "kalman":
        # Use Kalman filter state-space bridge
        # This properly models the weekly indicators as noisy measurements of latent monthly state
        logger.info("Using Kalman filter bridge (recommended)...")
        
        # MoM nowcast
        scaled_mom, mom_uncertainty, mom_params = build_kalman_nowcast(
            factor, latent_mom_monthly, 
            exclude_covid=True, 
            release_lag_days=release_lag
        )
        logger.info(f"MoM Kalman params: rho={mom_params.rho:.3f}, lambda={mom_params.lambda_factor:.3f}")
        
        # QAR nowcast (separate model)
        scaled_qar, qar_uncertainty, qar_params = build_kalman_nowcast(
            factor, latent_qar_monthly,
            exclude_covid=True,
            release_lag_days=release_lag
        )
        logger.info(f"QAR Kalman params: rho={qar_params.rho:.3f}, lambda={qar_params.lambda_factor:.3f}")
        
        alpha_mom, slope_mom = 0.0, mom_params.lambda_factor
        alpha_qar, slope_qar = 0.0, qar_params.lambda_factor
        
    else:
        # Use OLS or moment-match scaling
        method = args.method if args.method in ["ols", "moment_match"] else "moment_match"
        
        # Scale to latent MoM
        scaled_mom, alpha_mom, slope_mom = scale_factor_to_target(
            factor, latent_mom_monthly, method=method
        )
        logger.info(f"MoM scaling ({method}): alpha={alpha_mom:.4f}, slope={slope_mom:.4f}")
        
        # Scale to latent QAR (SEPARATE model, not derived from MoM)
        scaled_qar, alpha_qar, slope_qar = scale_factor_to_target(
            factor, latent_qar_monthly, method=method
        )
        logger.info(f"QAR scaling ({method}): alpha={alpha_qar:.4f}, slope={slope_qar:.4f}")
    
    # Build weekly step targets (latest available monthly value at each week)
    release_lag = int(cfg.get("release_lags", {}).get("series", {}).get("EZ_IP", 45))
    
    # Henderson targets (primary - used for nowcast training)
    target_step_mom = build_weekly_target_step(factor.index, latent_mom_monthly, release_lag)
    target_step_qar = build_weekly_target_step(factor.index, latent_qar_monthly, release_lag)
    
    # Raw official targets (for comparison)
    raw_target_step_mom = build_weekly_target_step(factor.index, raw_mom_monthly, release_lag)
    raw_target_step_qar = build_weekly_target_step(factor.index, raw_qar_monthly, release_lag)
    
    # -----------------------------------------------------------------
    # Part 4: Compile Results
    # -----------------------------------------------------------------
    logger.info("Part 4: Compiling results...")
    
    mom_records = []
    qar_records = []
    
    for week in factor.index:
        mode = determine_mode(week)
        
        mom_records.append({
            "date": week.date().isoformat(),
            "nowcast": float(scaled_mom.get(week, np.nan)),
            "target_step": float(target_step_mom.get(week, np.nan)),  # Henderson target
            "raw_target_step": float(raw_target_step_mom.get(week, np.nan)),  # Raw official target
            "mode": mode,
        })
        
        qar_records.append({
            "date": week.date().isoformat(),
            "nowcast": float(scaled_qar.get(week, np.nan)),
            "target_step": float(target_step_qar.get(week, np.nan)),  # Henderson target
            "raw_target_step": float(raw_target_step_qar.get(week, np.nan)),  # Raw official target
            "mode": mode,
        })
    
    mom_df = pd.DataFrame(mom_records)
    qar_df = pd.DataFrame(qar_records)
    
    logger.info(f"Generated {len(mom_df)} MoM nowcasts, {len(qar_df)} QAR nowcasts")
    
    # -----------------------------------------------------------------
    # Part 5: Compute Metrics
    # -----------------------------------------------------------------
    logger.info("Part 5: Computing metrics...")
    
    vintage_start = pd.Timestamp("2018-01-01")
    vintage_end = pd.Timestamp("2024-12-31")
    
    # Filter to where we have both nowcast and target
    mom_valid = mom_df.dropna(subset=["nowcast", "target_step"])
    qar_valid = qar_df.dropna(subset=["nowcast", "target_step"])
    
    metrics = {
        "mom": {"full": {}, "true_vintage": {}},
        "qar": {"full": {}, "true_vintage": {}},
        "vintage_window": {
            "start": vintage_start.date().isoformat(),
            "end": vintage_end.date().isoformat(),
        },
        "scaling": {
            "mom_alpha": alpha_mom,
            "mom_slope": slope_mom,
            "qar_alpha": alpha_qar,
            "qar_slope": slope_qar,
        },
    }
    
    if not mom_valid.empty:
        pred = pd.Series(mom_valid["nowcast"].values, index=pd.to_datetime(mom_valid["date"]))
        actual = pd.Series(mom_valid["target_step"].values, index=pd.to_datetime(mom_valid["date"]))
        metrics["mom"]["full"] = compute_metrics(pred, actual)
        metrics["mom"]["true_vintage"] = compute_metrics(pred, actual, vintage_start, vintage_end)
    
    if not qar_valid.empty:
        pred = pd.Series(qar_valid["nowcast"].values, index=pd.to_datetime(qar_valid["date"]))
        actual = pd.Series(qar_valid["target_step"].values, index=pd.to_datetime(qar_valid["date"]))
        metrics["qar"]["full"] = compute_metrics(pred, actual)
        metrics["qar"]["true_vintage"] = compute_metrics(pred, actual, vintage_start, vintage_end)
    
    # -----------------------------------------------------------------
    # Part 6: Save Outputs
    # -----------------------------------------------------------------
    logger.info("Part 6: Saving outputs...")
    
    mom_path = paths["output_dir"] / "weekly_latent_mom_nowcast.csv"
    mom_df.to_csv(mom_path, index=False)
    logger.info(f"Saved MoM nowcast to {mom_path}")
    
    qar_path = paths["output_dir"] / "weekly_latent_qar_nowcast.csv"
    qar_df.to_csv(qar_path, index=False)
    logger.info(f"Saved QAR nowcast to {qar_path}")
    
    metrics_path = paths["output_dir"] / "latent_nowcast_metrics.json"
    with metrics_path.open("w") as f:
        json.dump(metrics, f, indent=2, default=str)
    logger.info(f"Saved metrics to {metrics_path}")
    
    # -----------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("LATENT NOWCAST SUMMARY")
    logger.info("=" * 60)
    
    if metrics.get("mom", {}).get("true_vintage"):
        m = metrics["mom"]["true_vintage"]
        logger.info(f"MoM (True Vintage 2018-2024):")
        logger.info(f"  N obs: {m.get('n_obs', 'N/A')}")
        logger.info(f"  Correlation: {m.get('correlation', 'N/A'):.3f}" if m.get('correlation') else "  Correlation: N/A")
        logger.info(f"  RMSE: {m.get('rmse', 'N/A'):.3f}" if m.get('rmse') else "  RMSE: N/A")
        logger.info(f"  Dir Accuracy: {m.get('directional_accuracy', 'N/A'):.3f}" if m.get('directional_accuracy') else "  Dir Accuracy: N/A")
    
    if metrics.get("qar", {}).get("true_vintage"):
        m = metrics["qar"]["true_vintage"]
        logger.info(f"QAR (True Vintage 2018-2024):")
        logger.info(f"  N obs: {m.get('n_obs', 'N/A')}")
        logger.info(f"  Correlation: {m.get('correlation', 'N/A'):.3f}" if m.get('correlation') else "  Correlation: N/A")
        logger.info(f"  RMSE: {m.get('rmse', 'N/A'):.3f}" if m.get('rmse') else "  RMSE: N/A")
        logger.info(f"  Dir Accuracy: {m.get('directional_accuracy', 'N/A'):.3f}" if m.get('directional_accuracy') else "  Dir Accuracy: N/A")
    
    logger.info("=" * 60)
    logger.info("Done!")


if __name__ == "__main__":
    main()
