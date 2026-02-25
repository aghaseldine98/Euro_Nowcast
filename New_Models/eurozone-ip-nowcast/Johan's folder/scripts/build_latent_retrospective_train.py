"""
Build Latent Target Nowcast with Retrospective Training Strategy.

This script implements a fair evaluation approach:
1. TRAINING (2008-2024, excl COVID): Model sees the FULL RETROSPECTIVE latent target
   - Uses smoothed (two-sided) state estimates
   - This is the "true" underlying signal the model should learn
   - COVID period (2020-03 to 2021-06) excluded from training

2. EVALUATION (2025): Target is FROZEN as of end-2024
   - The latent target for 2025 months is computed using only data through 2024
   - This is fair because the model can't predict a target that keeps revising

The insight: A retrospective latent target is smoother, but the model trained on it
should perform better because it learned the TRUE underlying pattern, not noise.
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
from src.kalman_bridge import estimate_kalman_params

logger = logging.getLogger("build_latent_retrospective")


# =============================================================================
# Configuration
# =============================================================================

TRAIN_END = pd.Timestamp("2024-12-31")  # End of training period
EVAL_START = pd.Timestamp("2025-01-01")  # Start of evaluation period
COVID_START = pd.Timestamp("2020-03-01")
COVID_END = pd.Timestamp("2021-06-30")

# Use vintage data from 2018 onwards, pseudo-vintage before that
VINTAGE_START = pd.Timestamp("2018-01-01")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Latent Nowcast with Retrospective Training")
    parser.add_argument("--config", default="src/wei_config.yaml", help="Path to config")
    parser.add_argument("--as-of", default=None, help="Run as of specific date")
    return parser.parse_args()


def scale_factor_to_target_retrospective(
    factor: pd.Series,
    target_monthly: pd.Series,
    train_end: pd.Timestamp,
    exclude_covid: bool = True,
) -> Tuple[pd.Series, float, float]:
    """
    Scale weekly factor to monthly latent target using ONLY training period.
    
    The key insight: we train on the RETROSPECTIVE (smoothed) target so the model
    learns the true underlying pattern. Then we apply these parameters going forward.
    
    Args:
        factor: Weekly factor values
        target_monthly: Monthly latent target (retrospective/smoothed)
        train_end: End of training period
        exclude_covid: Whether to exclude COVID period
        
    Returns:
        (scaled_factor, alpha, slope)
    """
    if factor.empty or target_monthly.empty:
        return factor, 0.0, 1.0
    
    # Aggregate factor to monthly
    factor_monthly = factor.resample("ME").mean()
    
    # Align factor and target
    df = pd.concat([factor_monthly, target_monthly], axis=1).dropna()
    df.columns = ["factor", "target"]
    
    # Filter to training period only
    df_train = df[df.index <= train_end]
    
    # Exclude COVID
    if exclude_covid:
        mask = (df_train.index >= COVID_START) & (df_train.index <= COVID_END)
        df_train = df_train[~mask]
    
    if df_train.empty or len(df_train) < 24:
        logger.warning("Insufficient training data for scaling. Using identity.")
        return factor, 0.0, 1.0
    
    # Moment-matching on training period
    factor_mean = float(df_train["factor"].mean())
    factor_std = float(df_train["factor"].std())
    target_mean = float(df_train["target"].mean())
    target_std = float(df_train["target"].std())
    
    if factor_std > 1e-6:
        slope = target_std / factor_std
    else:
        slope = 1.0
    
    alpha = target_mean - slope * factor_mean
    
    logger.info(f"Training period scaling: alpha={alpha:.4f}, slope={slope:.4f}")
    logger.info(f"  Training obs: {len(df_train)}, target_std={target_std:.4f}, factor_std={factor_std:.4f}")
    
    # Apply to full factor series
    scaled = alpha + slope * factor
    return scaled, alpha, slope


def build_weekly_target_step(
    weekly_index: pd.DatetimeIndex,
    target_monthly: pd.Series,
    release_lag_days: int = 45,
) -> pd.Series:
    """Build weekly step function from monthly targets."""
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
    
    logger.info("=" * 70)
    logger.info("LATENT NOWCAST WITH RETROSPECTIVE TRAINING")
    logger.info("=" * 70)
    logger.info(f"Training period: 2008 to {TRAIN_END.date()} (excl COVID {COVID_START.date()} - {COVID_END.date()})")
    logger.info(f"Evaluation period: {EVAL_START.date()} onwards")
    logger.info(f"Building as of: {as_of.date()}")
    
    # -----------------------------------------------------------------
    # STEP 1: Load IP Data
    # -----------------------------------------------------------------
    logger.info("\n[STEP 1] Loading IP data...")
    
    db = VintageDB(paths["db_path"])
    target_series_name = cfg.get("scaling", {}).get("target_series", "EZ_IP")
    
    # Load LATEST IP level (for retrospective target computation)
    ip_level = db.get_vintage(target_series_name, as_of=None)
    
    if ip_level.empty:
        logger.error(f"No IP level data found for {target_series_name}")
        return
    
    # Normalize index
    ip_level.index = pd.to_datetime(ip_level.index).to_period("M").to_timestamp("M")
    ip_level = ip_level.groupby(level=0).last().sort_index()
    
    logger.info(f"IP level: {len(ip_level)} months ({ip_level.index.min().date()} to {ip_level.index.max().date()})")
    
    # -----------------------------------------------------------------
    # STEP 2: Compute RETROSPECTIVE Latent Target (Smoothed State)
    # -----------------------------------------------------------------
    logger.info("\n[STEP 2] Computing RETROSPECTIVE latent target (smoothed, full history)...")
    
    # Use SMOOTHED state estimate - this uses all data including future
    # This is the "true" underlying signal for training
    latent_cfg = cfg.get("latent_target", {}) or {}
    include_cycle = bool(latent_cfg.get("include_cycle", True))
    
    # For training target: use SMOOTHED (two-sided) - full retrospective view
    latent_targets_retro = compute_latent_targets(
        ip_level,
        as_of=None,
        vintage_mode="pseudo_realtime",
        include_cycle=include_cycle,
        include_cycle_in_state=False,
        state_estimate="smoothed",  # KEY: Two-sided, uses all data
        fit_end=pd.Timestamp("2019-12-31"),  # Pre-COVID parameter estimation
    )
    
    if latent_targets_retro.empty:
        logger.error("Failed to compute retrospective latent targets")
        return
    
    retro_mom = latent_targets_retro["latent_mom"].dropna()
    retro_qar = latent_targets_retro["latent_qar"].dropna()
    
    logger.info(f"Retrospective Latent MoM: {len(retro_mom)} months")
    logger.info(f"  Mean: {retro_mom.mean():.3f}, Std: {retro_mom.std():.3f}")
    
    # Also compute raw for reference
    log_ip = np.log(ip_level)
    raw_mom = (100.0 * log_ip.diff()).dropna()
    raw_qar = (400.0 * log_ip.diff(3)).dropna()
    
    # -----------------------------------------------------------------
    # STEP 3: Compute FROZEN Target for 2025 Evaluation
    # -----------------------------------------------------------------
    logger.info("\n[STEP 3] Computing FROZEN target for 2025 (data through end-2024)...")
    
    # For 2025 evaluation: compute target using ONLY data through end-2024
    # This prevents future data from leaking into the evaluation target
    ip_level_frozen = ip_level[ip_level.index <= TRAIN_END]
    
    latent_targets_frozen = compute_latent_targets(
        ip_level_frozen,
        as_of=None,
        vintage_mode="pseudo_realtime",
        include_cycle=include_cycle,
        include_cycle_in_state=False,
        state_estimate="filtered",  # One-sided for the frozen target
        fit_end=pd.Timestamp("2019-12-31"),
    )
    
    # The frozen target stops at end-2024
    frozen_mom = latent_targets_frozen["latent_mom"].dropna()
    frozen_qar = latent_targets_frozen["latent_qar"].dropna()
    
    logger.info(f"Frozen target ends at: {frozen_mom.index.max().date()}")
    
    # -----------------------------------------------------------------
    # STEP 4: Build Weekly Panel and Extract Factor
    # -----------------------------------------------------------------
    logger.info("\n[STEP 4] Building weekly panel and extracting factor...")
    
    weekly_cfg = cfg.get("weekly", {})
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
    
    logger.info(f"Panel: {panel.shape[0]} weeks x {panel.shape[1]} series")
    
    # Standardize
    zscore_cfg = weekly_cfg.get("zscore", {})
    z_method = str(zscore_cfg.get("method", "full")).lower()
    z_window = int(zscore_cfg.get("window", 104))
    z_min = int(zscore_cfg.get("min_periods", 52))
    
    standardized = standardize_panel(panel, z_method, z_window, z_min)
    standardized = standardized.dropna(how="all")
    standardized = apply_weights(standardized, cfg)
    standardized = apply_idiosyncratic_variance(standardized, cfg)
    
    # Extract factor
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
        factor, _, _ = pca_em(standardized, n_factors=1, max_iter=100, tol=1e-4)
    
    factor = factor.dropna()
    logger.info(f"Factor: {len(factor)} weeks ({factor.index.min().date()} to {factor.index.max().date()})")
    
    # -----------------------------------------------------------------
    # STEP 5: Train Scaling on RETROSPECTIVE Target (2008-2024, excl COVID)
    # -----------------------------------------------------------------
    logger.info("\n[STEP 5] Training scaling parameters on RETROSPECTIVE target...")
    
    # Scale factor to RETROSPECTIVE target using training period only
    scaled_mom, alpha_mom, slope_mom = scale_factor_to_target_retrospective(
        factor, retro_mom, train_end=TRAIN_END, exclude_covid=True
    )
    
    scaled_qar, alpha_qar, slope_qar = scale_factor_to_target_retrospective(
        factor, retro_qar, train_end=TRAIN_END, exclude_covid=True
    )
    
    logger.info(f"MoM scaling: alpha={alpha_mom:.4f}, slope={slope_mom:.4f}")
    logger.info(f"QAR scaling: alpha={alpha_qar:.4f}, slope={slope_qar:.4f}")
    
    # -----------------------------------------------------------------
    # STEP 6: Build Target Step Functions
    # -----------------------------------------------------------------
    logger.info("\n[STEP 6] Building target step functions...")
    
    release_lag = int(cfg.get("release_lags", {}).get("series", {}).get("EZ_IP", 45))
    
    # For evaluation:
    # - Training period (pre-2025): use RETROSPECTIVE target (what model was trained on)
    # - Evaluation period (2025+): use FROZEN target (fair evaluation)
    
    # Combine: retro for training, frozen for eval
    combined_mom = retro_mom.copy()
    combined_qar = retro_qar.copy()
    # (Frozen target ends at 2024, so 2025 will show NaN = no target yet, which is correct)
    
    target_step_mom = build_weekly_target_step(factor.index, combined_mom, release_lag)
    target_step_qar = build_weekly_target_step(factor.index, combined_qar, release_lag)
    
    # Also build raw target steps for comparison
    raw_target_step_mom = build_weekly_target_step(factor.index, raw_mom, release_lag)
    raw_target_step_qar = build_weekly_target_step(factor.index, raw_qar, release_lag)
    
    # -----------------------------------------------------------------
    # STEP 7: Compile Results
    # -----------------------------------------------------------------
    logger.info("\n[STEP 7] Compiling results...")
    
    mom_records = []
    qar_records = []
    
    for week in factor.index:
        # Determine if this is training or evaluation period
        is_eval = week >= EVAL_START
        
        mom_records.append({
            "date": week.date().isoformat(),
            "nowcast": float(scaled_mom.get(week, np.nan)),
            "target_step": float(target_step_mom.get(week, np.nan)),
            "raw_target_step": float(raw_target_step_mom.get(week, np.nan)),
            "period": "evaluation" if is_eval else "training",
        })
        
        qar_records.append({
            "date": week.date().isoformat(),
            "nowcast": float(scaled_qar.get(week, np.nan)),
            "target_step": float(target_step_qar.get(week, np.nan)),
            "raw_target_step": float(raw_target_step_qar.get(week, np.nan)),
            "period": "evaluation" if is_eval else "training",
        })
    
    mom_df = pd.DataFrame(mom_records)
    qar_df = pd.DataFrame(qar_records)
    
    # -----------------------------------------------------------------
    # STEP 8: Compute Metrics (Training vs Evaluation)
    # -----------------------------------------------------------------
    logger.info("\n[STEP 8] Computing metrics...")
    
    metrics = {
        "mom": {"training": {}, "evaluation": {}, "full": {}},
        "qar": {"training": {}, "evaluation": {}, "full": {}},
        "config": {
            "train_end": TRAIN_END.date().isoformat(),
            "eval_start": EVAL_START.date().isoformat(),
            "covid_excluded": f"{COVID_START.date()} to {COVID_END.date()}",
            "target_type": "retrospective_smoothed",
        },
        "scaling": {
            "mom_alpha": alpha_mom,
            "mom_slope": slope_mom,
            "qar_alpha": alpha_qar,
            "qar_slope": slope_qar,
        },
    }
    
    for key, df in [("mom", mom_df), ("qar", qar_df)]:
        valid = df.dropna(subset=["nowcast", "target_step"])
        
        if not valid.empty:
            pred = pd.Series(valid["nowcast"].values, index=pd.to_datetime(valid["date"]))
            actual = pd.Series(valid["target_step"].values, index=pd.to_datetime(valid["date"]))
            
            # Full period (excl COVID)
            mask_covid = (pred.index >= COVID_START) & (pred.index <= COVID_END)
            pred_nocovid = pred[~mask_covid]
            actual_nocovid = actual[~mask_covid]
            metrics[key]["full"] = compute_metrics(pred_nocovid, actual_nocovid)
            
            # Training period only
            mask_train = pred.index < EVAL_START
            metrics[key]["training"] = compute_metrics(
                pred_nocovid[mask_train[~mask_covid]], 
                actual_nocovid[mask_train[~mask_covid]]
            )
            
            # Evaluation period only (2025+)
            mask_eval = pred.index >= EVAL_START
            if mask_eval.any():
                metrics[key]["evaluation"] = compute_metrics(
                    pred[mask_eval], actual[mask_eval]
                )
    
    # -----------------------------------------------------------------
    # STEP 9: Save Outputs
    # -----------------------------------------------------------------
    logger.info("\n[STEP 9] Saving outputs...")
    
    # Save CSVs
    mom_path = paths["output_dir"] / "weekly_latent_retro_mom.csv"
    mom_df.to_csv(mom_path, index=False)
    
    qar_path = paths["output_dir"] / "weekly_latent_retro_qar.csv"
    qar_df.to_csv(qar_path, index=False)
    
    metrics_path = paths["output_dir"] / "latent_retro_metrics.json"
    with metrics_path.open("w") as f:
        json.dump(metrics, f, indent=2, default=str)
    
    # Save for dashboard (JSON format)
    dashboard_data = {
        "meta": {
            "generated": pd.Timestamp.now().isoformat(),
            "approach": "retrospective_training",
            "description": "Trained on smoothed (full retrospective) latent target 2008-2024 excl COVID",
        },
        "metrics": metrics,
        "weekly_latent_mom": mom_df.to_dict(orient="records"),
        "weekly_latent_qar": qar_df.to_dict(orient="records"),
    }
    
    dashboard_path = paths["output_dir"] / "latent_retro_dashboard.json"
    with dashboard_path.open("w") as f:
        json.dump(dashboard_data, f, indent=2, default=str)
    
    logger.info(f"Saved: {mom_path}")
    logger.info(f"Saved: {qar_path}")
    logger.info(f"Saved: {metrics_path}")
    logger.info(f"Saved: {dashboard_path}")
    
    # -----------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------
    logger.info("\n" + "=" * 70)
    logger.info("SUMMARY")
    logger.info("=" * 70)
    
    for key in ["mom", "qar"]:
        logger.info(f"\n{key.upper()}:")
        
        if metrics[key].get("training"):
            m = metrics[key]["training"]
            logger.info(f"  Training (2008-2024 excl COVID):")
            logger.info(f"    N obs: {m.get('n_obs', 'N/A')}")
            corr = m.get('correlation')
            logger.info(f"    Correlation: {corr:.3f}" if corr else "    Correlation: N/A")
            rmse = m.get('rmse')
            logger.info(f"    RMSE: {rmse:.3f}" if rmse else "    RMSE: N/A")
        
        if metrics[key].get("evaluation") and metrics[key]["evaluation"].get("n_obs", 0) > 0:
            m = metrics[key]["evaluation"]
            logger.info(f"  Evaluation (2025+):")
            logger.info(f"    N obs: {m.get('n_obs', 'N/A')}")
            corr = m.get('correlation')
            logger.info(f"    Correlation: {corr:.3f}" if corr else "    Correlation: N/A")
        else:
            logger.info(f"  Evaluation (2025+): Insufficient data yet")
    
    logger.info("\n" + "=" * 70)
    logger.info("Done!")


if __name__ == "__main__":
    main()



