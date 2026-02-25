import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union


@dataclass
class ForecastResult:
    model_name: str
    value: float
    rmse: Optional[float] = None
    weight: float = 0.0


def compute_model_rmses(
    config_path: Path,
    model_types: List[str],
    backtest_start: str,
    backtest_end: str,
    step_days: int = 14,
    logger: Optional[logging.Logger] = None,
    wei_config_path: Optional[Path] = None,
) -> Dict[str, float]:
    """
    Compute out-of-sample RMSEs for each model type via backtesting.
    
    Args:
        config_path: Path to config.yaml
        model_types: List of model types to backtest (e.g., ["dfm", "bridge", "midas"])
        backtest_start: Start date for backtest (YYYY-MM-DD)
        backtest_end: End date for backtest (YYYY-MM-DD)
        step_days: Days between backtest points
        logger: Optional logger
        wei_config_path: Path to wei_config.yaml for MIDAS backtest
        
    Returns:
        Dictionary mapping model_name -> RMSE
    """
    from src.config import load_config
    from src.nowcast import NowcastEngine
    from src.db import VintageDB
    
    cfg = load_config(config_path)
    target_series = cfg.get("target", {}).get("series", "EZ_IP")
    
    # Load actual target values for comparison
    db_path = cfg["paths"]["root_dir"] / "data" / "vintages.db"
    db = VintageDB(db_path)
    actuals = db.get_vintage(target_series)
    
    if actuals.empty:
        if logger:
            logger.warning("No actuals available for RMSE computation")
        return {}
    
    # Convert to MoM percent change for comparison
    actuals_mom = 100.0 * actuals.pct_change(fill_method=None)
    actuals_mom.index = actuals_mom.index.to_period("M").to_timestamp("M")
    actuals_mom = actuals_mom.groupby(level=0).last()
    
    rmses = {}
    
    for model_type in model_types:
        if model_type.lower() == "midas":
            # MIDAS uses the weekly index pipeline
            if wei_config_path is None:
                if logger:
                    logger.warning("No wei_config_path provided for MIDAS backtest")
                continue
            
            if logger:
                logger.info(f"Backtesting MIDAS...")
            
            try:
                from src.weekly_index import compute_weekly_index
                
                backtest_dates = pd.date_range(start=backtest_start, end=backtest_end, freq=f"{step_days}D")
                errors = []
                
                for as_of in backtest_dates:
                    try:
                        result = compute_weekly_index(wei_config_path, as_of=as_of.strftime("%Y-%m-%d"))
                        if result.forecast_details:
                            target_month = pd.Timestamp(result.forecast_details.get("target_month", ""))
                            forecast = result.forecast_details.get("nowcast")
                            
                            if target_month in actuals_mom.index and pd.notna(forecast):
                                actual = actuals_mom.loc[target_month]
                                if pd.notna(actual):
                                    errors.append(forecast - actual)
                    except Exception as e:
                        if logger:
                            logger.debug(f"MIDAS backtest failed for {as_of.date()}: {e}")
                
                if errors:
                    rmse = np.sqrt(np.mean(np.array(errors) ** 2))
                    rmses["MIDAS"] = float(rmse)
                    if logger:
                        logger.info(f"  MIDAS RMSE: {rmse:.4f} ({len(errors)} obs)")
                else:
                    if logger:
                        logger.warning(f"  No valid error observations for MIDAS")
                        
            except Exception as e:
                if logger:
                    logger.error(f"Backtest failed for MIDAS: {e}")
            
            continue
        
        if logger:
            logger.info(f"Backtesting {model_type}...")
        
        # Temporarily override model type in config
        cfg_copy = cfg.copy()
        cfg_copy["model"] = cfg_copy.get("model", {}).copy()
        cfg_copy["model"]["type"] = model_type
        
        try:
            engine = NowcastEngine(cfg_copy, logger)
            backtest_df = engine.backtest(backtest_start, backtest_end, step_days)
            
            if backtest_df.empty:
                if logger:
                    logger.warning(f"Empty backtest for {model_type}")
                continue
            
            # Match forecasts to actuals
            errors = []
            for _, row in backtest_df.iterrows():
                target_month = pd.Timestamp(row["target_month"])
                forecast = row["nowcast"]
                
                if target_month in actuals_mom.index:
                    actual = actuals_mom.loc[target_month]
                    if pd.notna(actual) and pd.notna(forecast):
                        errors.append(forecast - actual)
            
            if errors:
                rmse = np.sqrt(np.mean(np.array(errors) ** 2))
                rmses[model_type.upper()] = float(rmse)
                if logger:
                    logger.info(f"  {model_type.upper()} RMSE: {rmse:.4f} ({len(errors)} obs)")
            else:
                if logger:
                    logger.warning(f"  No valid error observations for {model_type}")
                    
        except Exception as e:
            if logger:
                logger.error(f"Backtest failed for {model_type}: {e}")
    
    return rmses


def load_or_compute_rmses(
    config_path: Path,
    cache_path: Optional[Path] = None,
    recompute: bool = False,
    logger: Optional[logging.Logger] = None,
    wei_config_path: Optional[Path] = None,
) -> Dict[str, float]:
    """
    Load cached RMSEs or compute them if not available.
    
    Args:
        config_path: Path to config.yaml
        cache_path: Path to RMSE cache file (JSON). Defaults to output/model_rmses.json
        recompute: Force recomputation even if cache exists
        logger: Optional logger
        wei_config_path: Path to wei_config.yaml for MIDAS backtest
        
    Returns:
        Dictionary mapping model_name -> RMSE
    """
    if cache_path is None:
        cache_path = config_path.parent.parent / "output" / "model_rmses.json"
    
    # Try to load from cache
    if cache_path.exists() and not recompute:
        try:
            with open(cache_path, "r") as f:
                cached = json.load(f)
            if logger:
                logger.info(f"Loaded cached RMSEs from {cache_path}")
            return cached.get("rmses", {})
        except Exception as e:
            if logger:
                logger.warning(f"Failed to load RMSE cache: {e}")
    
    # Compute RMSEs via backtest
    # Use last 12 months of data for RMSE estimation
    end_date = pd.Timestamp.now() - pd.DateOffset(months=1)  # Exclude most recent (may not have actuals)
    start_date = end_date - pd.DateOffset(months=12)
    
    # Include MIDAS if wei_config_path is provided
    model_types = ["dfm", "bridge"]
    if wei_config_path is not None:
        model_types.append("midas")
    
    rmses = compute_model_rmses(
        config_path=config_path,
        model_types=model_types,
        backtest_start=start_date.strftime("%Y-%m-%d"),
        backtest_end=end_date.strftime("%Y-%m-%d"),
        step_days=14,
        logger=logger,
        wei_config_path=wei_config_path,
    )
    
    # Cache the results
    if rmses:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "w") as f:
                json.dump({
                    "rmses": rmses,
                    "computed_at": pd.Timestamp.now().isoformat(),
                    "backtest_start": start_date.strftime("%Y-%m-%d"),
                    "backtest_end": end_date.strftime("%Y-%m-%d"),
                }, f, indent=2)
            if logger:
                logger.info(f"Cached RMSEs to {cache_path}")
        except Exception as e:
            if logger:
                logger.warning(f"Failed to cache RMSEs: {e}")
    
    return rmses


class EnsembleModel:
    """
    Combines forecasts from multiple models using weighted averaging.
    Supports:
    - Simple Average (Equal weights)
    - Inverse MSE/RMSE (Performance-based weights)
    
    For inverse_rmse weighting, models without RMSEs get a fallback RMSE
    based on the average of other models' RMSEs (conservative approach).
    """
    
    def __init__(self, method: str = "inverse_rmse"):
        self.method = method
        self.forecasts: List[ForecastResult] = []
        
    def add_model(self, name: str, value: float, rmse: Optional[float] = None):
        """Add a model forecast to the ensemble."""
        if pd.isna(value):
            return
        self.forecasts.append(ForecastResult(model_name=name, value=value, rmse=rmse))
        
    def compute(self) -> Dict[str, Union[float, Dict[str, float]]]:
        """
        Compute the ensemble forecast and weights.
        Returns dictionary with 'value', 'weights', and 'method'.
        """
        if not self.forecasts:
            return {"value": np.nan, "weights": {}, "method": self.method}
        
        method_used = self.method
        
        if self.method == "inverse_rmse":
            # Get models with valid RMSEs
            with_rmse = [f for f in self.forecasts if f.rmse is not None and f.rmse > 0]
            without_rmse = [f for f in self.forecasts if f.rmse is None or f.rmse <= 0]
            
            if not with_rmse:
                # No RMSEs at all - fall back to simple average
                method_used = "simple"
            elif without_rmse:
                # Some models have RMSEs, some don't
                # Assign fallback RMSE = max of existing RMSEs (conservative, lower weight)
                fallback_rmse = max(f.rmse for f in with_rmse) * 1.2  # 20% penalty
                for f in without_rmse:
                    f.rmse = fallback_rmse
        
        values = np.array([f.value for f in self.forecasts])
        
        if method_used == "inverse_rmse":
            # Inverse MSE weighting (1/MSE)
            mses = np.array([f.rmse**2 for f in self.forecasts])
            inv_mses = 1.0 / mses
            weights = inv_mses / inv_mses.sum()
        else:
            # Simple average
            n = len(self.forecasts)
            weights = np.ones(n) / n
            
        ensemble_value = np.sum(values * weights)
        
        weight_dict = {
            f.model_name: float(w) 
            for f, w in zip(self.forecasts, weights)
        }
        
        return {
            "value": float(ensemble_value),
            "weights": weight_dict,
            "method": method_used
        }



