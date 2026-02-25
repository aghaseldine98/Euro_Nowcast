from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.release_lags import apply_release_lag
from src.utils import month_end, winsorize_series, zscore_clip


class DataPanelBuilder:
    """Build a monthly panel with transformations and ragged-edge masking."""

    def __init__(
        self,
        series_meta: Dict[str, Any],
        release_lags: Dict[str, int],
        processing_cfg: Dict[str, Any],
        logger: logging.Logger | None = None,
    ) -> None:
        self.series_meta = series_meta
        self.release_lags = release_lags
        self.processing_cfg = processing_cfg
        self.logger = logger or logging.getLogger(__name__)

    def build(self, raw_series: Dict[str, pd.Series], as_of: pd.Timestamp) -> pd.DataFrame:
        monthly: Dict[str, pd.Series] = {}
        aggregation = self.processing_cfg.get("daily_aggregation", "mean")
        outlier_cfg = self.processing_cfg.get("outlier", {})

        for name, series in raw_series.items():
            meta = self.series_meta.get(name, {})
            lag = self.release_lags.get(name, 0)
            masked = apply_release_lag(series, lag, as_of)
            masked = _apply_pre_aggregation(masked, meta)

            freq = meta.get("frequency", "monthly")
            monthly_series = _resample_to_monthly(masked, freq, aggregation)

            transform = meta.get("transform", "level")
            transformed = _transform_series(monthly_series, transform)

            cleaned = _apply_outlier_handling(transformed, outlier_cfg)
            monthly[name] = cleaned

        panel = pd.DataFrame(monthly)
        if panel.empty:
            return panel

        panel = panel.sort_index()
        panel = _ensure_monthly_index(panel, as_of)
        return panel

    def save_panel(self, panel: pd.DataFrame, path: Path) -> None:
        df = panel.copy()
        df.index.name = "date"
        df.reset_index().to_csv(path, index=False)


def _resample_to_monthly(series: pd.Series, frequency: str, aggregation: str) -> pd.Series:
    if series.empty:
        return series
    freq = (frequency or "monthly").lower()
    s = series.copy()
    s.index = pd.to_datetime(s.index)
    s = s.sort_index()

    if freq in ["daily", "d", "weekly", "w"]:
        if aggregation == "sum":
            return s.resample("M").sum()
        return s.resample("M").mean()

    if freq in ["monthly", "m"]:
        s.index = s.index.to_period("M").to_timestamp("M")
        return s.groupby(level=0).last()

    return s.resample("M").mean()


def _apply_pre_aggregation(series: pd.Series, meta: Dict[str, Any]) -> pd.Series:
    window = meta.get("rolling_window")
    if not window:
        return series
    window = int(window)
    min_periods = int(meta.get("rolling_min_periods", window))
    center = bool(meta.get("rolling_center", False))
    return series.rolling(window=window, min_periods=min_periods, center=center).mean()


def _transform_series(series: pd.Series, transform: str) -> pd.Series:
    if series.empty:
        return series
    transform = (transform or "level").lower()

    if transform == "level":
        return series
    if transform in ["mom_pct", "pct_change"]:
        return 100.0 * series.pct_change(fill_method=None)
    if transform in ["mom_diff", "diff"]:
        return series.diff()
    if transform == "yoy_pct":
        return 100.0 * series.pct_change(12, fill_method=None)
    if transform == "log":
        return np.log(series.replace(0, np.nan))
    if transform == "log_diff":
        return 100.0 * np.log(series).diff()

    raise ValueError(f"Unknown transform: {transform}")


def _apply_outlier_handling(series: pd.Series, outlier_cfg: Dict[str, Any]) -> pd.Series:
    method = (outlier_cfg.get("method") or "none").lower()
    if method == "winsorize":
        lower = float(outlier_cfg.get("lower", 0.01))
        upper = float(outlier_cfg.get("upper", 0.99))
        return winsorize_series(series, lower, upper)
    if method == "zscore_clip":
        z = float(outlier_cfg.get("z", 3.0))
        return zscore_clip(series, z)
    return series


def _ensure_monthly_index(panel: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """
    Ensure panel has a complete monthly index.
    
    The end date is determined by the latest actual data in the panel,
    NOT by the as_of date. This prevents creating empty future months
    that have no supporting data.
    """
    if panel.empty:
        return panel
    
    start = panel.index.min()
    if pd.isna(start):
        return panel
    
    # Find the latest month that has ANY non-null data (excluding target)
    # This ensures we only extend to months with actual predictor data
    latest_data_dates = []
    for col in panel.columns:
        col_data = panel[col].dropna()
        if not col_data.empty:
            latest_data_dates.append(col_data.index.max())
    
    if not latest_data_dates:
        return panel
    
    # Use the latest month with data, capped at as_of
    latest_data_month = max(latest_data_dates)
    end = min(month_end(as_of), latest_data_month)
    
    full_index = pd.date_range(start=start, end=end, freq="ME")
    return panel.reindex(full_index)
