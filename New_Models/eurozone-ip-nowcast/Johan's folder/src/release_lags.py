from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import yaml


def load_release_calendar(path: Path) -> Dict[str, int]:
    """Load series-specific release lags in days."""
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        calendar = yaml.safe_load(f) or {}
    return {str(k): int(v) for k, v in calendar.items()}


def resolve_release_lags(
    series_meta: Dict[str, Any],
    calendar: Dict[str, int],
    default_lag: int,
) -> Dict[str, int]:
    """Merge calendar lags with per-series overrides."""
    lags: Dict[str, int] = {}
    for name, meta in series_meta.items():
        if meta.get("release_lag_days") is not None:
            lags[name] = int(meta["release_lag_days"])
        elif name in calendar:
            lags[name] = int(calendar[name])
        else:
            lags[name] = int(default_lag)
    return lags


def apply_release_lag(
    series: pd.Series, lag_days: int, as_of: pd.Timestamp
) -> pd.Series:
    """Mask observations not yet released as of a given date."""
    if series.empty:
        return series
    idx = pd.to_datetime(series.index)
    available = idx + pd.Timedelta(days=int(lag_days)) <= as_of
    masked = series.copy()
    masked.loc[~available] = np.nan
    return masked
