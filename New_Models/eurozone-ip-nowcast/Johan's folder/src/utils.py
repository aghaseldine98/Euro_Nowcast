from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def get_logger(name: str, logs_dir: Path, level: str = "INFO") -> logging.Logger:
    ensure_dir(logs_dir)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    file_handler = logging.FileHandler(logs_dir / f"{name}.log")
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def parse_date(value: Optional[str]) -> pd.Timestamp:
    if value is None:
        return pd.Timestamp.today().normalize()
    return pd.to_datetime(value).normalize()


def month_end(date: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(date).to_period("M").to_timestamp("M")


def winsorize_series(series: pd.Series, lower: float, upper: float) -> pd.Series:
    if series.dropna().empty:
        return series
    lo = series.quantile(lower)
    hi = series.quantile(upper)
    return series.clip(lower=lo, upper=hi)


def zscore_clip(series: pd.Series, z: float = 3.0) -> pd.Series:
    if series.dropna().empty:
        return series
    mean = series.mean()
    std = series.std()
    if std == 0 or np.isnan(std):
        return series
    return series.clip(lower=mean - z * std, upper=mean + z * std)


def confidence_interval(mean: float, se: float, level: float) -> Tuple[float, float]:
    if se is None or np.isnan(se):
        return (np.nan, np.nan)
    z = norm.ppf(0.5 + level / 2.0)
    return mean - z * se, mean + z * se
