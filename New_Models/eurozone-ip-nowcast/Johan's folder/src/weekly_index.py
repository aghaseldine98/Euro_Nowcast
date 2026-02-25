import json
import yaml
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor

from src.config import load_config
from src.release_lags import apply_release_lag
from src.utils import ensure_dir, get_logger
from src.db import VintageDB
from src.data_loader import REALTIME_MODES, VintageDataLoader
from src.model import MIDASModel, dfm_factor, pca_em, pca_complete


@dataclass
class WeeklyIndexResult:
    panel: pd.DataFrame
    standardized_panel: pd.DataFrame
    raw_factor: pd.Series
    scaled_index: pd.Series  # Weekly Factor scaled to Monthly Target Mean/Std (The "WEI")
    target_weekly: pd.Series
    target_monthly: pd.Series
    loadings: pd.Series
    variance_explained: float
    contributions: Optional[pd.DataFrame] = None
    forecast_details: Optional[Dict[str, Any]] = None
    quarterly_forecast: Optional[pd.Series] = None
    news_decomposition: Optional[Dict[str, float]] = None
    provenance: Optional[pd.DataFrame] = None
    run_metadata: Optional[Dict[str, Any]] = None


@dataclass
class FixedModelParams:
    """
    Pre-estimated model parameters for fixed-loadings mode.
    
    This enables institutional-grade backtesting where:
    1. Loadings are estimated ONCE on the full historical sample
    2. The same loadings are applied to each backtest vintage
    3. Scaling parameters (alpha, slope) are computed once from full sample
    
    This approach matches how professional indices (NY Fed WEI, Chicago Fed CFNAI)
    are constructed - they don't re-estimate the model each week.
    """
    loadings: pd.Series  # Factor loadings from full-sample estimation
    panel_means: pd.Series  # Series means for standardization
    panel_stds: pd.Series  # Series stds for standardization
    mu_factor: float  # Fixed factor mean (training sample)
    sigma_factor: float  # Fixed factor std (training sample)
    scaling_alpha: float  # Intercept for scaling factor to IP MoM units
    scaling_slope: float  # Slope for scaling factor to IP MoM units
    variance_explained: float  # From full-sample estimation
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary for storage."""
        return {
            "loadings": self.loadings.to_dict(),
            "panel_means": self.panel_means.to_dict(),
            "panel_stds": self.panel_stds.to_dict(),
            "mu_factor": self.mu_factor,
            "sigma_factor": self.sigma_factor,
            "scaling_alpha": self.scaling_alpha,
            "scaling_slope": self.scaling_slope,
            "variance_explained": self.variance_explained,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FixedModelParams":
        """Deserialize from dictionary."""
        return cls(
            loadings=pd.Series(data["loadings"]),
            panel_means=pd.Series(data["panel_means"]),
            panel_stds=pd.Series(data["panel_stds"]),
            mu_factor=float(data.get("mu_factor", 0.0)),
            sigma_factor=float(data.get("sigma_factor", 1.0)),
            scaling_alpha=float(data["scaling_alpha"]),
            scaling_slope=float(data["scaling_slope"]),
            variance_explained=float(data["variance_explained"]),
        )


def load_fixed_params(path: Path) -> FixedModelParams:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return FixedModelParams.from_dict(data)


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_release_lags(
    cfg: Dict[str, Any], series_cfg: Dict[str, Any]
) -> Tuple[bool, Dict[str, int]]:
    lags_cfg = cfg.get("release_lags", {})
    enabled = bool(lags_cfg.get("enabled", False))
    default_lag = int(lags_cfg.get("default_lag_days", 0))
    series_lags = lags_cfg.get("series", {}) or {}
    resolved: Dict[str, int] = {}
    for name in series_cfg:
        resolved[name] = int(series_lags.get(name, default_lag))
    return enabled, resolved


def resolve_paths(cfg: Dict[str, Any], config_path: Path) -> Dict[str, Path]:
    base_dir = config_path.resolve().parent
    root_dir = base_dir.parent if base_dir.name == "src" else base_dir
    paths = cfg.get("paths", {})

    def _resolve(value: str, default: str) -> Path:
        raw = Path(str(paths.get(value, default)))
        if not raw.is_absolute():
            raw = (root_dir / raw).resolve()
        return raw

    return {
        "root_dir": root_dir,
        "raw_dir": _resolve("raw_dir", "data/raw"),
        "weekly_dir": _resolve("weekly_dir", "data/weekly"),
        "output_dir": _resolve("output_dir", "output"),
        "logs_dir": _resolve("logs_dir", "logs"),
        "main_config_path": _resolve("main_config_path", "config.yaml"),
        "db_path": root_dir / "data" / "vintages.db",
    }


def infer_week_rule(week_ending: str) -> str:
    if not week_ending:
        return "W-SUN"
    if week_ending.upper().startswith("W-"):
        return week_ending.upper()

    mapping = {
        "SUN": "W-SUN",
        "SUNDAY": "W-SUN",
        "MON": "W-MON",
        "MONDAY": "W-MON",
        "TUE": "W-TUE",
        "TUESDAY": "W-TUE",
        "WED": "W-WED",
        "WEDNESDAY": "W-WED",
        "THU": "W-THU",
        "THURSDAY": "W-THU",
        "FRI": "W-FRI",
        "FRIDAY": "W-FRI",
        "SAT": "W-SAT",
        "SATURDAY": "W-SAT",
    }
    return mapping.get(week_ending.upper(), "W-SUN")


def load_series(meta: Dict[str, Any], raw_dir: Path) -> pd.Series:
    """Load series from CSV (legacy support for migration)."""
    file_path = raw_dir / str(meta["file"])
    if not file_path.exists():
        return pd.Series(dtype=float)

    df = pd.read_csv(file_path)
    date_col = meta.get("date_col", "date")
    value_col = meta.get("value_col", "value")
    if date_col not in df.columns or value_col not in df.columns:
        return pd.Series(dtype=float)

    dayfirst = bool(meta.get("dayfirst", False))
    df = df[[date_col, value_col]].copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=dayfirst)
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col)
    series = pd.Series(df[value_col].values, index=df[date_col])
    return series


def apply_rolling(series: pd.Series, meta: Dict[str, Any]) -> pd.Series:
    window = meta.get("rolling_window")
    if not window:
        return series
    window = int(window)
    min_periods = int(meta.get("rolling_min_periods", window))
    center = bool(meta.get("rolling_center", False))
    return series.rolling(window=window, min_periods=min_periods, center=center).mean()


def to_monthly(series: pd.Series, frequency: str, monthly_agg: str) -> pd.Series:
    s = series.dropna().sort_index()
    freq = (frequency or "monthly").lower()
    if s.empty:
        return s

    if freq in ["monthly", "m"]:
        s.index = s.index.to_period("M").to_timestamp("M")
        return s.groupby(level=0).last()

    if monthly_agg == "sum":
        return s.resample("ME").sum()
    return s.resample("ME").mean()


def monthly_mom(
    series: pd.Series, method: str, level_center: Optional[float] = None
) -> pd.Series:
    if series.empty:
        return series
    method = (method or "log").lower()
    if method in ["level", "level_centered"]:
        if method == "level_centered":
            center = float(level_center) if level_center is not None else 0.0
            return series - center
        return series
    if method in ["log", "log_diff"]:
        return 100.0 * np.log(series).diff()
    if method in ["mom_pct", "pct_change"]:
        return 100.0 * series.pct_change(fill_method=None)
    if method in ["mom_diff", "diff"]:
        return series.diff()
    raise ValueError(f"Unknown monthly_mom method: {method}")


def place_monthly_observations(
    mom: pd.Series,
    weekly_index: pd.DatetimeIndex,
    observation: str,
    lag_days: int,
    as_of: Optional[pd.Timestamp],
) -> pd.Series:
    weekly = pd.Series(index=weekly_index, dtype=float)
    if mom.empty:
        return weekly

    observation = (observation or "release_week").lower()
    for date, value in mom.dropna().items():
        if observation == "last_week":
            release_date = date
            eligible = weekly_index[weekly_index <= date]
            week = eligible.max() if len(eligible) else pd.NaT
        else:
            release_date = date + pd.Timedelta(days=int(lag_days))
            eligible = weekly_index[weekly_index >= release_date]
            week = eligible.min() if len(eligible) else pd.NaT

        if as_of is not None and release_date > as_of:
            continue
        if pd.isna(week):
            continue
        weekly.loc[week] = value

    return weekly


def expand_monthly_to_weekly(monthly: pd.Series, weekly_index: pd.DatetimeIndex) -> pd.Series:
    if monthly.empty:
        return pd.Series(index=weekly_index, dtype=float)
    monthly = monthly.copy()
    monthly.index = monthly.index.to_period("M")
    weekly_periods = weekly_index.to_period("M")
    values = monthly.reindex(weekly_periods).to_numpy()
    return pd.Series(values, index=weekly_index)


def to_weekly_level(
    series: pd.Series,
    frequency: str,
    weekly_rule: str,
    weekly_index: pd.DatetimeIndex,
    weekly_agg: str,
    monthly_agg: str,
) -> pd.Series:
    s = series.dropna().sort_index()
    if s.empty:
        return pd.Series(index=weekly_index, dtype=float)

    freq = (frequency or "weekly").lower()
    if freq in ["daily", "d", "weekly", "w"]:
        if weekly_agg == "sum":
            weekly = s.resample(weekly_rule).sum()
        else:
            weekly = s.resample(weekly_rule).mean()
        return weekly.reindex(weekly_index)

    if freq in ["monthly", "m"]:
        monthly = to_monthly(s, freq, monthly_agg)
        return expand_monthly_to_weekly(monthly, weekly_index)

    weekly = s.resample(weekly_rule).mean()
    return weekly.reindex(weekly_index)


def weekly_mom_interpolate(
    series: pd.Series,
    frequency: str,
    weekly_index: pd.DatetimeIndex,
    monthly_agg: str,
    interpolation: str,
) -> pd.Series:
    monthly = to_monthly(series, frequency, monthly_agg)
    mom = 100.0 * monthly.pct_change(fill_method=None)
    weekly = mom.reindex(weekly_index).interpolate(method=interpolation)
    return weekly


def weekly_mom_step(
    series: pd.Series,
    frequency: str,
    weekly_index: pd.DatetimeIndex,
    monthly_agg: str,
) -> pd.Series:
    monthly = to_monthly(series, frequency, monthly_agg)
    mom = 100.0 * monthly.pct_change(fill_method=None)
    weekly = mom.reindex(weekly_index, method="ffill")
    return weekly


def weekly_mom_approx(
    series: pd.Series,
    frequency: str,
    weekly_rule: str,
    weekly_index: pd.DatetimeIndex,
    weekly_agg: str,
    monthly_agg: str,
) -> pd.Series:
    weekly_level = to_weekly_level(
        series, frequency, weekly_rule, weekly_index, weekly_agg, monthly_agg
    )
    if weekly_level.empty:
        return weekly_level

    prev_dates = weekly_index - pd.DateOffset(months=1)
    idx = weekly_index.get_indexer(prev_dates, method="ffill")
    prev_vals = np.where(idx >= 0, weekly_level.values[idx], np.nan)
    curr_vals = weekly_level.values
    mom = (curr_vals / prev_vals - 1.0) * 100.0
    mom[np.isinf(mom)] = np.nan
    return pd.Series(mom, index=weekly_index)


def _choose_week_lag(weekly_index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    target = weekly_index - pd.DateOffset(months=1)
    lag4 = weekly_index - pd.Timedelta(days=28)
    lag5 = weekly_index - pd.Timedelta(days=35)
    diff4 = (lag4 - target).to_numpy()
    diff5 = (lag5 - target).to_numpy()
    use4 = np.abs(diff4) <= np.abs(diff5)
    chosen = np.where(use4, lag4, lag5)
    return pd.DatetimeIndex(chosen)


def weekly_mom_log_approx(
    weekly_level: pd.Series, weekly_index: pd.DatetimeIndex
) -> pd.Series:
    level = weekly_level.reindex(weekly_index)
    prev_dates = _choose_week_lag(weekly_index)
    idx = weekly_index.get_indexer(prev_dates)
    prev_vals = np.where(idx >= 0, level.values[idx], np.nan)
    curr_vals = level.values
    mom = np.full_like(curr_vals, np.nan, dtype=float)
    valid = (curr_vals > 0) & (prev_vals > 0)
    mom[valid] = 100.0 * (np.log(curr_vals[valid]) - np.log(prev_vals[valid]))
    return pd.Series(mom, index=weekly_index)


def weekly_log_change(series: pd.Series, periods: int) -> pd.Series:
    if series.empty:
        return series
    s = series.sort_index()
    shifted = s.shift(periods)
    out = pd.Series(index=s.index, dtype=float)
    valid = (s > 0) & (shifted > 0)
    out.loc[valid] = 100.0 * (np.log(s[valid]) - np.log(shifted[valid]))
    fallback = 100.0 * (s / shifted - 1.0)
    out.loc[~valid] = fallback.loc[~valid]
    return out


def standardize_panel(
    panel: pd.DataFrame, method: str, window: int, min_periods: int
) -> pd.DataFrame:
    if panel.empty:
        return panel

    if method == "rolling":
        mean = panel.rolling(window=window, min_periods=min_periods).mean()
        std = panel.rolling(window=window, min_periods=min_periods).std()
        standardized = (panel - mean) / std
        return standardized

    mean = panel.mean(skipna=True)
    std = panel.std(skipna=True)
    standardized = (panel - mean) / std
    return standardized


def apply_weights(panel: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    if panel.empty:
        return panel
    series_cfg = cfg.get("series", {})
    weighted = panel.copy()
    for name, meta in series_cfg.items():
        if name not in weighted.columns:
            continue
        weight = meta.get("weight")
        if weight is None:
            continue
        try:
            weight_val = float(weight)
        except (TypeError, ValueError):
            continue
        weighted[name] = weighted[name] * weight_val
    return weighted


def apply_idiosyncratic_variance(panel: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    if panel.empty:
        return panel
    series_cfg = cfg.get("series", {})
    adjusted = panel.copy()
    for name, meta in series_cfg.items():
        if name not in adjusted.columns:
            continue
        multiplier = meta.get("idiosyncratic_variance_multiplier")
        if multiplier is None:
            continue
        try:
            mult_val = float(multiplier)
        except (TypeError, ValueError):
            continue
        if mult_val <= 0:
            continue
        scale = 1.0 / np.sqrt(mult_val)
        adjusted[name] = adjusted[name] * scale
    return adjusted


def _parse_target_dates(
    df: pd.DataFrame,
    date_col: str,
    dayfirst: bool,
    date_format: Optional[str],
) -> pd.Series:
    if date_format:
        return pd.to_datetime(df[date_col], errors="coerce", format=str(date_format))
    sample = df[date_col].dropna().astype(str).head(5)
    if not sample.empty and sample.str.match(r"^\d{4}-\d{2}-\d{2}$").all():
        dayfirst = False
    return pd.to_datetime(df[date_col], errors="coerce", dayfirst=dayfirst)


def load_target_mom(cfg: Dict[str, Any], paths: Dict[str, Path]) -> pd.Series:
    scaling_cfg = cfg.get("scaling", {})
    use_main = bool(scaling_cfg.get("use_main_config", True))

    if use_main:
        main_cfg = load_config(paths["main_config_path"])
        target_series = scaling_cfg.get("target_series") or main_cfg.get("target", {}).get("series")
        series_meta = main_cfg.get("series", {}).get(target_series, {})
        raw_dir = main_cfg["paths"]["raw_dir"]
        file_path = raw_dir / series_meta.get("file", "")
    else:
        target_series = scaling_cfg.get("target_series")
        file_path = paths["raw_dir"] / str(scaling_cfg.get("target_file", ""))

    if not file_path.exists():
        return pd.Series(dtype=float)

    df = pd.read_csv(file_path)
    date_col = scaling_cfg.get("date_col", "date")
    value_col = scaling_cfg.get("value_col", "value")
    if date_col not in df.columns or value_col not in df.columns:
        # Fallback: check if series_meta has these details if we used main_cfg
        if use_main:
             date_col = series_meta.get("date_col", "date")
             value_col = series_meta.get("value_col", "value")
             if date_col not in df.columns or value_col not in df.columns:
                 return pd.Series(dtype=float)
        else:
             return pd.Series(dtype=float)

    dayfirst = False
    date_format = scaling_cfg.get("date_format")
    if use_main:
        dayfirst = bool(series_meta.get("dayfirst", False))
        date_format = series_meta.get("date_format", date_format)
        
    df = df[[date_col, value_col]].copy()
    df[date_col] = _parse_target_dates(df, date_col, dayfirst, date_format)
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col)
    series = pd.Series(df[value_col].values, index=df[date_col])

    transform = scaling_cfg.get("target_transform", "mom_pct").lower()
    if transform in ["mom_pct", "pct_change"]:
        series = 100.0 * series.pct_change(fill_method=None)
    elif transform in ["mom_diff", "diff"]:
        series = series.diff()
    elif transform == "log_diff":
        series = 100.0 * np.log(series).diff()
    elif transform == "qar":
        # Calculate monthly MoM (decimal)
        mom = series.pct_change(fill_method=None)
        # 3-month rolling compound growth = Q/Q
        qoq = (1.0 + mom).rolling(3).apply(np.prod, raw=True) - 1.0
        # Annualize to QAR %
        series = 100.0 * ((1.0 + qoq) ** 4 - 1.0)

    series.index = series.index.to_period("M").to_timestamp("M")
    series = series.groupby(level=0).last()
    return series


def load_target_level(cfg: Dict[str, Any], paths: Dict[str, Path]) -> pd.Series:
    scaling_cfg = cfg.get("scaling", {})
    use_main = bool(scaling_cfg.get("use_main_config", True))

    if use_main:
        main_cfg = load_config(paths["main_config_path"])
        target_series = scaling_cfg.get("target_series") or main_cfg.get("target", {}).get("series")
        series_meta = main_cfg.get("series", {}).get(target_series, {})
        raw_dir = main_cfg["paths"]["raw_dir"]
        file_path = raw_dir / series_meta.get("file", "")
    else:
        file_path = paths["raw_dir"] / str(scaling_cfg.get("target_file", ""))

    if not file_path.exists():
        return pd.Series(dtype=float)

    df = pd.read_csv(file_path)
    date_col = scaling_cfg.get("date_col", "date")
    value_col = scaling_cfg.get("value_col", "value")
    if date_col not in df.columns or value_col not in df.columns:
        return pd.Series(dtype=float)

    dayfirst = False
    date_format = scaling_cfg.get("date_format")
    if use_main:
        dayfirst = bool(series_meta.get("dayfirst", False))
        date_format = series_meta.get("date_format", date_format)

    df = df[[date_col, value_col]].copy()
    df[date_col] = _parse_target_dates(df, date_col, dayfirst, date_format)
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col)
    series = pd.Series(df[value_col].values, index=df[date_col])
    series.index = series.index.to_period("M").to_timestamp("M")
    series = series.groupby(level=0).last()
    return series


def quarterly_annualized_from_monthly(mom_percent: pd.Series) -> pd.Series:
    if mom_percent.empty:
        return mom_percent
    m = mom_percent / 100.0
    qoq = (1.0 + m).rolling(3).apply(np.prod, raw=True) - 1.0
    qoq_saar = (1.0 + qoq) ** 4 - 1.0
    return 100.0 * qoq_saar


def quarterly_annualized_from_level(level: pd.Series, periods: int) -> pd.Series:
    if level.empty:
        return level
    qoq = level / level.shift(periods) - 1.0
    qoq_saar = (1.0 + qoq) ** 4 - 1.0
    return 100.0 * qoq_saar


def align_target_to_weekly(
    target_mom: pd.Series,
    weekly_index: pd.DatetimeIndex,
    align_method: str,
) -> pd.Series:
    if target_mom.empty:
        return pd.Series(index=weekly_index, dtype=float)
    if align_method == "interpolate":
        weekly = target_mom.reindex(weekly_index).interpolate(method="time")
    else:
        weekly = target_mom.reindex(weekly_index, method="ffill")
    return weekly


def quarterly_annualized_from_weekly(
    weekly_mom_percent: pd.Series, window: int
) -> pd.Series:
    if weekly_mom_percent.empty:
        return weekly_mom_percent
    m = weekly_mom_percent / 100.0
    m_roll = m.rolling(window=window, min_periods=window).mean()
    qoq = (1.0 + m_roll) ** 3 - 1.0
    qoq_saar = (1.0 + qoq) ** 4 - 1.0
    return 100.0 * qoq_saar


def quarterly_panel_from_weekly(panel: pd.DataFrame, window: int) -> pd.DataFrame:
    if panel.empty:
        return panel
    out = pd.DataFrame(index=panel.index)
    for col in panel.columns:
        out[col] = quarterly_annualized_from_weekly(panel[col], window)
    return out


def build_quarterly_panel(
    cfg: Dict[str, Any], paths: Dict[str, Path], logger, as_of: Optional[str]
) -> pd.DataFrame:
    # Legacy - maintained for compatibility
    return build_weekly_panel(cfg, paths, logger, as_of)


def build_weekly_panel(
    cfg: Dict[str, Any],
    paths: Dict[str, Path],
    logger,
    as_of: Optional[str],
    mode: Optional[str] = None,
    csv_fallback_series: Optional[List[str]] = None,
    on_missing_vintage: Optional[str] = None,
    return_provenance: bool = False,
) -> Any:
    series_cfg = cfg.get("series", {})
    weekly_cfg = cfg.get("weekly", {})
    weekly_rule = infer_week_rule(str(weekly_cfg.get("week_ending", "SUN")))
    weekly_agg = str(weekly_cfg.get("weekly_agg", "mean")).lower()
    monthly_agg = str(weekly_cfg.get("monthly_agg", "mean")).lower()
    monthly_obs = str(weekly_cfg.get("monthly_observation", "release_week")).lower()
    monthly_mom_method = str(weekly_cfg.get("monthly_mom_method", "log")).lower()
    mom_method = str(weekly_cfg.get("mom_method", "interpolate")).lower()
    interpolation = str(weekly_cfg.get("interpolation", "time"))
    panel_start = weekly_cfg.get("panel_start")
    enabled_lags, release_lags = resolve_release_lags(cfg, series_cfg)
    as_of_ts = pd.Timestamp(as_of) if as_of else None
    realtime_cfg = cfg.get("realtime", {}) or {}
    resolved_mode = str(mode or realtime_cfg.get("default_mode", "pseudo_realtime")).lower()
    if resolved_mode not in REALTIME_MODES:
        raise ValueError(f"Unknown realtime mode: {resolved_mode}")
    fallback_list = csv_fallback_series if csv_fallback_series is not None else realtime_cfg.get(
        "csv_fallback_series", []
    )
    fallback_list = [str(name) for name in (fallback_list or [])]
    missing_vintage_policy = str(
        on_missing_vintage or realtime_cfg.get("on_missing_vintage", "raise")
    ).lower()

    # Init VintageDB and Loader
    db = VintageDB(paths["db_path"])
    loader = VintageDataLoader(
        raw_dir=paths["raw_dir"],
        vintage_db=db,
        logger=logger,
        mode=resolved_mode,
        csv_fallback_series=fallback_list,
        on_missing_vintage=missing_vintage_policy,
    )

    series_levels: Dict[str, pd.Series] = {}
    provenance_rows: List[Dict[str, Any]] = []
    for name, meta in series_cfg.items():
        if not meta.get("use", True) or not meta.get("use_weekly", True):
            continue

        # LOAD using VintageDataLoader (handles both vintages and CSVs with as_of logic)
        series = loader.load_series(name, meta, as_of=as_of_ts)

        if series.empty:
            logger.warning("Weekly index: missing series %s (as of %s)", name, as_of)
            continue

        logger.info("Loaded series %s: %d obs (as of %s)", name, len(series), as_of)
        series_levels[name] = series
        prov = loader.provenance.get(
            name,
            {
                "series_name": name,
                "source": "",
                "vintage_date_used": "",
                "as_of_applied": as_of_ts is not None,
                "lag_days": None,
                "cutoff_date": "",
                "max_date_used": "",
                "n_obs_used": 0,
            },
        )
        provenance_rows.append(prov)

    if not series_levels:
        empty = pd.DataFrame()
        if return_provenance:
            return empty, pd.DataFrame(provenance_rows), {
                "mode": resolved_mode,
                "n_csv_fallback_series": 0,
                "fallback_series_list": [],
                "as_of": as_of_ts.date().isoformat() if as_of_ts is not None else None,
            }
        return empty

    start = min(s.index.min() for s in series_levels.values())
    end = max(s.index.max() for s in series_levels.values())
    if as_of_ts is not None:
        end = min(end, as_of_ts)
    weekly_index = pd.date_range(start=start, end=end, freq=weekly_rule)

    panel = pd.DataFrame(index=weekly_index)
    for name, series in series_levels.items():
        meta = series_cfg[name]
        freq = str(meta.get("frequency", "weekly"))
        transform = str(meta.get("transform", "")).lower()
        level_center = meta.get("level_center")
        series_obs = str(meta.get("monthly_observation", monthly_obs)).lower()

        lag_days = release_lags.get(name, 0) if enabled_lags else 0
        if enabled_lags and as_of_ts is not None:
            series = apply_release_lag(series, lag_days, as_of_ts)
            cutoff_date = as_of_ts - pd.Timedelta(days=lag_days)
        else:
            cutoff_date = None

        if freq in ["monthly", "m"]:
            monthly = to_monthly(series, freq, monthly_agg)
            method = transform or monthly_mom_method
            
            if method == "qar":
                pmi_mode = str(cfg.get("weekly_qar", {}).get("pmi_mode", "change_3m")).lower()
                is_pmi = name in {"PMI_NEW_ORDERS", "PMI_FLASH_NEW_ORDERS", "PMI_OUTPUT", "DE_PMI_NEW_ORDERS", "ESI"}
                
                if is_pmi:
                    if pmi_mode == "none":
                        mom = pd.Series(dtype=float)
                    elif pmi_mode == "level":
                        center = 50.0 if "PMI" in name else 100.0
                        mom = monthly - center
                    elif pmi_mode == "change_1m":
                        mom = monthly.diff(1)
                    else:  # change_3m
                        mom = monthly.diff(3)
                else:
                    g3m = monthly / monthly.shift(3) - 1.0
                    mom = ((1.0 + g3m) ** 4 - 1.0) * 100.0
            else:
                mom = monthly_mom(monthly, method, level_center)

            mom = place_monthly_observations(mom, weekly_index, series_obs, lag_days, as_of_ts)
        else:
            series = apply_rolling(series, meta)

            if transform == "qar":
                if weekly_agg == "sum":
                    weekly_level = series.resample(weekly_rule).sum()
                else:
                    weekly_level = series.resample(weekly_rule).mean()
                weekly_level = weekly_level.reindex(weekly_index)
                
                qar_type = str(meta.get("qar_type", "")).lower()
                is_diffusion = qar_type == "diffusion" or name in {"PMI_NEW_ORDERS", "DE_PMI_NEW_ORDERS", "PMI_FLASH_NEW_ORDERS", "PMI_OUTPUT"}
                
                if is_diffusion:
                    mom = weekly_level.rolling(window=13, min_periods=6).mean()
                    if "PMI" in name:
                        mom = mom - 50.0
                else:
                    # 13-week log change, annualized (* 4.0)
                    mom = weekly_log_change(weekly_level, 13) * 4.0
            elif transform in ["level", "level_centered"]:
                weekly_level = to_weekly_level(
                    series, freq, weekly_rule, weekly_index, weekly_agg, monthly_agg
                )
                mom = weekly_level
                if transform == "level_centered":
                    center = float(level_center) if level_center is not None else 0.0
                    mom = mom - center
            else:
                if mom_method == "interpolate":
                    mom = weekly_mom_interpolate(
                        series, freq, weekly_index, monthly_agg, interpolation
                    )
                elif mom_method == "step":
                    mom = weekly_mom_step(series, freq, weekly_index, monthly_agg)
                elif mom_method in ["approx", "approx_log"]:
                    weekly_level = to_weekly_level(
                        series, freq, weekly_rule, weekly_index, weekly_agg, monthly_agg
                    )
                    mom = weekly_mom_log_approx(weekly_level, weekly_index)
                elif mom_method == "approx_pct":
                    mom = weekly_mom_approx(
                        series, freq, weekly_rule, weekly_index, weekly_agg, monthly_agg
                    )
                else:
                    raise ValueError(f"Unknown mom_method: {mom_method}")

        panel[name] = mom

        for prov in provenance_rows:
            if prov.get("series_name") != name:
                continue
            prov["lag_days"] = int(lag_days) if (enabled_lags and as_of_ts is not None) else prov.get("lag_days")
            prov["cutoff_date"] = (
                cutoff_date.date().isoformat() if cutoff_date is not None else prov.get("cutoff_date", "")
            )
            if series.empty:
                prov["max_date_used"] = ""
                prov["n_obs_used"] = 0
            else:
                max_date = pd.Timestamp(series.index.max())
                prov["max_date_used"] = max_date.date().isoformat()
                prov["n_obs_used"] = int(series.notna().sum())
                if cutoff_date is not None and max_date > cutoff_date:
                    raise ValueError(
                        f"{name}: max_date_used {max_date.date().isoformat()} exceeds cutoff_date "
                        f"{cutoff_date.date().isoformat()} (lag_days={lag_days})"
                    )
            break

    panel = panel.dropna(how="all")
    if panel_start:
        panel = panel.loc[panel.index >= pd.Timestamp(panel_start)]

    if as_of_ts is not None and not panel.empty:
        as_of_week_end = pd.date_range(end=as_of_ts, periods=1, freq=weekly_rule)[0]
        max_panel_date = panel.index.max()
        if max_panel_date > as_of_week_end:
            raise ValueError(
                f"panel.index.max() {max_panel_date.date().isoformat()} exceeds as_of_week_end "
                f"{as_of_week_end.date().isoformat()}"
            )

    if return_provenance:
        prov_df = pd.DataFrame(provenance_rows).sort_values("series_name")
        fallback_series = prov_df.loc[
            prov_df["source"] == "csv_fallback", "series_name"
        ].tolist() if not prov_df.empty else []
        run_meta = {
            "mode": resolved_mode,
            "n_csv_fallback_series": int(len(fallback_series)),
            "fallback_series_list": fallback_series,
            "as_of": as_of_ts.date().isoformat() if as_of_ts is not None else None,
        }
        return panel, prov_df, run_meta

    return panel


def apply_fixed_loadings(
    standardized_panel: pd.DataFrame,
    loadings: pd.Series,
) -> pd.Series:
    """
    Project standardized panel onto fixed loadings to get factor values.
    
    This is the key function for institutional-grade backtesting:
    - Uses pre-estimated loadings (not re-estimated each week)
    - Handles missing data by using available series only
    - Produces comparable factor values across time
    
    The factor at time t is computed as:
        f_t = sum_i(loading_i * x_i,t)
    
    where the sums are only over series with non-missing values at time t.
    
    Args:
        standardized_panel: Standardized data panel (T x N)
        loadings: Pre-estimated factor loadings (N,)
        
    Returns:
        Factor series (T,)
    """
    # Align loadings with panel columns
    common_cols = standardized_panel.columns.intersection(loadings.index)
    if len(common_cols) == 0:
        return pd.Series(np.nan, index=standardized_panel.index)
    
    panel = standardized_panel[common_cols]
    loads = loadings[common_cols]
    
    # For each time point, compute weighted sum
    # f_t = X_t @ L where X_t and L only include non-missing values
    factor_values = []
    
    for t in panel.index:
        row = panel.loc[t]
        valid = row.notna()
        
        if valid.sum() == 0:
            factor_values.append(np.nan)
            continue
        
        x = row[valid].values
        l = loads[valid].values
        factor_values.append(float(np.dot(x, l)))
    
    return pd.Series(factor_values, index=standardized_panel.index)


# =============================================================================
# EXPANDING-WINDOW FUNCTIONS FOR TRUE REAL-TIME ESTIMATION
# =============================================================================

def standardize_panel_expanding(
    panel: pd.DataFrame,
    min_periods: int = 52,
) -> pd.DataFrame:
    """
    Standardize panel using expanding window - no future data used.
    
    At each time t, computes z-scores using only data from the start up to t:
        z_t = (x_t - mean(x_1:t)) / std(x_1:t)
    
    This is the correct approach for true real-time nowcasting where you cannot
    use full-sample means and standard deviations.
    
    Args:
        panel: Weekly indicator panel (T x N)
        min_periods: Minimum observations before computing statistics.
                     Earlier values will be NaN.
    
    Returns:
        Standardized panel with same shape as input.
    """
    if panel.empty:
        return panel.copy()
    
    # Expanding window statistics
    expanding_mean = panel.expanding(min_periods=min_periods).mean()
    expanding_std = panel.expanding(min_periods=min_periods).std()
    
    # Avoid division by zero
    expanding_std = expanding_std.replace(0, np.nan)
    
    standardized = (panel - expanding_mean) / expanding_std
    return standardized


def estimate_loadings_expanding(
    panel: pd.DataFrame,
    as_of: pd.Timestamp,
    n_factors: int = 1,
    max_iter: int = 100,
    tol: float = 1e-4,
    min_periods: int = 52,
    covid_start: Optional[pd.Timestamp] = None,
    covid_end: Optional[pd.Timestamp] = None,
) -> Tuple[pd.Series, float]:
    """
    Estimate factor loadings using only data available up to as_of date.
    
    This is the correct approach for true real-time backtesting: at each
    backtest date, we only use data that would have been available at that time.
    
    Args:
        panel: Weekly indicator panel (already standardized with expanding window)
        as_of: Cutoff date - only data up to and including this date is used
        n_factors: Number of factors to extract (default 1)
        max_iter: Maximum iterations for PCA-EM
        tol: Convergence tolerance for PCA-EM
        min_periods: Minimum observations required
        covid_start: Optional start of COVID exclusion period
        covid_end: Optional end of COVID exclusion period
    
    Returns:
        Tuple of (loadings Series, variance explained float)
    """
    # Filter to data available at as_of
    available = panel.loc[panel.index <= as_of].copy()
    
    if len(available) < min_periods:
        return pd.Series(dtype=float), 0.0
    
    # Optionally exclude COVID period from loading estimation
    if covid_start is not None and covid_end is not None:
        covid_mask = (available.index >= covid_start) & (available.index <= covid_end)
        available = available[~covid_mask]
    
    if available.empty or len(available) < min_periods:
        return pd.Series(dtype=float), 0.0
    
    # Drop columns that are all NaN in the available period
    available = available.dropna(axis=1, how="all")
    
    if available.empty or available.shape[1] < 2:
        return pd.Series(dtype=float), 0.0
    
    try:
        # Use PCA-EM for robust factor extraction with missing data
        factor, loadings, var_explained = pca_em(
            available, n_factors=n_factors, max_iter=max_iter, tol=tol
        )
        return loadings, var_explained
    except Exception:
        return pd.Series(dtype=float), 0.0


def scale_factor_expanding(
    factor: pd.Series,
    target_monthly: pd.Series,
    as_of: pd.Timestamp,
    min_obs: int = 24,
    method: str = "moment_match",
    covid_start: Optional[pd.Timestamp] = None,
    covid_end: Optional[pd.Timestamp] = None,
) -> Tuple[float, float]:
    """
    Estimate scaling parameters (alpha, beta) using only data up to as_of.
    
    Converts factor to target units: scaled = alpha + beta * factor
    
    Args:
        factor: Weekly factor series
        target_monthly: Monthly target series (MoM or QAR)
        as_of: Cutoff date - only data up to this date is used
        min_obs: Minimum monthly observations required
        method: "moment_match" (default) or "regression"
        covid_start: Optional start of COVID exclusion period
        covid_end: Optional end of COVID exclusion period
    
    Returns:
        Tuple of (alpha, beta) scaling parameters.
        Returns (0.0, 1.0) if insufficient data.
    """
    # Aggregate factor to monthly
    factor_monthly = factor.resample("ME").mean()
    
    # Filter to data available at as_of
    factor_avail = factor_monthly.loc[factor_monthly.index <= as_of]
    target_avail = target_monthly.loc[target_monthly.index <= as_of]
    
    # Align
    df = pd.concat([factor_avail.rename("f"), target_avail.rename("y")], axis=1).dropna()
    
    # Optionally exclude COVID period
    if covid_start is not None and covid_end is not None:
        covid_mask = (df.index >= covid_start) & (df.index <= covid_end)
        df = df[~covid_mask]
    
    if len(df) < min_obs:
        return 0.0, 1.0
    
    f = df["f"].values
    y = df["y"].values
    
    if method == "regression":
        # OLS: y = alpha + beta * f
        X = np.column_stack([np.ones_like(f), f])
        try:
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            alpha, slope = float(beta[0]), float(beta[1])
        except Exception:
            return 0.0, 1.0
    else:
        # Moment matching: match mean and std
        factor_mean = float(np.mean(f))
        factor_std = float(np.std(f))
        target_mean = float(np.mean(y))
        target_std = float(np.std(y))
        
        if factor_std == 0 or np.isnan(factor_std):
            return 0.0, 1.0
        
        slope = target_std / factor_std
        alpha = target_mean - slope * factor_mean
    
    return alpha, slope


def compute_nowcast_realtime(
    panel: pd.DataFrame,
    target_monthly: pd.Series,
    as_of: pd.Timestamp,
    cfg: Dict[str, Any],
    min_std_periods: int = 52,
    min_loading_periods: int = 52,
    min_scaling_obs: int = 24,
    covid_start: Optional[pd.Timestamp] = None,
    covid_end: Optional[pd.Timestamp] = None,
    scaling_method: str = "moment_match",
) -> Dict[str, Any]:
    """
    Compute a single nowcast using ONLY data available at as_of date.
    
    This is the core function for true real-time estimation. It:
    1. Standardizes panel using expanding window up to as_of
    2. Estimates factor loadings using only data up to as_of
    3. Extracts factor and scales to target using only data up to as_of
    
    Args:
        panel: Raw weekly indicator panel (not standardized)
        target_monthly: Monthly target series (MoM or QAR)
        as_of: The "as of" date - pretend we are at this point in time
        cfg: Configuration dictionary
        min_std_periods: Min periods for expanding standardization
        min_loading_periods: Min periods for loading estimation
        min_scaling_obs: Min monthly observations for scaling estimation
        covid_start: Optional COVID exclusion start
        covid_end: Optional COVID exclusion end
        scaling_method: "moment_match" or "regression"
    
    Returns:
        Dictionary with:
        - nowcast: The nowcast value for as_of date
        - factor: Factor series up to as_of
        - loadings: Estimated loadings
        - alpha, beta: Scaling parameters
        - n_obs_train: Number of observations used for training
    """
    # Filter panel to data available at as_of
    panel_avail = panel.loc[panel.index <= as_of].copy()
    
    if panel_avail.empty:
        return {"nowcast": np.nan, "factor": pd.Series(dtype=float)}
    
    # 1. Standardize using expanding window
    standardized = standardize_panel_expanding(panel_avail, min_periods=min_std_periods)
    standardized = standardized.dropna(how="all")
    
    # Apply weights and idiosyncratic variance if configured
    standardized = apply_weights(standardized, cfg)
    standardized = apply_idiosyncratic_variance(standardized, cfg)
    
    if standardized.empty:
        return {"nowcast": np.nan, "factor": pd.Series(dtype=float)}
    
    # 2. Estimate loadings using data up to as_of
    loadings, var_explained = estimate_loadings_expanding(
        standardized,
        as_of=as_of,
        min_periods=min_loading_periods,
        covid_start=covid_start,
        covid_end=covid_end,
    )
    
    if loadings.empty:
        return {"nowcast": np.nan, "factor": pd.Series(dtype=float)}
    
    # 3. Extract factor using estimated loadings
    factor = apply_fixed_loadings(standardized, loadings)
    factor = factor.dropna()
    
    if factor.empty:
        return {"nowcast": np.nan, "factor": pd.Series(dtype=float)}
    
    # 4. Scale factor to target units using data up to as_of
    alpha, beta = scale_factor_expanding(
        factor,
        target_monthly,
        as_of=as_of,
        min_obs=min_scaling_obs,
        method=scaling_method,
        covid_start=covid_start,
        covid_end=covid_end,
    )
    
    # 5. Compute scaled nowcast
    scaled_factor = alpha + beta * factor
    
    # Get the latest value as the nowcast
    nowcast = float(scaled_factor.iloc[-1]) if not scaled_factor.empty else np.nan
    
    return {
        "nowcast": nowcast,
        "factor": scaled_factor,
        "loadings": loadings,
        "alpha": alpha,
        "beta": beta,
        "var_explained": var_explained,
        "n_obs_train": len(panel_avail),
        "as_of": as_of,
    }


def estimate_full_sample_params(
    cfg_path: Path,
    exclude_covid: bool = True,
    covid_start: str = "2020-03-01",
    covid_end: str = "2021-06-30",
    train_end: Optional[str] = None,
) -> FixedModelParams:
    """
    Estimate model parameters on training sample.
    
    This function runs once to establish:
    1. Factor loadings from DFM/PCA on training sample
    2. Standardization parameters (means, stds)
    3. Scaling parameters to convert factor to IP MoM units
    
    These fixed parameters are then used for all backtest evaluations.
    
    INSTITUTIONAL STANDARD: Set train_end to limit estimation to training period
    (e.g., "2017-12-31") for proper out-of-sample evaluation on 2018+ data.
    
    Args:
        cfg_path: Path to config file
        exclude_covid: If True, exclude COVID period from estimation
        covid_start: Start of COVID exclusion period
        covid_end: End of COVID exclusion period
        train_end: Optional end date for training period (YYYY-MM-DD).
                   If provided, only data up to this date is used for estimation.
                   This enables proper out-of-sample evaluation.
        
    Returns:
        FixedModelParams with all pre-estimated parameters
    """
    cfg = load_yaml(cfg_path)
    paths = resolve_paths(cfg, cfg_path)
    logger = get_logger("weekly_index", paths["logs_dir"])
    
    if train_end:
        logger.info("Estimating TRAINING-PERIOD-ONLY parameters (train_end=%s)...", train_end)
    else:
        logger.info("Estimating full-sample parameters for fixed-loadings mode...")
    
    # Build full panel (no as_of restriction)
    panel = build_weekly_panel(cfg, paths, logger, as_of=None)
    
    if panel.empty:
        raise ValueError("Cannot estimate parameters: panel is empty")
    
    # TRAINING PERIOD FILTERING: Limit to training period if specified
    if train_end:
        train_end_ts = pd.Timestamp(train_end)
        panel = panel[panel.index <= train_end_ts]
        logger.info(
            "Training period filter: using data up to %s (%d rows)",
            train_end, len(panel)
        )
    
    # Store raw panel means and stds BEFORE standardization
    panel_means = panel.mean(skipna=True)
    panel_stds = panel.std(skipna=True)
    
    # Standardize
    weekly_cfg = cfg.get("weekly", {})
    zscore_cfg = weekly_cfg.get("zscore", {})
    z_method = str(zscore_cfg.get("method", "full")).lower()
    z_window = int(zscore_cfg.get("window", 104))
    z_min = int(zscore_cfg.get("min_periods", 52))
    
    standardized = standardize_panel(panel, z_method, z_window, z_min)
    standardized = standardized.dropna(how="all")
    standardized = apply_weights(standardized, cfg)
    standardized = apply_idiosyncratic_variance(standardized, cfg)
    
    # Optionally exclude COVID period for estimation
    if exclude_covid:
        covid_mask = (
            (standardized.index >= pd.Timestamp(covid_start)) &
            (standardized.index <= pd.Timestamp(covid_end))
        )
        estimation_panel = standardized[~covid_mask]
        logger.info(
            "COVID exclusion: %d rows excluded (%s to %s)",
            covid_mask.sum(), covid_start, covid_end
        )
    else:
        estimation_panel = standardized
    
    # Extract factor using configured method
    index_cfg = cfg.get("index", {})
    method = str(index_cfg.get("method", "dfm")).lower()
    n_factors = int(index_cfg.get("n_factors", 1))
    em_max_iter = int(index_cfg.get("em_max_iter", 100))
    em_tol = float(index_cfg.get("em_tol", 1e-4))
    
    try:
        if method == "dfm":
            try:
                factor, loadings, explained = dfm_factor(estimation_panel, index_cfg, logger)
            except Exception as dfm_err:
                logger.warning(f"DFM failed ({dfm_err}). Falling back to PCA-EM.")
                factor, loadings, explained = pca_em(estimation_panel, n_factors, em_max_iter, em_tol)
        elif method == "pca_complete":
            factor, loadings, explained = pca_complete(estimation_panel)
            factor = factor.reindex(estimation_panel.index)
        else:
            factor, loadings, explained = pca_em(estimation_panel, n_factors, em_max_iter, em_tol)
    except Exception as e:
        logger.error(f"Factor extraction failed: {e}")
        raise
    
    logger.info(
        "Factor extracted: %d loadings, %.1f%% variance explained",
        len(loadings.dropna()), explained * 100
    )
    
    # Now apply loadings to FULL standardized panel (including COVID)
    # to get factor values for scaling estimation
    full_factor_raw = apply_fixed_loadings(standardized, loadings)
    estimation_factor_raw = apply_fixed_loadings(estimation_panel, loadings)
    
    # Load target for scaling
    target_monthly = load_target_mom(cfg, paths)
    db = VintageDB(paths["db_path"])
    target_series_name = cfg.get("scaling", {}).get("target_series", "EZ_IP")
    target_raw = db.get_vintage(target_series_name, as_of=None)
    if not target_raw.empty:
        target_transform = cfg.get("scaling", {}).get("target_transform", "mom_pct").lower()
        monthly = to_monthly(target_raw, "monthly", "mean")
        if target_transform == "qar":
            mom = monthly.pct_change(fill_method=None)
            qoq = (1.0 + mom).rolling(3).apply(np.prod, raw=True) - 1.0
            target_mom_db = 100.0 * ((1.0 + qoq) ** 4 - 1.0)
        else:
            target_mom_db = monthly_mom(monthly, target_transform)
    else:
        target_mom_db = target_monthly
    
    # Align factor sign
    sign = factor_sign_monthly(full_factor_raw, target_mom_db)
    full_factor_raw = full_factor_raw * sign
    estimation_factor_raw = estimation_factor_raw * sign

    # Fixed factor moments from training sample (exclude COVID)
    mu_factor = float(estimation_factor_raw.mean())
    sigma_factor = float(estimation_factor_raw.std())
    if sigma_factor == 0 or np.isnan(sigma_factor):
        sigma_factor = 1.0

    # Anchor factor using fixed moments
    full_factor = (full_factor_raw - mu_factor) / sigma_factor
    
    # Compute scaling parameters (excluding COVID)
    factor_monthly = full_factor.resample("ME").mean()
    joined = pd.concat([factor_monthly, target_mom_db], axis=1).dropna()
    
    # Exclude COVID from scaling estimation
    if exclude_covid:
        covid_mask = (
            (joined.index >= pd.Timestamp(covid_start)) &
            (joined.index <= pd.Timestamp(covid_end))
        )
        joined = joined[~covid_mask]
    
    if joined.empty:
        raise ValueError("Cannot compute scaling: no overlapping data")
    
    x = joined.iloc[:, 0].values
    y = joined.iloc[:, 1].values
    
    # OLS regression for scaling
    X = np.column_stack([np.ones_like(x), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    alpha, slope = float(beta[0]), float(beta[1])
    
    logger.info("Scaling parameters: alpha=%.4f, slope=%.4f", alpha, slope)
    
    return FixedModelParams(
        loadings=loadings,
        panel_means=panel_means,
        panel_stds=panel_stds,
        mu_factor=mu_factor,
        sigma_factor=sigma_factor,
        scaling_alpha=alpha,
        scaling_slope=slope,
        variance_explained=explained,
    )


def compute_weekly_index(
    cfg_path: Path,
    as_of: Optional[str] = None,
    fixed_params: Optional[FixedModelParams] = None,
    mode: Optional[str] = None,
) -> WeeklyIndexResult:
    """
    Compute weekly index, optionally using fixed pre-estimated parameters.
    
    Args:
        cfg_path: Path to config file
        as_of: Optional date to constrain data availability (for backtesting)
        fixed_params: If provided, use these pre-estimated parameters instead
                      of re-estimating the model. This is the institutional-grade
                      approach for backtesting.
        mode: Realtime mode ("true_realtime" or "pseudo_realtime") for as_of runs.
                     
    Returns:
        WeeklyIndexResult with factor, scaled index, and metadata
    """
    cfg = load_yaml(cfg_path)
    paths = resolve_paths(cfg, cfg_path)
    logger = get_logger("weekly_index", paths["logs_dir"])

    # 1. Build Weekly Panel (PCA Inputs)
    panel_result = build_weekly_panel(
        cfg, paths, logger, as_of, mode=mode, return_provenance=True
    )
    panel, provenance, run_metadata = panel_result
    if panel.empty:
        logger.warning("Weekly panel is empty - creating dummy panel for structure.")
        panel = pd.DataFrame(index=pd.date_range("2020-01-01", periods=10, freq="W-SUN"))
        return WeeklyIndexResult(
            panel=panel,
            standardized_panel=panel,
            raw_factor=pd.Series(0, index=panel.index),
            scaled_index=pd.Series(0, index=panel.index),
            target_weekly=pd.Series(0, index=panel.index),
            target_monthly=pd.Series(0, index=panel.index),
            loadings=pd.Series(0, index=panel.columns),
            variance_explained=0.0,
            provenance=provenance,
            run_metadata=run_metadata,
        )

    weekly_cfg = cfg.get("weekly", {})
    zscore_cfg = weekly_cfg.get("zscore", {})
    z_method = str(zscore_cfg.get("method", "full")).lower()
    z_window = int(zscore_cfg.get("window", 104))
    z_min = int(zscore_cfg.get("min_periods", 52))

    standardized = standardize_panel(panel, z_method, z_window, z_min)
    standardized = standardized.dropna(how="all")
    if standardized.empty:
        logger.warning("Weekly panel has no standardized observations.")
        standardized = pd.DataFrame(index=panel.index)
        
    standardized = apply_weights(standardized, cfg)
    standardized = apply_idiosyncratic_variance(standardized, cfg)

    # 2. Extract Weekly Factor
    # If fixed_params provided, use pre-estimated loadings (institutional-grade mode)
    # Otherwise, estimate fresh (original behavior)
    
    if fixed_params is not None:
        # FIXED-LOADINGS MODE: Apply pre-estimated loadings
        logger.info("Using fixed-loadings mode with pre-estimated parameters")
        
        factor_raw = apply_fixed_loadings(standardized, fixed_params.loadings)
        loadings = fixed_params.loadings
        explained = fixed_params.variance_explained
        
        # Count how many series contributed to this factor estimate
        n_available = standardized.notna().sum(axis=1)
        logger.debug(
            "Fixed-loadings: %d-%d series available per week",
            int(n_available.min()), int(n_available.max())
        )
    else:
        # ESTIMATION MODE: Estimate factor model fresh (original behavior)
        index_cfg = cfg.get("index", {})
        method = str(index_cfg.get("method", "dfm")).lower()
        n_factors = int(index_cfg.get("n_factors", 1))
        em_max_iter = int(index_cfg.get("em_max_iter", 100))
        em_tol = float(index_cfg.get("em_tol", 1e-4))

        try:
            if method == "dfm":
                try:
                    factor, loadings, explained = dfm_factor(standardized, index_cfg, logger)
                except Exception as dfm_err:
                    logger.warning(f"DFM failed ({dfm_err}). Falling back to PCA-EM.")
                    factor, loadings, explained = pca_em(standardized, n_factors, em_max_iter, em_tol)
            elif method == "pca_complete":
                factor, loadings, explained = pca_complete(standardized)
                factor = factor.reindex(standardized.index)
            else:
                factor, loadings, explained = pca_em(standardized, n_factors, em_max_iter, em_tol)
            
            factor = (factor - factor.mean()) / factor.std()
        except Exception as e:
            logger.warning(f"Factor extraction failed ({e}), using dummy factor.")
            factor = pd.Series(0, index=standardized.index)
            loadings = pd.Series(0, index=standardized.columns)
            explained = 0.0

    # 3. Load Target and Scale Factor (Visual Index)
    target_monthly = load_target_mom(cfg, paths)
    
    # Attempt to load target from DB if available
    db = VintageDB(paths["db_path"])
    target_series_name = cfg.get("scaling", {}).get("target_series", "EZ_IP")
    target_raw = db.get_vintage(target_series_name, as_of=as_of)
    if not target_raw.empty:
        target_mom_db = monthly_mom(to_monthly(target_raw, "monthly", "mean"), "mom_pct")
    else:
        target_mom_db = target_monthly

    # Scale the factor to match target moments (The "Weekly Index")
    if fixed_params is not None:
        # FIXED-LOADINGS MODE: Use pre-computed scaling parameters
        # This ensures consistent scaling across all backtest dates
        sign = factor_sign_monthly(factor_raw, target_mom_db)
        factor_raw = factor_raw * sign

        mu_factor = fixed_params.mu_factor * sign
        sigma_factor = fixed_params.sigma_factor
        if sigma_factor and not np.isnan(sigma_factor):
            factor = (factor_raw - mu_factor) / sigma_factor
        else:
            factor = factor_raw.copy()

        # Optional coverage penalty and inertia filter (with innovation-gain guard)
        controls_cfg = cfg.get("weekly", {}).get("factor_controls", {}) or {}
        coverage_method = str(controls_cfg.get("coverage_penalty", "none")).lower()
        inertia_rho = controls_cfg.get("inertia_rho")
        guard_cfg = controls_cfg.get("safety_guard", {}) or {}
        guard_method = str(guard_cfg.get("method", "none")).lower()
        guard_tau = guard_cfg.get("tau", guard_cfg.get("threshold", 0.05))

        share_var = None
        if coverage_method not in ["none", ""] or guard_method not in ["none", ""]:
            common_cols = standardized.columns.intersection(loadings.index)
            if len(common_cols) > 0:
                load_sq = (loadings[common_cols] ** 2)
                denom = standardized[common_cols].notna().mul(load_sq, axis=1).sum(axis=1)
                total = float(load_sq.sum())
                share_var = denom / total if total > 0 else pd.Series(np.nan, index=standardized.index)

        factor_obs = factor
        if coverage_method not in ["none", ""] and share_var is not None:
            if coverage_method in ["sqrt", "square_root"]:
                factor_obs = factor_obs * np.sqrt(share_var)
            elif coverage_method in ["linear", "x"]:
                factor_obs = factor_obs * share_var

        if inertia_rho is not None:
            try:
                rho = float(inertia_rho)
            except (TypeError, ValueError):
                rho = None
            if rho is not None and 0.0 <= rho <= 1.0:
                base_gain = 1.0 - rho
                guard_enabled = guard_method in ["innovation_gain", "coverage_gain", "coverage_sqrt"]
                if guard_enabled:
                    try:
                        tau = float(guard_tau)
                    except (TypeError, ValueError):
                        tau = 0.05
                    if tau <= 0:
                        tau = 0.05
                    if share_var is not None:
                        ratio = (share_var / tau).clip(lower=0.0)
                        gain_scale = np.sqrt(ratio).clip(upper=1.0)
                    else:
                        gain_scale = pd.Series(1.0, index=factor_obs.index)
                else:
                    gain_scale = pd.Series(1.0, index=factor_obs.index)
                gain_scale = gain_scale.reindex(factor_obs.index).fillna(1.0)

                values = []
                prev = None
                for idx, val in enumerate(factor_obs.values):
                    if np.isnan(val):
                        values.append(np.nan)
                        continue
                    if prev is None or np.isnan(prev):
                        prev = float(val)
                    else:
                        g_val = float(gain_scale.iloc[idx]) if idx < len(gain_scale) else 1.0
                        gain = base_gain * g_val
                        prev = prev + gain * (float(val) - prev)
                    values.append(prev)
                factor = pd.Series(values, index=factor_obs.index)
            else:
                factor = factor_obs
        else:
            factor = factor_obs

        scaled_index = fixed_params.scaling_alpha + fixed_params.scaling_slope * factor
        logger.debug(
            "Applied fixed scaling: alpha=%.4f, slope=%.4f",
            fixed_params.scaling_alpha, fixed_params.scaling_slope
        )
    else:
        # ESTIMATION MODE: Compute scaling from current data
        factor = align_factor_sign_monthly(factor, target_mom_db)
        scaling_cfg = cfg.get("scaling", {})
        scaled_index = scale_factor_monthly(
            factor,
            target_mom_db,
            scaling_cfg.get("sample_start"),
            scaling_cfg.get("sample_end"),
            str(scaling_cfg.get("factor_monthly_agg", "mean")).lower(),
            str(scaling_cfg.get("method", "regression")).lower(),
        )

    # 4. MIDAS Forecasting (Official Nowcast Point)
    midas_panel = pd.DataFrame({"WeeklyFactor": factor}, index=factor.index)
    midas_input = midas_panel.join(target_monthly.rename("TargetMoM"), how='outer')
    midas_input["WeeklyFactor"] = midas_input["WeeklyFactor"].ffill()
    
    if not target_mom_db.empty:
        # Use update or direct assignment to ensure we use DB data where available
        # midas_input has TargetMoM from CSV (target_monthly)
        # target_mom_db is from DB.
        # We need to make sure we use the DB one.
        # target_mom_db might have a different index (e.g. if DB has more history or recent)
        # Safest is to combine_first or update.
        if "TargetMoM" in midas_input.columns:
             midas_input["TargetMoM"].update(target_mom_db)
        else:
             midas_input = midas_input.join(target_mom_db.rename("TargetMoM"), how='outer')

    midas_input = midas_input.sort_index()
    
    midas_lags = int(cfg.get("midas", {}).get("lags", 12))
    midas_ar = int(cfg.get("midas", {}).get("ar_lags", 1))
    
    midas_model = MIDASModel(
        target="TargetMoM",
        high_freq_series=["WeeklyFactor"],
        lags=midas_lags,
        ar_lags=midas_ar,
        bootstrap_samples=1000 
    )
    
    forecast = None
    try:
        midas_model.fit(midas_input)
        latest_date = factor.index.max()
        target_month_date = latest_date + pd.offsets.MonthEnd(0)
        forecast = midas_model.predict(midas_input, target_month_date)
        # Add target_month to forecast details for backtest RMSE calculation
        if forecast is not None:
            forecast["target_month"] = target_month_date.strftime("%Y-%m-%d")
    except Exception as e:
        logger.warning(f"MIDAS failed: {e}")

    # Derive Quarterly from Scaled Index (smoothed weekly variation)
    quarterly_forecast = quarterly_annualized_from_weekly(scaled_index, 13)

    align_method = str(cfg.get("scaling", {}).get("align_method", "step")).lower()
    target_weekly = align_target_to_weekly(target_mom_db, standardized.index, align_method)

    contributions = None
    if cfg.get("output", {}).get("include_contributions", False):
        contributions = standardized.mul(loadings, axis=1)

    news_decomp = {}
    
    return WeeklyIndexResult(
        panel=panel,
        standardized_panel=standardized,
        raw_factor=factor,
        scaled_index=scaled_index, # Restored to be the weekly-varying index
        target_weekly=target_weekly,
        target_monthly=target_mom_db,
        loadings=loadings,
        variance_explained=explained,
        contributions=contributions,
        forecast_details=forecast,
        quarterly_forecast=quarterly_forecast,
        news_decomposition=news_decomp,
        provenance=provenance,
        run_metadata=run_metadata,
    )


def compute_quarterly_index(cfg_path: Path, as_of: Optional[str] = None) -> WeeklyIndexResult:
    return compute_weekly_index(cfg_path, as_of)


def save_weekly_outputs(
    result: WeeklyIndexResult, cfg: Dict[str, Any], paths: Dict[str, Path]
) -> Tuple[Path, Optional[Path]]:
    output_cfg = cfg.get("output", {})
    index_path = Path(str(output_cfg.get("index_path", "output/weekly_industrial_index.csv")))
    if not index_path.is_absolute():
        index_path = (paths["root_dir"] / index_path).resolve()
    ensure_dir(index_path.parent)

    # Calculate data coverage (% of series available each week)
    n_total_series = result.panel.shape[1]
    data_coverage = result.panel.notna().sum(axis=1) / n_total_series
    
    output = pd.DataFrame(
        {
            "date": result.raw_factor.index,
            "raw_factor": result.raw_factor.values,
            "scaled_mom_implied": result.scaled_index.values,
            "data_coverage": data_coverage.reindex(result.raw_factor.index).values,
            "n_series_available": result.panel.notna().sum(axis=1).reindex(result.raw_factor.index).values,
        }
    )
    output.to_csv(index_path, index=False)

    contrib_path = None
    if result.contributions is not None:
        contrib_path = index_path.parent / "weekly_index_contributions.csv"
        contrib = result.contributions.copy()
        contrib.insert(0, "date", contrib.index)
        contrib.to_csv(contrib_path, index=False)

    return index_path, contrib_path


def save_weekly_provenance(
    provenance: pd.DataFrame, cfg: Dict[str, Any], paths: Dict[str, Path]
) -> Optional[Path]:
    if provenance is None or provenance.empty:
        return None
    output_cfg = cfg.get("output", {})
    prov_path = Path(str(output_cfg.get("provenance_path", "output/weekly_provenance.csv")))
    if not prov_path.is_absolute():
        prov_path = (paths["root_dir"] / prov_path).resolve()
    ensure_dir(prov_path.parent)
    cols = [
        "series_name",
        "source",
        "vintage_date_used",
        "as_of_applied",
        "lag_days",
        "cutoff_date",
        "max_date_used",
        "n_obs_used",
    ]
    out = provenance.copy()
    for col in cols:
        if col not in out.columns:
            out[col] = ""
    out = out[cols]
    out.to_csv(prov_path, index=False)
    return prov_path


def save_weekly_panel(panel: pd.DataFrame, cfg: Dict[str, Any], paths: Dict[str, Path]) -> Path:
    weekly_cfg = cfg.get("weekly", {})
    panel_path = Path(str(weekly_cfg.get("panel_path", "data/weekly/weekly_panel.csv")))
    if not panel_path.is_absolute():
        panel_path = (paths["root_dir"] / panel_path).resolve()
    ensure_dir(panel_path.parent)
    panel_out = panel.copy()
    panel_out.insert(0, "date", panel_out.index)
    panel_out.to_csv(panel_path, index=False)
    return panel_path


def plot_index_vs_ip(
    result: WeeklyIndexResult,
    cfg: Dict[str, Any],
    paths: Dict[str, Path],
) -> Path:
    import matplotlib.pyplot as plt

    output_cfg = cfg.get("output", {})
    plot_path = Path(str(output_cfg.get("plot_path", "output/weekly_index_vs_ip.png")))
    if not plot_path.is_absolute():
        plot_path = (paths["root_dir"] / plot_path).resolve()
    ensure_dir(plot_path.parent)

    plt.style.use("seaborn-v0_8")
    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(11, 6.2),
        sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.0]},
    )
    ax1, ax2 = axes

    ax1.plot(
        result.scaled_index.index,
        result.scaled_index.values,
        label="Latent momentum index (weekly)",
        color="#1f77b4",
        linewidth=1.8,
    )
    ax1.axhline(0, color="#333333", linewidth=0.8, alpha=0.6)
    ax1.set_title("Latent Weekly Momentum Index (Scaled to EZ IP MoM Units)")
    ax1.set_ylabel("MoM % (scaled)")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(frameon=False, loc="upper left")

    if not result.target_monthly.empty:
        ax2.bar(
            result.target_monthly.index,
            result.target_monthly.values,
            width=20,
            color="#ff7f0e",
            alpha=0.45,
            label="EZ IP MoM (monthly, realized)",
        )
    ax2.axhline(0, color="#333333", linewidth=0.8, alpha=0.6)
    ax2.set_ylabel("MoM %")
    ax2.set_xlabel("Date")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    return plot_path


def plot_transformed_series(
    panel: pd.DataFrame, cfg: Dict[str, Any], paths: Dict[str, Path]
) -> Optional[Path]:
    output_cfg = cfg.get("output", {})
    if not output_cfg.get("save_diagnostics", False):
        return None

    plot_path = Path(str(output_cfg.get("diagnostics_plot_path", "output/weekly_transformed_series.png")))
    if not plot_path.is_absolute():
        plot_path = (paths["root_dir"] / plot_path).resolve()
    ensure_dir(plot_path.parent)

    import matplotlib.pyplot as plt

    series = panel.dropna(how="all")
    if series.empty:
        return None

    plt.style.use("seaborn-v0_8")
    n = series.shape[1]
    ncols = 2 if n > 1 else 1
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(11, 3.2 * nrows), sharex=True)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])
    axes = axes.flatten()

    for i, col in enumerate(series.columns):
        ax = axes[i]
        ax.plot(series.index, series[col], color="#2c7fb8", linewidth=1.3)
        ax.axhline(0, color="#333333", linewidth=0.8, alpha=0.5)
        ax.set_title(col)
        ax.grid(True, axis="y", alpha=0.3)

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    return plot_path


def latest_reading(series: pd.Series, as_of: Optional[str]) -> Tuple[pd.Timestamp, float]:
    if series.empty:
        return pd.Timestamp.now(), 0.0 
    if as_of:
        series = series.loc[series.index <= pd.Timestamp(as_of)]
    series = series.dropna()
    if series.empty:
        return pd.Timestamp.now(), 0.0 
    date = series.index.max()
    return date, float(series.loc[date])


def factor_sign_monthly(factor_weekly: pd.Series, target_monthly: pd.Series) -> int:
    factor_monthly = factor_weekly.resample("ME").mean()
    joined = pd.concat([factor_monthly, target_monthly], axis=1).dropna()
    if joined.empty:
        return 1
    corr = joined.iloc[:, 0].corr(joined.iloc[:, 1])
    if corr is not None and corr < 0:
        return -1
    return 1


def align_factor_sign_monthly(factor_weekly: pd.Series, target_monthly: pd.Series) -> pd.Series:
    sign = factor_sign_monthly(factor_weekly, target_monthly)
    return factor_weekly * sign


def scale_factor_monthly(
    factor_weekly: pd.Series,
    target_monthly: pd.Series,
    sample_start: Optional[str],
    sample_end: Optional[str],
    monthly_agg: str,
    method: str,
) -> pd.Series:
    if monthly_agg == "sum":
        factor_monthly = factor_weekly.resample("ME").sum()
    else:
        factor_monthly = factor_weekly.resample("ME").mean()

    joined = pd.concat([factor_monthly, target_monthly], axis=1).dropna()
    if sample_start:
        joined = joined.loc[joined.index >= pd.Timestamp(sample_start)]
    if sample_end:
        joined = joined.loc[joined.index <= pd.Timestamp(sample_end)]

    if joined.empty:
        return factor_weekly * np.nan

    x = joined.iloc[:, 0].values
    y = joined.iloc[:, 1].values
    if method == "regression":
        X = np.column_stack([np.ones_like(x), x])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        alpha, slope = float(beta[0]), float(beta[1])
    else:
        factor_mean = float(np.mean(x))
        factor_std = float(np.std(x))
        target_mean = float(np.mean(y))
        target_std = float(np.std(y))
        if factor_std == 0 or np.isnan(factor_std):
            return factor_weekly * np.nan
        slope = target_std / factor_std
        alpha = target_mean - slope * factor_mean

    scaled = alpha + slope * factor_weekly
    return scaled


def run_weekly_index(
    cfg_path: Path, as_of: Optional[str] = None, mode: Optional[str] = None
) -> Dict[str, Any]:
    cfg = load_yaml(cfg_path)
    paths = resolve_paths(cfg, cfg_path)
    logger = get_logger("weekly_index", paths["logs_dir"])
    weekly_cfg = cfg.get("weekly", {}) or {}
    realtime_cfg = cfg.get("realtime", {}) or {}

    if as_of is None:
        as_of = pd.Timestamp.today().normalize().date().isoformat()
    resolved_mode = str(mode or realtime_cfg.get("default_mode", "pseudo_realtime")).lower()
    if resolved_mode not in REALTIME_MODES:
        raise ValueError(f"Unknown realtime mode: {resolved_mode}")

    fixed_params = None
    use_fixed_params = bool(weekly_cfg.get("use_fixed_params", False))
    fixed_params_path = Path(str(weekly_cfg.get("fixed_params_path", "output/fixed_model_params.json")))
    if not fixed_params_path.is_absolute():
        fixed_params_path = (paths["root_dir"] / fixed_params_path).resolve()

    if use_fixed_params:
        if fixed_params_path.exists():
            try:
                fixed_params = load_fixed_params(fixed_params_path)
                logger.info(
                    "Fixed-loadings mode: using %s", fixed_params_path
                )
            except Exception as exc:
                logger.warning(
                    "Re-estimation mode: failed to load fixed params (%s): %s",
                    fixed_params_path,
                    exc,
                )
        else:
            logger.info(
                "Re-estimation mode: fixed params file not found at %s", fixed_params_path
            )
    else:
        logger.info("Re-estimation mode: weekly.use_fixed_params=false")

    logger.info("Realtime mode: %s", resolved_mode)
    result = compute_weekly_index(cfg_path, as_of=as_of, fixed_params=fixed_params, mode=resolved_mode)

    if cfg.get("weekly", {}).get("save_panel", True):
        panel_path = save_weekly_panel(result.panel, cfg, paths)
        logger.info("Weekly panel saved to %s", panel_path)

    index_path, contrib_path = save_weekly_outputs(result, cfg, paths)
    logger.info("Weekly index saved to %s", index_path)
    if contrib_path:
        logger.info("Weekly contributions saved to %s", contrib_path)

    prov_path = save_weekly_provenance(result.provenance, cfg, paths)
    if prov_path:
        logger.info("Weekly provenance saved to %s", prov_path)

    plot_path = plot_index_vs_ip(result, cfg, paths)
    logger.info("Weekly index plot saved to %s", plot_path)
    diag_path = plot_transformed_series(result.panel, cfg, paths)
    if diag_path:
        logger.info("Weekly diagnostics plot saved to %s", diag_path)

    logger.info("Variance explained by first factor: %.2f%%", result.variance_explained * 100.0)

    latest_date, latest_value = latest_reading(result.scaled_index, as_of)
    return {
        "latest_date": latest_date,
        "latest_value": latest_value,
        "index_path": index_path,
        "plot_path": plot_path,
        "variance_explained": result.variance_explained,
        "diagnostics_plot_path": diag_path,
    }
