from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import pydatastream

from src.db import VintageDB


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        line = line.lstrip("\ufeff")
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _normalize_fetch(
    data: Any,
    value_field: Optional[str] = None,
    fields: Optional[list[str]] = None,
) -> pd.Series:
    if isinstance(data, pd.Series):
        df = data.to_frame(name=value_field or (fields[0] if fields else "value"))
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        df = pd.DataFrame(data)

    if isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index()
        date_col = df.columns[0]
    else:
        date_col = None
        for cand in ["date", "Date", "DATE"]:
            if cand in df.columns:
                date_col = cand
                break
        if date_col is None:
            date_col = df.columns[0]

    value_col = None
    if value_field:
        if value_field in df.columns:
            value_col = value_field
        else:
            for col in df.columns:
                if str(col).upper() == str(value_field).upper():
                    value_col = col
                    break

    if value_col is None and fields:
        for field in fields:
            if field in df.columns:
                value_col = field
                break

    if value_col is None:
        for col in df.columns:
            if col != date_col:
                value_col = col
                break

    if value_col is None:
        raise ValueError("Could not determine value column from Datastream response.")

    out = df[[date_col, value_col]].copy()
    out.columns = ["date", "value"]
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    out = out.dropna(subset=["date"]).sort_values("date")
    series = pd.Series(out["value"].values, index=out["date"])
    return series[~series.index.duplicated(keep="last")]


def _read_csv_series(path: Path) -> pd.Series:
    if not path.exists():
        return pd.Series(dtype=float)
    df = pd.read_csv(path)
    if "date" not in df.columns or "value" not in df.columns:
        return pd.Series(dtype=float)
    df = df[["date", "value"]].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")
    s = pd.Series(df["value"].values, index=df["date"])
    return s[~s.index.duplicated(keep="last")]


def _write_csv_series(path: Path, series: pd.Series) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(series.index).strftime("%Y-%m-%d"),
            "value": pd.to_numeric(series.values, errors="coerce"),
        }
    )
    df.to_csv(path, index=False)


def _to_month_end(series: pd.Series) -> pd.Series:
    if series.empty:
        return pd.Series(dtype=float)
    s = series.dropna().sort_index()
    s.index = pd.to_datetime(s.index).to_period("M").to_timestamp("M")
    return s.groupby(level=0).last().sort_index()


def _to_quarterly_period(series: pd.Series) -> pd.Series:
    if series.empty:
        return pd.Series(dtype=float)
    s = series.dropna().sort_index()
    s.index = pd.to_datetime(s.index).to_period("Q")
    return s.groupby(level=0).last().sort_index()


def _to_annual_period(series: pd.Series) -> pd.Series:
    if series.empty:
        return pd.Series(dtype=float)
    s = series.dropna().sort_index()
    s.index = pd.to_datetime(s.index).to_period("Y")
    return s.groupby(level=0).last().sort_index()


def _expand_quarterly_to_monthly(quarterly: pd.Series, monthly_index: pd.DatetimeIndex) -> pd.Series:
    if quarterly.empty:
        return pd.Series(np.nan, index=monthly_index, dtype=float)
    target_q = monthly_index.to_period("Q")
    aligned = quarterly.reindex(target_q, method="ffill")
    return pd.Series(pd.to_numeric(aligned.values, errors="coerce"), index=monthly_index, dtype=float)


def _expand_annual_to_monthly(annual: pd.Series, monthly_index: pd.DatetimeIndex) -> pd.Series:
    if annual.empty:
        return pd.Series(np.nan, index=monthly_index, dtype=float)
    target_y = monthly_index.to_period("Y")
    aligned = annual.reindex(target_y, method="ffill")
    return pd.Series(pd.to_numeric(aligned.values, errors="coerce"), index=monthly_index, dtype=float)


def _load_or_fetch_datastream_series(
    raw_dir: Path,
    spec: Dict[str, Any],
    logger,
    username: str,
    password: str,
) -> pd.Series:
    filename = str(spec.get("filename", "")).strip()
    if not filename:
        raise ValueError("Missing Datastream filename in E3 target config.")

    path = Path(filename)
    if not path.is_absolute():
        path = raw_dir / path

    refresh = bool(spec.get("refresh", False))
    if path.exists() and not refresh:
        existing = _read_csv_series(path)
        if not existing.empty:
            return existing

    code = str(spec.get("code", "")).strip()
    if not code:
        raise ValueError(f"Missing Datastream code for {filename}")

    fields = spec.get("fields")
    if isinstance(fields, str):
        fields = [fields]

    kwargs: Dict[str, Any] = {}
    date_from = spec.get("date_from")
    date_to = spec.get("date_to")
    if date_from:
        kwargs["date_from"] = str(date_from)
    if date_to:
        kwargs["date_to"] = str(date_to)

    dsws = pydatastream.Datastream(username, password)
    if fields:
        data = dsws.fetch(code, fields, **kwargs)
    else:
        data = dsws.fetch(code, **kwargs)

    fetched = _normalize_fetch(data, spec.get("value_field"), fields)
    _write_csv_series(path, fetched)
    logger.info("Saved Datastream %s to %s (%d rows)", code, path, len(fetched))
    return fetched


def _has_cached_datastream_series(raw_dir: Path, spec: Dict[str, Any]) -> bool:
    filename = str((spec or {}).get("filename", "")).strip()
    if not filename:
        return False
    path = Path(filename)
    if not path.is_absolute():
        path = raw_dir / path
    if not path.exists():
        return False
    if bool((spec or {}).get("refresh", False)):
        return False
    return not _read_csv_series(path).empty


def _build_target_from_levels(
    ip_levels: Dict[str, pd.Series],
    weights: pd.DataFrame,
    base_index: float = 100.0,
) -> tuple[pd.Series, pd.Series]:
    month_index = weights.index
    ip_df = pd.DataFrame({k: v.reindex(month_index) for k, v in ip_levels.items()}, index=month_index)
    mom_df = ip_df.pct_change(fill_method=None)

    weighted_mom = (mom_df * weights).sum(axis=1, min_count=len(ip_levels))
    weighted_mom = weighted_mom.replace([np.inf, -np.inf], np.nan)

    e3_index = pd.Series(index=month_index, dtype=float)
    if len(month_index) == 0:
        return e3_index, weighted_mom

    e3_index.iloc[0] = float(base_index)
    for i in range(1, len(month_index)):
        prev = e3_index.iloc[i - 1]
        growth = weighted_mom.iloc[i]
        if pd.isna(prev):
            continue
        if pd.isna(growth):
            e3_index.iloc[i] = prev
        else:
            e3_index.iloc[i] = prev * (1.0 + growth)

    return e3_index, weighted_mom


def _compute_target_transform(level: pd.Series, transform: str) -> pd.Series:
    t = str(transform or "qoq_pct").lower()
    if t in {"qoq_pct", "qq_pct", "qoq"}:
        return (100.0 * (level / level.shift(3) - 1.0)).dropna()
    if t in {"qoq_log", "qq_log"}:
        return (100.0 * (np.log(level) - np.log(level.shift(3)))).dropna()
    if t in {"qar_log_annualized", "qar", "annualized_log"}:
        return (400.0 * (np.log(level) - np.log(level.shift(3)))).dropna()
    raise ValueError(f"Unknown E3 target transform: {transform}")


def build_e3_target(
    cfg: Dict[str, Any],
    paths: Dict[str, Path],
    db: VintageDB,
    logger,
    as_of: Optional[pd.Timestamp] = None,
) -> Dict[str, Any]:
    grs_cfg = cfg.get("grs_nowcast", {}) or {}
    e3_cfg = grs_cfg.get("e3_target", cfg.get("e3_target", {}))
    if not e3_cfg:
        raise ValueError("Missing e3_target configuration.")

    countries_cfg = e3_cfg.get("countries", {})
    if not countries_cfg:
        raise ValueError("Missing e3_target.countries configuration.")

    ds_cfg = e3_cfg.get("datastream", {})
    env_path = Path(ds_cfg.get("env_file", ".env"))
    if not env_path.is_absolute():
        env_path = paths["root_dir"] / env_path
    _load_dotenv(env_path)

    user_env = ds_cfg.get("username_env", "DS_USERNAME")
    pass_env = ds_cfg.get("password_env", "DS_PASSWORD")
    username = os.environ.get(user_env)
    password = os.environ.get(pass_env)
    raw_dir = paths["raw_dir"]
    use_vintage_ip = bool(e3_cfg.get("use_vintage_ip", True))
    if not username or not password:
        missing_cached_files = []
        for _, spec in countries_cfg.items():
            if not (use_vintage_ip and str(spec.get("ip_vintage_series", "")).strip()):
                ip_spec = spec.get("ip_datastream", {})
                if not _has_cached_datastream_series(raw_dir, ip_spec):
                    missing_cached_files.append(str(ip_spec.get("filename", "")))
            va_spec = spec.get("value_added", {})
            if not _has_cached_datastream_series(raw_dir, va_spec):
                missing_cached_files.append(str(va_spec.get("filename", "")))
            gdp_spec = spec.get("nominal_gdp", {})
            if not _has_cached_datastream_series(raw_dir, gdp_spec):
                missing_cached_files.append(str(gdp_spec.get("filename", "")))

        if missing_cached_files:
            missing_list = ", ".join(sorted({m for m in missing_cached_files if m}))
            raise ValueError(
                "Missing Datastream credentials and required cached CSV files are unavailable. "
                f"Set {user_env}/{pass_env} or add cached files: {missing_list}"
            )

        logger.warning(
            "Datastream credentials not found; using cached CSV inputs from %s only.",
            raw_dir,
        )
        username = username or ""
        password = password or ""

    as_of_ts = pd.Timestamp(as_of).normalize() if as_of is not None else None

    ip_levels: Dict[str, pd.Series] = {}
    component_frames: Dict[str, pd.Series] = {}
    weight_debug: Dict[str, Dict[str, pd.Series]] = {}

    for country, spec in countries_cfg.items():
        country_name = str(country).upper()

        ip_series = pd.Series(dtype=float)
        vintage_series = str(spec.get("ip_vintage_series", "")).strip()
        if use_vintage_ip and vintage_series:
            ip_series = db.get_vintage(vintage_series, as_of=as_of_ts if as_of_ts is not None else None)
            if not ip_series.empty:
                logger.info("E3 target: using vintage IP %s for %s (%d rows)", vintage_series, country_name, len(ip_series))

        if ip_series.empty:
            ip_spec = spec.get("ip_datastream", {})
            ip_series = _load_or_fetch_datastream_series(
                raw_dir, ip_spec, logger, username, password
            )
            logger.info("E3 target: using Datastream IP %s for %s", ip_spec.get("code"), country_name)

        va_spec = spec.get("value_added", {})
        gdp_spec = spec.get("nominal_gdp", {})
        va_series = _load_or_fetch_datastream_series(
            raw_dir, va_spec, logger, username, password
        )
        gdp_series = _load_or_fetch_datastream_series(
            raw_dir, gdp_spec, logger, username, password
        )

        if as_of_ts is not None:
            ip_series = ip_series[ip_series.index <= as_of_ts]
            va_series = va_series[va_series.index <= as_of_ts]
            gdp_series = gdp_series[gdp_series.index <= as_of_ts]

        gdp_scale = float(gdp_spec.get("scale", 1.0))
        if gdp_scale != 1.0:
            gdp_series = gdp_series * gdp_scale

        ip_levels[country_name] = _to_month_end(ip_series)
        annual_va = _to_annual_period(va_series)
        quarterly_gdp = _to_quarterly_period(gdp_series)
        weight_debug[country_name] = {
            "annual_va_share": annual_va,
            "quarterly_nominal_gdp": quarterly_gdp,
        }

    if not ip_levels:
        raise ValueError("No IP levels available for E3 target.")

    start = max(series.index.min() for series in ip_levels.values())
    end = min(series.index.max() for series in ip_levels.values())
    if pd.isna(start) or pd.isna(end) or start >= end:
        raise ValueError("Insufficient overlap in E3 IP level series.")

    monthly_index = pd.date_range(
        start=pd.Timestamp(start).to_period("M").to_timestamp("M"),
        end=pd.Timestamp(end).to_period("M").to_timestamp("M"),
        freq="ME",
    )

    for country_name, debug_obj in weight_debug.items():
        va_m = _expand_annual_to_monthly(debug_obj["annual_va_share"], monthly_index)
        gdp_m = _expand_quarterly_to_monthly(debug_obj["quarterly_nominal_gdp"], monthly_index)
        component_frames[country_name] = (va_m / 100.0) * gdp_m

    components = pd.DataFrame(component_frames, index=monthly_index)
    total_component = components.sum(axis=1, min_count=len(component_frames))
    weights = components.div(total_component, axis=0)

    base_index = float(e3_cfg.get("base_index", 100.0))
    e3_index, weighted_mom = _build_target_from_levels(ip_levels, weights, base_index=base_index)
    target_transform = e3_cfg.get("target_transform", "qoq_pct")
    target_series = _compute_target_transform(e3_index, target_transform)

    return {
        "index_level": e3_index,
        "target_qoq": target_series,
        "weighted_mom_decimal": weighted_mom,
        "weights": weights,
        "components": components,
        "component_total": total_component,
        "country_ip_levels": pd.DataFrame(ip_levels, index=monthly_index),
        "target_transform": target_transform,
    }
