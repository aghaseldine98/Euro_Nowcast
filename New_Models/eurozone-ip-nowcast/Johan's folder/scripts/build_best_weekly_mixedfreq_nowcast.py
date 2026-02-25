from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "src" / "wei_config_e3_ip_nowcast.yaml"
OUT_PATH = ROOT / "output" / "e3_ip_nowcast" / "best_weekly_mixedfreq_nowcast.json"

INPUT_ORDER = [
    "TRUCK_TOLL",
    "TTF_GAS",
    "EURO_INDUSTRIAL_EARNINGS_LEVEL",
    "PMI_NEW_ORDERS",
    "PMI_FLASH_NEW_ORDERS",
    "GERMAN_WEI",
    "GERMAN_GRIDLOAD_V3",
]

TARGETS = [
    "EA6 Core IP",
    "Eurozone Core MIG IP",
    "E3 IP",
    "EZ Total IP",
]

ALPHAS = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
INPUT_LAG_OPTIONS = [[0, 1, 2, 4], [0, 1, 2, 4, 8]]
INCLUDE_TARGET_STEP_OPTIONS = [True, False]

# Stability guards to prevent startup/ragged-edge explosions in standardized features.
MIN_VALID_OBS_PER_FEATURE = 12
MIN_FEATURE_STD = 1e-6
ZSCORE_CLIP = None


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def safe_float(x) -> Optional[float]:
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    return v if np.isfinite(v) else None


def apply_rolling(series: pd.Series, meta: Dict) -> pd.Series:
    window = meta.get("rolling_window")
    if not window:
        return series
    w = int(window)
    min_periods = int(meta.get("rolling_min_periods", w))
    center = bool(meta.get("rolling_center", False))
    return series.rolling(window=w, min_periods=min_periods, center=center).mean()


def to_month_end_last(series: pd.Series) -> pd.Series:
    if series.empty:
        return pd.Series(dtype=float)
    s = series.dropna().sort_index()
    s.index = pd.to_datetime(s.index).to_period("M").to_timestamp("M")
    return s.groupby(level=0).last().sort_index()


def qoq_pct(monthly_level: pd.Series) -> pd.Series:
    if monthly_level.empty:
        return pd.Series(dtype=float)
    out = 100.0 * (monthly_level / monthly_level.shift(3) - 1.0)
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def week_end_sunday(ts: pd.Timestamp) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    dow = t.dayofweek  # Mon=0 ... Sun=6
    add = (6 - dow) % 7
    return (t + pd.Timedelta(days=add)).normalize()


def to_weekly_mean(series: pd.Series) -> pd.Series:
    if series.empty:
        return pd.Series(dtype=float)
    s = series.dropna().sort_index()
    week_idx = s.index.map(week_end_sunday)
    df = pd.DataFrame({"week": week_idx, "value": s.values})
    out = df.groupby("week", as_index=True)["value"].mean().sort_index()
    out.index = pd.DatetimeIndex(out.index)
    return out


def monthly_to_weekly_step(monthly_series: pd.Series, weekly_index: pd.DatetimeIndex) -> pd.Series:
    if monthly_series.empty or len(weekly_index) == 0:
        return pd.Series(dtype=float, index=weekly_index)
    m = monthly_series.sort_index()
    month_for_week = weekly_index.to_period("M").to_timestamp("M")
    vals = m.reindex(month_for_week).values
    return pd.Series(vals, index=weekly_index, dtype=float)


def released_step_weekly(
    monthly_series: pd.Series,
    weekly_index: pd.DatetimeIndex,
    release_lag_days: int,
) -> pd.Series:
    if monthly_series.empty or len(weekly_index) == 0:
        return pd.Series(dtype=float, index=weekly_index)
    m = monthly_series.sort_index()
    rel_dates = pd.DatetimeIndex(m.index) + pd.Timedelta(days=int(release_lag_days))
    rel_vals = m.values
    out = np.full(len(weekly_index), np.nan, dtype=float)
    rel_ord = rel_dates.values.astype("datetime64[ns]")
    wk_ord = weekly_index.values.astype("datetime64[ns]")
    idx = np.searchsorted(rel_ord, wk_ord, side="right") - 1
    valid = idx >= 0
    out[valid] = rel_vals[idx[valid]]
    return pd.Series(out, index=weekly_index, dtype=float)


def load_input_native_series(meta: Dict, raw_dir: Path) -> pd.Series:
    file_name = str(meta.get("file", "")).strip()
    if not file_name:
        return pd.Series(dtype=float)
    fp = Path(file_name)
    if not fp.is_absolute():
        fp = raw_dir / fp
    if not fp.exists():
        return pd.Series(dtype=float)

    date_col = str(meta.get("date_col", "date"))
    value_col = str(meta.get("value_col", "value"))
    dayfirst = bool(meta.get("dayfirst", False))

    try:
        df = pd.read_csv(fp)
    except Exception:
        return pd.Series(dtype=float)

    if date_col not in df.columns or value_col not in df.columns:
        if "Date" in df.columns and "German_Tolls" in df.columns:
            date_col, value_col = "Date", "German_Tolls"
        else:
            return pd.Series(dtype=float)

    df = df[[date_col, value_col]].copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=dayfirst)
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[date_col, value_col]).sort_values(date_col)
    s = pd.Series(df[value_col].values, index=pd.to_datetime(df[date_col]))
    s = s[~s.index.duplicated(keep="last")]
    return apply_rolling(s, meta).dropna()


def lag_obs_log_annualized(series: pd.Series, lag_obs: int) -> pd.Series:
    s = series.dropna().sort_index()
    if s.empty or lag_obs <= 0:
        return pd.Series(dtype=float)
    sh = s.shift(lag_obs)
    out = pd.Series(np.nan, index=s.index, dtype=float)
    ok = (s > 0) & (sh > 0)
    out.loc[ok] = 400.0 * (np.log(s.loc[ok]) - np.log(sh.loc[ok]))
    return out.dropna()


def pmi_level_minus_50_ma3(series: pd.Series) -> pd.Series:
    s = to_month_end_last(series)
    if s.empty:
        return s
    return (s - 50.0).rolling(window=3, min_periods=1).mean().dropna()


def build_weekly_inputs(cfg: Dict, raw_dir: Path) -> pd.DataFrame:
    series_cfg = cfg.get("series", {}) or {}
    cols: Dict[str, pd.Series] = {}
    for key in INPUT_ORDER:
        meta = series_cfg.get(key, {}) or {}
        if not bool(meta.get("use", True)):
            continue
        native = load_input_native_series(meta, raw_dir)
        if native.empty:
            continue

        if key in {"TRUCK_TOLL", "TTF_GAS", "EURO_INDUSTRIAL_EARNINGS_LEVEL", "GERMAN_GRIDLOAD_V3"}:
            transformed_daily = lag_obs_log_annualized(native, lag_obs=91)
            weekly = to_weekly_mean(transformed_daily)
        elif key in {"PMI_NEW_ORDERS", "PMI_FLASH_NEW_ORDERS"}:
            monthly = pmi_level_minus_50_ma3(native)
            # Weekly step within month (no smoothing beyond PMI MA3 itself).
            expanded_daily = monthly.reindex(pd.date_range(monthly.index.min(), monthly.index.max(), freq="D")).ffill()
            weekly = to_weekly_mean(expanded_daily)
        elif key == "GERMAN_WEI":
            weekly = to_weekly_mean(native)
        else:
            weekly = to_weekly_mean(native)

        if not weekly.empty:
            cols[key] = weekly

    if not cols:
        return pd.DataFrame()

    panel = pd.concat(cols, axis=1).sort_index()
    panel.index = pd.DatetimeIndex(panel.index).normalize()
    return panel


def load_level_series(path: Path, value_col: str, date_cols: Iterable[str]) -> pd.Series:
    if not path.exists():
        return pd.Series(dtype=float)
    df = pd.read_csv(path)
    date_col = None
    for cand in date_cols:
        if cand in df.columns:
            date_col = cand
            break
    if date_col is None:
        date_col = df.columns[0]
    if value_col not in df.columns:
        return pd.Series(dtype=float)

    out = df[[date_col, value_col]].copy()
    out.columns = ["date", "value"]
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    out = out.dropna(subset=["date", "value"]).sort_values("date")
    s = pd.Series(out["value"].values, index=out["date"])
    s = s[~s.index.duplicated(keep="last")]
    return to_month_end_last(s)


def build_targets_monthly_qoq(output_dir: Path, raw_dir: Path) -> Dict[str, pd.Series]:
    ea_path = output_dir / "ea7_weighted_mig_indices.csv"
    e3_path = output_dir / "e3_ip_index_level.csv"
    ez_path = raw_dir / "EZ_IP.csv"
    levels = {
        "EA6 Core IP": load_level_series(ea_path, "EA6 Core IP", ["date", "Unnamed: 0"]),
        "Eurozone Core MIG IP": load_level_series(ea_path, "Eurozone Core MIG IP", ["date", "Unnamed: 0"]),
        "E3 IP": load_level_series(e3_path, "value", ["date"]),
        "EZ Total IP": load_level_series(ez_path, "value", ["date"]),
    }
    out: Dict[str, pd.Series] = {}
    for k, s in levels.items():
        if s.empty:
            continue
        t = qoq_pct(s)
        if not t.empty:
            out[k] = t
    return out


def choose_min_train(n_rows: int) -> int:
    if n_rows <= 200:
        return max(52, n_rows // 2)
    mt = int(round(0.4 * n_rows))
    mt = max(104, min(260, mt))
    if n_rows - mt < 26:
        mt = max(52, n_rows - 26)
    return int(mt)


def ridge_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    alpha: float,
) -> float:
    mu_x = x_train.mean(axis=0)
    sd_x = x_train.std(axis=0, ddof=1)
    sd_x = np.where(np.isfinite(sd_x) & (sd_x > 1e-8), sd_x, 1.0)
    x_tr = (x_train - mu_x) / sd_x
    x_te = (x_test - mu_x) / sd_x

    mu_y = float(y_train.mean())
    y_tr = y_train - mu_y
    a = x_tr.T @ x_tr + float(alpha) * np.eye(x_tr.shape[1], dtype=float)
    b = x_tr.T @ y_tr
    beta = np.linalg.pinv(a) @ b
    return float(mu_y + x_te @ beta)


@dataclass
class WeeklyBacktestResult:
    history: pd.DataFrame
    metrics_full: Dict[str, float]
    metrics_recent: Dict[str, float]


def compute_eval_metrics(monthly_df: pd.DataFrame) -> Dict[str, float]:
    if monthly_df.empty:
        return {
            "n_months": 0,
            "corr": np.nan,
            "rmse": np.nan,
            "mae": np.nan,
            "rmse_naive": np.nan,
            "oos_r2_vs_naive": np.nan,
            "directional_hit_rate": np.nan,
        }
    y = monthly_df["actual"].values.astype(float)
    p = monthly_df["nowcast"].values.astype(float)
    n = monthly_df["naive_month"].values.astype(float)
    e = p - y
    e_n = n - y
    sse = float(np.sum(e ** 2))
    sse_n = float(np.sum(e_n ** 2))
    rmse = float(np.sqrt(np.mean(e ** 2)))
    rmse_n = float(np.sqrt(np.mean(e_n ** 2)))
    corr = float(np.corrcoef(p, y)[0, 1]) if len(monthly_df) >= 3 else np.nan
    oos_r2 = float(1.0 - sse / sse_n) if sse_n > 1e-12 else np.nan
    hit = float(np.mean(np.sign(p) == np.sign(y)))
    return {
        "n_months": int(len(monthly_df)),
        "corr": corr,
        "rmse": rmse,
        "mae": float(np.mean(np.abs(e))),
        "rmse_naive": rmse_n,
        "oos_r2_vs_naive": oos_r2,
        "directional_hit_rate": hit,
    }


def run_weekly_backtest(
    x_weekly: pd.DataFrame,
    y_monthly: pd.Series,
    alpha: float,
    input_lags: List[int],
    include_target_step: bool,
    target_release_lag_days: int,
    recent_start: str = "2020-01-01",
) -> WeeklyBacktestResult:
    if x_weekly.empty or y_monthly.empty:
        return WeeklyBacktestResult(pd.DataFrame(), {}, {})

    idx = pd.DatetimeIndex(x_weekly.index).sort_values()
    y_weekly_actual = monthly_to_weekly_step(y_monthly, idx)
    y_target_step = released_step_weekly(y_monthly, idx, target_release_lag_days)
    month_end_for_week = idx.to_period("M").to_timestamp("M")
    month_release_for_week = month_end_for_week + pd.Timedelta(days=int(target_release_lag_days))

    feat = pd.DataFrame(index=idx)
    for name in INPUT_ORDER:
        if name not in x_weekly.columns:
            continue
        base = x_weekly[name]
        for lag in input_lags:
            feat[f"{name}_lag{lag}"] = base.shift(int(lag))
    if include_target_step:
        feat["released_target_step"] = y_target_step

    y = y_weekly_actual
    y_notna = y.notna().values
    feature_names = list(feat.columns)
    if not feature_names:
        return WeeklyBacktestResult(pd.DataFrame(), {}, {})

    min_train_rows = choose_min_train(len(idx))
    history_rows = []

    for i, as_of in enumerate(idx):
        # Target leakage guard: training row valid only if that row's month has been released by as_of.
        train_mask = (
            (idx < as_of)
            & y_notna
            & (month_release_for_week <= as_of)
        )
        if train_mask.sum() < min_train_rows:
            continue

        train_months = pd.DatetimeIndex(month_end_for_week[train_mask]).nunique()
        if train_months < 60:
            continue

        x_train_raw = feat.iloc[train_mask].values.astype(float)
        y_train = y.iloc[train_mask].values.astype(float)
        x_test_raw = feat.iloc[i].values.astype(float)
        valid_counts = np.sum(np.isfinite(x_train_raw), axis=0)
        keep_mask = valid_counts >= int(MIN_VALID_OBS_PER_FEATURE)
        if int(np.sum(keep_mask)) == 0:
            continue

        x_train_raw = x_train_raw[:, keep_mask]
        x_test_raw = x_test_raw[keep_mask]
        valid_counts = valid_counts[keep_mask]

        miss_train = np.isnan(x_train_raw).astype(float)
        miss_test = np.isnan(x_test_raw).astype(float)
        sums = np.nansum(np.where(np.isfinite(x_train_raw), x_train_raw, 0.0), axis=0)
        means = np.divide(
            sums,
            np.where(valid_counts > 0, valid_counts, 1.0),
            out=np.zeros_like(sums, dtype=float),
        )
        x_train_imp = np.where(np.isnan(x_train_raw), means, x_train_raw)
        x_test_imp = np.where(np.isnan(x_test_raw), means, x_test_raw)

        # Missingness indicators preserve ragged-edge signal.
        x_train = np.concatenate([x_train_imp, miss_train], axis=1)
        x_test = np.concatenate([x_test_imp, miss_test], axis=0)

        mu_x = x_train.mean(axis=0)
        sd_x = x_train.std(axis=0, ddof=1)
        sd_x = np.where(np.isfinite(sd_x) & (sd_x > float(MIN_FEATURE_STD)), sd_x, 1.0)
        x_tr = (x_train - mu_x) / sd_x
        x_te = (x_test - mu_x) / sd_x

        if ZSCORE_CLIP is not None:
            clip = float(ZSCORE_CLIP)
            x_tr = np.clip(x_tr, -clip, clip)
            x_te = np.clip(x_te, -clip, clip)

        mu_y = float(y_train.mean())
        y_tr = y_train - mu_y
        a = x_tr.T @ x_tr + float(alpha) * np.eye(x_tr.shape[1], dtype=float)
        b = x_tr.T @ y_tr
        beta = np.linalg.pinv(a) @ b
        pred = float(mu_y + x_te @ beta)
        actual = safe_float(y.iloc[i])
        target_step = safe_float(y_target_step.iloc[i])
        naive_month = safe_float(y_monthly.shift(1).reindex([month_end_for_week[i]]).iloc[0])

        history_rows.append(
            {
                "date": as_of,
                "month_end": month_end_for_week[i],
                "nowcast": pred,
                "actual": actual,
                "target_step": target_step,
                "naive_month": naive_month,
            }
        )

    hist = pd.DataFrame(history_rows)
    if hist.empty:
        return WeeklyBacktestResult(hist, {}, {})

    # Monthly evaluation: last weekly nowcast in each month.
    monthly_eval = hist.sort_values("date").groupby("month_end", as_index=False).tail(1).copy()
    monthly_eval = monthly_eval.dropna(subset=["nowcast", "actual", "naive_month"])

    full_metrics = compute_eval_metrics(monthly_eval)
    recent_eval = monthly_eval[monthly_eval["month_end"] >= pd.Timestamp(recent_start)]
    recent_metrics = compute_eval_metrics(recent_eval)
    return WeeklyBacktestResult(hist, full_metrics, recent_metrics)


def model_score(metrics_recent: Dict[str, float], metrics_full: Dict[str, float]) -> Tuple[float, float, float]:
    recent_r2 = safe_float(metrics_recent.get("oos_r2_vs_naive"))
    recent_corr = safe_float(metrics_recent.get("corr"))
    full_r2 = safe_float(metrics_full.get("oos_r2_vs_naive"))
    return (
        recent_r2 if recent_r2 is not None else -1e9,
        recent_corr if recent_corr is not None else -1e9,
        full_r2 if full_r2 is not None else -1e9,
    )


def main() -> None:
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    paths = cfg.get("paths", {}) or {}
    raw_dir = ROOT / str(paths.get("raw_dir", "data/raw"))
    output_dir = ROOT / str(paths.get("output_dir", "output/e3_ip_nowcast"))
    release_lag_days = int(((cfg.get("grs_nowcast", {}) or {}).get("target_release_lag_days", 45)))

    x_weekly = build_weekly_inputs(cfg, raw_dir=raw_dir)
    targets_monthly = build_targets_monthly_qoq(output_dir=output_dir, raw_dir=raw_dir)
    if x_weekly.empty:
        raise SystemExit("No weekly inputs available.")

    leaderboard_rows = []
    best_row = None
    best_hist = None

    for target_name in TARGETS:
        y_monthly = targets_monthly.get(target_name)
        if y_monthly is None or y_monthly.empty:
            continue
        for lags in INPUT_LAG_OPTIONS:
            for include_step in INCLUDE_TARGET_STEP_OPTIONS:
                for alpha in ALPHAS:
                    res = run_weekly_backtest(
                        x_weekly=x_weekly,
                        y_monthly=y_monthly,
                        alpha=alpha,
                        input_lags=lags,
                        include_target_step=include_step,
                        target_release_lag_days=release_lag_days,
                    )
                    if res.history.empty:
                        continue
                    row = {
                        "target": target_name,
                        "alpha": float(alpha),
                        "input_lags": ",".join(str(x) for x in lags),
                        "include_released_target_step": bool(include_step),
                        "weekly_history_n": int(len(res.history)),
                        "full_n_months": int(res.metrics_full.get("n_months", 0)),
                        "full_corr": safe_float(res.metrics_full.get("corr")),
                        "full_rmse": safe_float(res.metrics_full.get("rmse")),
                        "full_oos_r2_vs_naive": safe_float(res.metrics_full.get("oos_r2_vs_naive")),
                        "recent_n_months": int(res.metrics_recent.get("n_months", 0)),
                        "recent_corr": safe_float(res.metrics_recent.get("corr")),
                        "recent_rmse": safe_float(res.metrics_recent.get("rmse")),
                        "recent_oos_r2_vs_naive": safe_float(res.metrics_recent.get("oos_r2_vs_naive")),
                        "recent_hit_rate": safe_float(res.metrics_recent.get("directional_hit_rate")),
                    }
                    leaderboard_rows.append(row)

                    if best_row is None:
                        best_row = row
                        best_hist = res.history
                    else:
                        if model_score(res.metrics_recent, res.metrics_full) > model_score(
                            {
                                "oos_r2_vs_naive": best_row.get("recent_oos_r2_vs_naive"),
                                "corr": best_row.get("recent_corr"),
                            },
                            {"oos_r2_vs_naive": best_row.get("full_oos_r2_vs_naive")},
                        ):
                            best_row = row
                            best_hist = res.history

    if best_row is None or best_hist is None:
        raise SystemExit("Could not estimate a valid weekly mixed-frequency nowcast model.")

    hist = best_hist.copy().sort_values("date")
    hist["date"] = pd.to_datetime(hist["date"])
    hist["month_end"] = pd.to_datetime(hist["month_end"])
    hist["abs_error"] = np.abs(hist["nowcast"] - hist["actual"])

    leaderboard = pd.DataFrame(leaderboard_rows).sort_values(
        ["recent_oos_r2_vs_naive", "recent_corr", "full_oos_r2_vs_naive"],
        ascending=[False, False, False],
    )

    latest_row = hist.iloc[-1]
    out = {
        "meta": {
            "title": "Best Weekly Mixed-Frequency Q/Q Nowcast",
            "built_at_utc": datetime.now(timezone.utc).isoformat(),
            "selection_metric": "max_recent_oos_r2_vs_naive_then_recent_corr_then_full_oos_r2",
            "target": best_row["target"],
            "target_release_lag_days": release_lag_days,
            "target_transform": "qoq_pct_non_smoothed",
            "input_transform": "model_like_mixed_frequency_non_smoothed",
            "model": {
                "type": "ridge_expanding_weekly_with_ragged_edge_indicators",
                "alpha": best_row["alpha"],
                "input_lags_weeks": [int(x) for x in str(best_row["input_lags"]).split(",") if x != ""],
                "include_released_target_step": bool(best_row["include_released_target_step"]),
                "input_names": INPUT_ORDER,
                "stability_guards": {
                    "min_valid_obs_per_feature": int(MIN_VALID_OBS_PER_FEATURE),
                    "min_feature_std": float(MIN_FEATURE_STD),
                    "zscore_clip": safe_float(ZSCORE_CLIP),
                },
            },
            "metrics": {
                "full": {
                    "n_months": best_row["full_n_months"],
                    "corr": best_row["full_corr"],
                    "rmse": best_row["full_rmse"],
                    "oos_r2_vs_naive": best_row["full_oos_r2_vs_naive"],
                },
                "recent_2020plus": {
                    "n_months": best_row["recent_n_months"],
                    "corr": best_row["recent_corr"],
                    "rmse": best_row["recent_rmse"],
                    "oos_r2_vs_naive": best_row["recent_oos_r2_vs_naive"],
                    "directional_hit_rate": best_row["recent_hit_rate"],
                },
            },
            "sample": {
                "history_start": hist["date"].min().strftime("%Y-%m-%d"),
                "history_end": hist["date"].max().strftime("%Y-%m-%d"),
                "history_weeks": int(len(hist)),
            },
            "latest": {
                "date": latest_row["date"].strftime("%Y-%m-%d"),
                "month_end": latest_row["month_end"].strftime("%Y-%m-%d"),
                "nowcast": safe_float(latest_row["nowcast"]),
                "target_step": safe_float(latest_row["target_step"]),
                "actual": safe_float(latest_row["actual"]),
            },
        },
        "history": [
            {
                "date": r["date"].strftime("%Y-%m-%d"),
                "month_end": r["month_end"].strftime("%Y-%m-%d"),
                "nowcast": safe_float(r["nowcast"]),
                "target_step": safe_float(r["target_step"]),
                "actual": safe_float(r["actual"]),
                "naive_month": safe_float(r["naive_month"]),
                "abs_error": safe_float(r["abs_error"]),
            }
            for _, r in hist.iterrows()
        ],
        "leaderboard_top20": leaderboard.head(20).to_dict(orient="records"),
    }

    ensure_dir(OUT_PATH.parent)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved best weekly mixed-frequency nowcast to {OUT_PATH}")
    print(
        "Best model:",
        f"target={best_row['target']}, alpha={best_row['alpha']}, lags={best_row['input_lags']},",
        f"include_step={best_row['include_released_target_step']}",
    )
    print(
        "Recent metrics:",
        f"corr={best_row['recent_corr']}, rmse={best_row['recent_rmse']},",
        f"oos_r2_vs_naive={best_row['recent_oos_r2_vs_naive']}",
    )


if __name__ == "__main__":
    main()
