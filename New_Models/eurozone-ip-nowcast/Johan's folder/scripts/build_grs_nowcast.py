"""
Build GRS Q/Q nowcast with configurable target modes.

Default behavior matches the existing Eurozone Q/Q GRS run.
Config can switch target construction to E3 (DE/FR/IT weighted aggregate).
"""

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.db import VintageDB
from src.data_loader import VintageDataLoader
from src.e3_target import build_e3_target
from src.grs_nowcast import (
    estimate_grs_params,
    run_grs_filter,
    summarize_news,
    news_to_records,
    GRSResult,
)
from src.latent_target import henderson_filter
from src.release_lags import apply_release_lag
from src.utils import ensure_dir
from src.weekly_index import (
    infer_week_rule,
    apply_rolling,
    load_yaml,
    resolve_paths,
    resolve_release_lags,
    place_monthly_observations,
    weekly_mom_log_approx,
)

logger = logging.getLogger("build_grs")

COVID_START = pd.Timestamp("2020-03-01")
COVID_END = pd.Timestamp("2021-06-30")
DEFAULT_TRAIN_END = pd.Timestamp("2024-12-31")
DEFAULT_EVAL_START = pd.Timestamp("2025-01-01")


def sanitize(obj):
    """Recursively convert NaN/Inf to None for JSON."""
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
    if isinstance(obj, (np.floating, np.integer)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    return obj


def compute_metrics(pred: pd.Series, actual: pd.Series, exclude_covid: bool = True):
    """Compute correlation, RMSE, directional accuracy."""
    df = pd.concat([pred.rename("p"), actual.rename("a")], axis=1).dropna()
    if exclude_covid:
        mask = (df.index >= COVID_START) & (df.index <= COVID_END)
        df = df[~mask]
    if df.empty:
        return {"n_obs": 0, "correlation": None, "rmse": None, "directional_accuracy": None}
    err = df["p"] - df["a"]
    corr = float(df["p"].corr(df["a"]))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    da = float(np.mean(np.sign(df["p"]) == np.sign(df["a"])))
    return {"n_obs": len(df), "correlation": corr, "rmse": rmse, "directional_accuracy": da}


def _weekly_13w_log_change_annualized(weekly_level: pd.Series) -> pd.Series:
    """
    13-week annualized log change for weekly series:
        400 * (log(x_t) - log(x_{t-13}))
    """
    weekly_level = weekly_level.astype(float).copy()
    shifted = weekly_level.shift(13)
    valid = (weekly_level > 0) & (shifted > 0)
    out = pd.Series(np.nan, index=weekly_level.index, dtype=float)
    out.loc[valid] = 400.0 * (np.log(weekly_level.loc[valid]) - np.log(shifted.loc[valid]))
    return out


def build_grs_panel(
    cfg: Dict[str, Any],
    paths: Dict[str, Path],
    as_of: pd.Timestamp,
    logger_,
    realtime_mode: str = "pseudo_realtime",
    on_missing_vintage: str = "skip",
) -> pd.DataFrame:
    """
    Build weekly indicator panel with Q/Q-compatible transforms.
    """
    series_cfg = cfg.get("series", {})
    weekly_cfg = cfg.get("weekly", {})
    weekly_rule = infer_week_rule(str(weekly_cfg.get("week_ending", "SUN")))
    weekly_agg = str(weekly_cfg.get("weekly_agg", "mean")).lower()
    panel_start = weekly_cfg.get("panel_start")
    grs_cfg = cfg.get("grs_nowcast", {}) or {}
    exclude_series = {str(name) for name in grs_cfg.get("exclude_series", [])}
    pmi_transform = str(grs_cfg.get("pmi_transform", "level_50_ma")).lower()
    pmi_ma_months = int(grs_cfg.get("pmi_ma_months", 3))
    pmi_ma_min_periods = int(grs_cfg.get("pmi_ma_min_periods", 1))
    enabled_lags, release_lags = resolve_release_lags(cfg, series_cfg)
    as_of_ts = as_of

    realtime_cfg = cfg.get("realtime", {}) or {}
    db = VintageDB(paths["db_path"])
    loader = VintageDataLoader(
        raw_dir=paths["raw_dir"],
        vintage_db=db,
        logger=logger_,
        mode=realtime_mode,
        csv_fallback_series=realtime_cfg.get("csv_fallback_series", []),
        on_missing_vintage=on_missing_vintage,
    )

    series_levels: Dict[str, pd.Series] = {}
    for name, meta in series_cfg.items():
        if not meta.get("use", True) or not meta.get("use_weekly", True):
            continue
        series = loader.load_series(name, meta, as_of=as_of_ts)
        if series.empty:
            continue

        lag_days = release_lags.get(name, 0) if enabled_lags else 0
        if enabled_lags and as_of_ts is not None:
            series = apply_release_lag(series, lag_days, as_of_ts)

        series_levels[name] = series

    if exclude_series:
        for name in sorted(exclude_series):
            if name in series_levels:
                logger_.info("  Excluding %s from GRS input panel (config)", name)
                series_levels.pop(name, None)

    if not series_levels:
        return pd.DataFrame()

    # Backward compatibility for legacy naming.
    if "S1SIDE_A12TI_MA22" in series_levels and "EURO_INDUSTRIAL_EARNINGS_LEVEL" not in series_levels:
        series_levels["EURO_INDUSTRIAL_EARNINGS_LEVEL"] = series_levels.pop("S1SIDE_A12TI_MA22")
        logger_.warning(
            "Legacy series name S1SIDE_A12TI_MA22 detected; normalized to EURO_INDUSTRIAL_EARNINGS_LEVEL."
        )

    start = min(s.index.min() for s in series_levels.values())
    end = min(max(s.index.max() for s in series_levels.values()), as_of_ts)
    weekly_index = pd.date_range(start=start, end=end, freq=weekly_rule)

    panel = pd.DataFrame(index=weekly_index)
    pmi_names = {"PMI_NEW_ORDERS", "PMI_FLASH_NEW_ORDERS"}
    ip_names = {"DE_IP", "FR_IP", "IT_IP", "ES_IP"}

    for name, series in series_levels.items():
        meta = series_cfg.get(name, {})
        freq = str(meta.get("frequency", "weekly")).lower()
        lag_days = release_lags.get(name, 0) if enabled_lags else 0
        monthly_obs = str(meta.get("monthly_observation", "release_week")).lower()

        if freq in ["monthly", "m"]:
            monthly = series.copy()
            monthly.index = pd.to_datetime(monthly.index).to_period("M").to_timestamp("M")
            monthly = monthly.groupby(level=0).last().sort_index()

            if name in pmi_names:
                pmi_level = monthly - 50.0
                if pmi_transform in {"level_50", "level_minus_50", "level"}:
                    feature = pmi_level
                    logger_.info(
                        "  %s: PMI level - 50 (no smoothing, range %.1f to %.1f)",
                        name,
                        feature.min(),
                        feature.max(),
                    )
                elif pmi_transform in {"level_50_ma", "level_minus_50_ma", "level_ma"}:
                    window = max(1, pmi_ma_months)
                    min_p = max(1, min(pmi_ma_min_periods, window))
                    feature = pmi_level.rolling(window=window, min_periods=min_p).mean()
                    logger_.info(
                        "  %s: PMI level - 50 with trailing %dm MA (range %.1f to %.1f)",
                        name,
                        window,
                        feature.min(),
                        feature.max(),
                    )
                elif pmi_transform in {"change_3m", "diff_3m"}:
                    feature = monthly - monthly.shift(3)
                    logger_.warning(
                        "  %s: using PMI 3m change (deprecated for Q/Q nowcast inputs).",
                        name,
                    )
                else:
                    feature = pmi_level.rolling(window=3, min_periods=1).mean()
                    logger_.warning(
                        "  %s: unknown pmi_transform=%s, fallback to level-50 with trailing 3m MA.",
                        name,
                        pmi_transform,
                    )
            elif name in ip_names:
                # Country IP in quarterly-compatible units.
                log_level = np.log(monthly)
                feature = 400.0 * log_level.diff(3)
                logger_.info("  %s: 3-month log change (Q/Q-compatible)", name)
            else:
                feature = 100.0 * monthly.pct_change(fill_method=None)

            weekly_feature = place_monthly_observations(
                feature, weekly_index, monthly_obs, lag_days, as_of_ts
            )
            panel[name] = weekly_feature
        else:
            series = apply_rolling(series, meta)
            if weekly_agg == "sum":
                weekly_level = series.resample(weekly_rule).sum()
            else:
                weekly_level = series.resample(weekly_rule).mean()
            weekly_level = weekly_level.reindex(weekly_index)

            daily_transform = str(meta.get("grs_transform", "mom_log_approx")).lower()
            if daily_transform in {"qoq_13w_log", "qar_13w_log", "quarterly_13w_log"}:
                weekly_feature = _weekly_13w_log_change_annualized(weekly_level)
                logger_.info("  %s: 13-week annualized log change (Q/Q-compatible)", name)
            elif daily_transform in {"level", "identity", "native", "none"}:
                # Some weekly indicators (e.g., Bundesbank WEI) are already in native Q/Q-compatible units.
                # Keep as-is to avoid double-transforming into "Q/Q of Q/Q".
                weekly_feature = weekly_level.astype(float).copy()
                logger_.info("  %s: native weekly level (no additional transform)", name)
            else:
                weekly_feature = weekly_mom_log_approx(weekly_level, weekly_index)
            panel[name] = weekly_feature

    panel = panel.dropna(how="all")
    if panel_start:
        panel = panel.loc[panel.index >= pd.Timestamp(panel_start)]

    return panel


def parse_args():
    p = argparse.ArgumentParser(description="Build GRS Eurozone Q/Q Nowcast")
    p.add_argument("--config", default="src/wei_config.yaml")
    p.add_argument("--as-of", default=None)
    return p.parse_args()


def _compute_target_from_level(level: pd.Series, transform: str) -> pd.Series:
    t = str(transform or "qar_log_annualized").lower()
    if t in {"qar_log_annualized", "qar", "annualized_log"}:
        out = 400.0 * (np.log(level) - np.log(level.shift(3)))
        return out.dropna()
    if t in {"qoq_pct", "qq_pct", "qoq"}:
        out = 100.0 * (level / level.shift(3) - 1.0)
        return out.dropna()
    if t in {"qoq_log", "qq_log"}:
        out = 100.0 * (np.log(level) - np.log(level.shift(3)))
        return out.dropna()
    raise ValueError(f"Unknown target transform: {transform}")


def _save_series_csv(path: Path, series: pd.Series) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(series.index).strftime("%Y-%m-%d"),
            "value": pd.to_numeric(series.values, errors="coerce"),
        }
    )
    df.to_csv(path, index=False)


def _default_output_names(grs_cfg: Dict[str, Any]) -> Tuple[str, str, str]:
    dashboard_filename = str(grs_cfg.get("dashboard_filename", "grs_nowcast_dashboard.json"))
    raw_filename = str(grs_cfg.get("raw_filename", "grs_qar_raw.csv"))
    latent_filename = str(grs_cfg.get("latent_filename", "grs_qar_latent.csv"))
    return dashboard_filename, raw_filename, latent_filename


def _load_target_bundle(
    cfg: Dict[str, Any],
    paths: Dict[str, Path],
    db: VintageDB,
    logger_,
    target_mode: str,
    target_name: str,
    target_transform: str,
    as_of: Optional[pd.Timestamp],
) -> Tuple[str, str, pd.Series, pd.Series, Dict[str, Any]]:
    """
    Load target level + transformed target with optional vintage cutoff.
    """
    as_of_ts = pd.Timestamp(as_of).normalize() if as_of is not None else None
    artifacts: Dict[str, Any] = {}

    if target_mode == "e3_ip":
        artifacts = build_e3_target(cfg, paths, db, logger_, as_of=as_of_ts)
        level = artifacts["index_level"].dropna().sort_index()
        target_series = artifacts["target_qoq"].dropna().sort_index()
        canonical_name = "E3_IP"
        canonical_transform = str(artifacts.get("target_transform", target_transform))
    else:
        level = db.get_vintage(target_name, as_of=as_of_ts if as_of_ts is not None else None)
        if level.empty:
            return target_name, target_transform, pd.Series(dtype=float), pd.Series(dtype=float), artifacts
        level.index = pd.to_datetime(level.index).to_period("M").to_timestamp("M")
        level = level.groupby(level=0).last().sort_index()
        target_series = _compute_target_from_level(level, target_transform)
        canonical_name = target_name
        canonical_transform = target_transform

    return canonical_name, canonical_transform, level, target_series, artifacts


def main():
    args = parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path

    cfg = load_yaml(cfg_path)
    paths = resolve_paths(cfg, cfg_path)
    ensure_dir(paths["output_dir"])

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    as_of = pd.Timestamp(args.as_of) if args.as_of else pd.Timestamp.now().normalize()
    grs_cfg = cfg.get("grs_nowcast", {}) or {}
    model_name = str(grs_cfg.get("model_name", "GRS_EZ_QQ_Nowcast"))
    target_mode = str(grs_cfg.get("target_mode", "db_series")).lower()
    target_name = str(cfg.get("scaling", {}).get("target_series", "EZ_IP"))
    target_transform = str(grs_cfg.get("target_transform", "qar_log_annualized")).lower()
    include_latent = bool(grs_cfg.get("include_latent", True))
    realtime_mode = str(grs_cfg.get("realtime_mode", "pseudo_realtime")).lower()
    on_missing_vintage = str(grs_cfg.get("on_missing_vintage", "skip")).lower()
    true_vintage_history = bool(grs_cfg.get("true_vintage_history", realtime_mode == "true_realtime"))
    train_end = pd.Timestamp(grs_cfg.get("train_end", DEFAULT_TRAIN_END)).normalize()
    eval_start = pd.Timestamp(grs_cfg.get("eval_start", DEFAULT_EVAL_START)).normalize()
    if eval_start <= train_end:
        logger.warning(
            "eval_start (%s) must be after train_end (%s). Auto-adjusting eval_start to next day.",
            eval_start.date(),
            train_end.date(),
        )
        eval_start = train_end + pd.Timedelta(days=1)
    history_start_raw = grs_cfg.get("history_start")
    history_start = pd.Timestamp(history_start_raw) if history_start_raw else None
    target_release_lag_days = grs_cfg.get("target_release_lag_days")
    target_release_lag_series = str(grs_cfg.get("target_release_lag_series", target_name))
    e3_output_prefix = str(grs_cfg.get("target_output_prefix", "e3_ip"))
    raw_dashboard_key = str(grs_cfg.get("raw_dashboard_key", "weekly_grs_qar_raw"))
    latent_dashboard_key = str(grs_cfg.get("latent_dashboard_key", "weekly_grs_qar_latent"))
    dashboard_filename, raw_filename, latent_filename = _default_output_names(grs_cfg)

    logger.info("=" * 70)
    logger.info("GRS SEQUENTIAL NOWCAST - %s", model_name)
    logger.info("=" * 70)
    logger.info("As of: %s", as_of.date())
    logger.info("Train: 2008 - %s (excl COVID)", train_end.date())
    logger.info("Eval:  %s onwards (TRUE out-of-sample)", eval_start.date())
    logger.info("Realtime mode: %s", realtime_mode)
    if true_vintage_history:
        logger.info("History build: strict true-vintage weekly reruns enabled")

    # ------------------------------------------------------------------
    # 1. Load monthly target
    # ------------------------------------------------------------------
    logger.info("\n[1] Loading monthly target...")

    db = VintageDB(paths["db_path"])
    target_artifacts: Dict[str, Any] = {}
    target_cutoff = as_of if realtime_mode == "true_realtime" else None
    target_name, target_transform, ip_level, qar_monthly, target_artifacts = _load_target_bundle(
        cfg=cfg,
        paths=paths,
        db=db,
        logger_=logger,
        target_mode=target_mode,
        target_name=target_name,
        target_transform=target_transform,
        as_of=target_cutoff,
    )

    if target_mode == "e3_ip":
        logger.info("Target mode: E3 weighted aggregate (DE/FR/IT)")
        # Save constructed target artifacts for auditability.
        _save_series_csv(paths["output_dir"] / f"{e3_output_prefix}_index_level.csv", ip_level)
        _save_series_csv(paths["output_dir"] / f"{e3_output_prefix}_target_series.csv", qar_monthly)

        weights_df = target_artifacts.get("weights", pd.DataFrame())
        if isinstance(weights_df, pd.DataFrame) and not weights_df.empty:
            weights_out = weights_df.copy()
            weights_out.insert(0, "date", pd.to_datetime(weights_out.index).strftime("%Y-%m-%d"))
            weights_out.to_csv(paths["output_dir"] / f"{e3_output_prefix}_weights.csv", index=False)

        components_df = target_artifacts.get("components", pd.DataFrame())
        if isinstance(components_df, pd.DataFrame) and not components_df.empty:
            components_out = components_df.copy()
            components_out.insert(0, "date", pd.to_datetime(components_out.index).strftime("%Y-%m-%d"))
            components_out.to_csv(paths["output_dir"] / f"{e3_output_prefix}_components.csv", index=False)
    else:
        logger.info("Target mode: DB series (%s)", target_name)

    if qar_monthly.empty:
        logger.error("Target series is empty after transform (%s)", target_transform)
        return

    logger.info(
        "Target: %s (%s), %d months (%s to %s)",
        target_name,
        target_transform,
        len(qar_monthly),
        qar_monthly.index.min().date(),
        qar_monthly.index.max().date(),
    )

    qar_henderson = pd.Series(dtype=float)
    if include_latent:
        qar_henderson = henderson_filter(
            qar_monthly, n=7, ic_ratio=3.5, one_sided=False
        ).dropna()
        if qar_henderson.empty:
            logger.warning("Latent target is empty; disabling latent branch.")
            include_latent = False
        else:
            corr_val = qar_henderson.corr(qar_monthly.reindex(qar_henderson.index))
            retained_var = 100.0 * qar_henderson.std() / max(qar_monthly.std(), 1e-8)
            logger.info("Latent target enabled (Henderson-7)")
            logger.info("  Corr with raw target: %.3f", corr_val)
            logger.info(
                "  Std: %.2f (raw: %.2f) - retains %.0f%% of variance",
                qar_henderson.std(),
                qar_monthly.std(),
                retained_var,
            )
    else:
        logger.info("Latent target disabled by config; running raw target only.")

    # ------------------------------------------------------------------
    # 2. Build weekly indicator panel (Q/Q-specific transforms)
    # ------------------------------------------------------------------
    logger.info("\n[2] Building GRS weekly panel (Q/Q transforms)...")

    panel = build_grs_panel(
        cfg,
        paths,
        as_of,
        logger,
        realtime_mode=realtime_mode,
        on_missing_vintage=on_missing_vintage,
    )
    if panel.empty:
        logger.error("Panel is empty")
        return

    logger.info("Panel: %d weeks x %d series", panel.shape[0], panel.shape[1])
    logger.info("  Range: %s to %s", panel.index.min().date(), panel.index.max().date())
    logger.info("  Series: %s", ", ".join(panel.columns))

    # ------------------------------------------------------------------
    # 3. Estimate parameters on training period only
    # ------------------------------------------------------------------
    logger.info("\n[3] Estimating GRS parameters...")

    if target_release_lag_days is not None:
        release_lag = int(target_release_lag_days)
    else:
        release_lag = int(
            cfg.get("release_lags", {}).get("series", {}).get(target_release_lag_series, 45)
        )

    params_raw = None
    params_latent = None
    result_raw = None
    result_latent = None

    if true_vintage_history:
        if include_latent:
            logger.warning("Latent branch disabled in strict true-vintage mode.")
            include_latent = False

        logger.info("  Training snapshot cutoff: %s (true vintage)", train_end.date())
        _, _, _, qar_train_snapshot, _ = _load_target_bundle(
            cfg=cfg,
            paths=paths,
            db=db,
            logger_=logger,
            target_mode=target_mode,
            target_name=target_name,
            target_transform=target_transform,
            as_of=train_end,
        )
        panel_train_snapshot = build_grs_panel(
            cfg,
            paths,
            train_end,
            logger,
            realtime_mode="true_realtime",
            on_missing_vintage=on_missing_vintage,
        )
        panel_train = panel_train_snapshot[panel_train_snapshot.index <= train_end]
        qar_train = qar_train_snapshot[qar_train_snapshot.index <= train_end]
        if panel_train.empty or qar_train.empty:
            logger.error("Training snapshot is empty in strict true-vintage mode.")
            return

        params_raw = estimate_grs_params(panel_train, qar_train, exclude_covid=True)
        logger.info("Raw QAR: rho=%.3f, %d loadings", params_raw.rho, len(params_raw.lambdas))
        for name, lam in sorted(params_raw.lambdas.items(), key=lambda x: abs(x[1]), reverse=True):
            sig = params_raw.sigma_eps.get(name, 0)
            snr = abs(lam) / sig if sig > 0 else 0
            logger.info("  %s: lambda=%.4f, sigma=%.4f, SNR=%.2f", name, lam, sig, snr)

        logger.info("\n[4] Rebuilding strict true-vintage nowcast history (weekly as-of reruns)...")
        iter_logger = logging.getLogger("build_grs.iter")
        iter_logger.setLevel(logging.WARNING)

        history_weeks = panel.index
        if history_start is not None:
            history_weeks = history_weeks[history_weeks >= history_start]
        history_weeks = history_weeks.sort_values()

        records: List[Dict[str, Any]] = []
        total_weeks = len(history_weeks)
        for i, hist_asof in enumerate(history_weeks, start=1):
            panel_asof = build_grs_panel(
                cfg,
                paths,
                hist_asof,
                iter_logger,
                realtime_mode="true_realtime",
                on_missing_vintage=on_missing_vintage,
            )
            if panel_asof.empty:
                continue

            _, _, _, qar_asof, _ = _load_target_bundle(
                cfg=cfg,
                paths=paths,
                db=db,
                logger_=iter_logger,
                target_mode=target_mode,
                target_name=target_name,
                target_transform=target_transform,
                as_of=hist_asof,
            )
            if qar_asof.empty:
                continue

            res_asof = run_grs_filter(panel_asof, qar_asof, params_raw, release_lag)
            if res_asof.nowcast.empty:
                continue

            week = pd.Timestamp(res_asof.nowcast.index.max())
            nc = float(res_asof.nowcast.iloc[-1]) if not pd.isna(res_asof.nowcast.iloc[-1]) else np.nan
            ts = float(res_asof.target_step.iloc[-1]) if not res_asof.target_step.empty and not pd.isna(res_asof.target_step.iloc[-1]) else np.nan
            records.append({"date": week, "nowcast": nc, "target_step": ts})

            if i % 50 == 0 or i == total_weeks:
                logger.info("  Progress: %d/%d weekly reruns", i, total_weeks)

        if not records:
            logger.error("No strict true-vintage nowcast records were produced.")
            return

        hist_df = pd.DataFrame(records).drop_duplicates(subset=["date"], keep="last").sort_values("date")
        nowcast_hist = pd.Series(hist_df["nowcast"].values, index=pd.to_datetime(hist_df["date"]))
        target_hist = pd.Series(hist_df["target_step"].values, index=pd.to_datetime(hist_df["date"]))
        variance_hist = pd.Series(np.nan, index=nowcast_hist.index, dtype=float)

        result_raw = GRSResult(
            nowcast=nowcast_hist,
            variance=variance_hist,
            news=[],
            params=params_raw,
            target_step=target_hist,
        )
        logger.info("  Raw (strict): %d weeks", result_raw.nowcast.notna().sum())
    else:
        logger.info(
            "  Training period only: <=%s using current run snapshot",
            train_end.date(),
        )
        panel_train = panel[panel.index <= train_end]
        qar_train = qar_monthly[qar_monthly.index <= train_end]

        params_raw = estimate_grs_params(panel_train, qar_train, exclude_covid=True)
        if include_latent:
            qar_henderson_train = qar_henderson[qar_henderson.index <= train_end]
            params_latent = estimate_grs_params(panel_train, qar_henderson_train, exclude_covid=True)

        logger.info("Raw QAR: rho=%.3f, %d loadings", params_raw.rho, len(params_raw.lambdas))
        if params_latent is not None:
            logger.info("Latent QAR: rho=%.3f, %d loadings", params_latent.rho, len(params_latent.lambdas))

        for name, lam in sorted(params_raw.lambdas.items(), key=lambda x: abs(x[1]), reverse=True):
            sig = params_raw.sigma_eps.get(name, 0)
            snr = abs(lam) / sig if sig > 0 else 0
            logger.info("  %s: lambda=%.4f, sigma=%.4f, SNR=%.2f", name, lam, sig, snr)

        # ------------------------------------------------------------------
        # 4. Run sequential Kalman filter on full panel with frozen params
        # ------------------------------------------------------------------
        logger.info("\n[4] Running GRS filter (frozen params from training, full panel)...")

        result_raw = run_grs_filter(panel, qar_monthly, params_raw, release_lag)
        logger.info("  Raw: %d weeks, %d news items", result_raw.nowcast.notna().sum(), len(result_raw.news))

        if include_latent and params_latent is not None:
            result_latent = run_grs_filter(panel, qar_henderson, params_latent, release_lag)
            logger.info(
                "  Latent: %d weeks, %d news items",
                result_latent.nowcast.notna().sum(),
                len(result_latent.news),
            )

    # ------------------------------------------------------------------
    # 5. Compute metrics
    # ------------------------------------------------------------------
    logger.info("\n[5] Computing metrics...")

    def metrics_for_period(result, start=None, end=None, label=""):
        nc = result.nowcast
        tgt = result.target_step
        if start:
            nc = nc[nc.index >= start]
            tgt = tgt[tgt.index >= start]
        if end:
            nc = nc[nc.index <= end]
            tgt = tgt[tgt.index <= end]
        m = compute_metrics(nc, tgt, exclude_covid=True)
        logger.info("  %s: corr=%.3f, RMSE=%.2f, N=%d", label, m["correlation"] or 0, m["rmse"] or 0, m["n_obs"])
        return m

    in_sample_key = f"in_sample_2018_{train_end.year}"
    out_sample_key = f"out_of_sample_{eval_start.year}"
    in_sample_end = train_end.date().isoformat()
    out_sample_start = eval_start.date().isoformat()

    metrics = {
        "raw": {
            "full": metrics_for_period(result_raw, label="Raw full"),
            in_sample_key: metrics_for_period(
                result_raw, "2018-01-01", in_sample_end, f"Raw IS 2018-{train_end.year}"
            ),
            out_sample_key: metrics_for_period(
                result_raw, out_sample_start, None, f"Raw OOS {eval_start.year}+"
            ),
        }
    }
    if result_latent is not None:
        metrics["latent"] = {
            "full": metrics_for_period(result_latent, label="Latent full"),
            in_sample_key: metrics_for_period(
                result_latent, "2018-01-01", in_sample_end, f"Latent IS 2018-{train_end.year}"
            ),
            out_sample_key: metrics_for_period(
                result_latent, out_sample_start, None, f"Latent OOS {eval_start.year}+"
            ),
        }

    # ------------------------------------------------------------------
    # 6. News summary for recent weeks
    # ------------------------------------------------------------------
    logger.info("\n[6] Recent news (raw)...")
    recent_weeks = sorted(set(n.date for n in result_raw.news))[-8:]
    for week in recent_weeks:
        summary = summarize_news(result_raw.news, week)
        if summary["n_updates"] > 0:
            movers = ", ".join("%s=%+.2f" % (s, imp) for s, imp in summary["top_movers"][:3])
            logger.info(
                "  %s: revision=%+.3f (%d updates) - %s",
                week.date(),
                summary["total_revision"],
                summary["n_updates"],
                movers,
            )

    # ------------------------------------------------------------------
    # 7. Build dashboard JSON
    # ------------------------------------------------------------------
    logger.info("\n[7] Saving outputs...")

    def result_to_records(res: GRSResult) -> List[Dict]:
        records = []
        for week in res.nowcast.index:
            nc = res.nowcast.get(week)
            ts = res.target_step.get(week)
            is_oos = week >= eval_start
            records.append(
                {
                    "date": week.date().isoformat(),
                    "nowcast": None if (nc is None or (isinstance(nc, float) and math.isnan(nc))) else float(nc),
                    "target_step": None if (ts is None or (isinstance(ts, float) and math.isnan(ts))) else float(ts),
                    "period": "out_of_sample" if is_oos else "in_sample",
                }
            )
        return records

    pmi_transform_mode = str(grs_cfg.get("pmi_transform", "level_50_ma")).lower()
    pmi_ma_months = int(grs_cfg.get("pmi_ma_months", 3))
    if pmi_transform_mode in {"level_50", "level_minus_50", "level"}:
        pmi_handling = "Level - 50 (deviation from neutral), no smoothing. Flash arrives first, final updates."
    elif pmi_transform_mode in {"level_50_ma", "level_minus_50_ma", "level_ma"}:
        pmi_handling = (
            f"Level - 50 with trailing {max(1, pmi_ma_months)}-month moving average. "
            "Flash arrives first, final updates."
        )
    elif pmi_transform_mode in {"change_3m", "diff_3m"}:
        pmi_handling = "3-month change (legacy mode). Flash arrives first, final updates."
    else:
        pmi_handling = "Level - 50 with trailing 3-month moving average (fallback). Flash arrives first, final updates."

    dashboard = {
        "meta": {
            "model": model_name,
            "description": "Sequential Kalman filter with news-based updating",
            "generated": pd.Timestamp.now().isoformat(),
            "train_end": train_end.date().isoformat(),
            "eval_start": eval_start.date().isoformat(),
            "covid_excluded": "%s to %s" % (COVID_START.date(), COVID_END.date()),
            "pmi_handling": pmi_handling,
            "target_mode": target_mode,
            "target_series": target_name,
            "target_transform": target_transform,
            "target_release_lag_days": release_lag,
            "latent_enabled": result_latent is not None,
            "realtime_mode": realtime_mode,
            "true_vintage_history": true_vintage_history,
            "inputs": list(panel.columns),
            "params_raw": sanitize(params_raw.to_dict()),
            "params_latent": sanitize(params_latent.to_dict()) if params_latent is not None else None,
        },
        "metrics": sanitize(metrics),
        raw_dashboard_key: result_to_records(result_raw),
        "news_raw": sanitize(news_to_records(result_raw.news[-200:])),
    }
    if result_latent is not None:
        dashboard[latent_dashboard_key] = result_to_records(result_latent)
        dashboard["news_latent"] = sanitize(news_to_records(result_latent.news[-200:]))

    if target_mode == "e3_ip":
        weights_df = target_artifacts.get("weights", pd.DataFrame())
        latest_weights: Dict[str, Optional[float]] = {}
        if isinstance(weights_df, pd.DataFrame) and not weights_df.empty:
            valid_rows = weights_df.dropna(how="any")
            if not valid_rows.empty:
                latest_row = valid_rows.iloc[-1]
                latest_weights = {
                    str(col): (None if pd.isna(val) else float(val))
                    for col, val in latest_row.items()
                }
        dashboard["meta"]["e3_latest_weights"] = latest_weights

    out_path = paths["output_dir"] / dashboard_filename
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(sanitize(dashboard), f, indent=2, default=str)
    logger.info("Saved: %s", out_path)

    raw_df = pd.DataFrame(dashboard[raw_dashboard_key])
    raw_df.to_csv(paths["output_dir"] / raw_filename, index=False)
    if result_latent is not None:
        latent_df = pd.DataFrame(dashboard[latent_dashboard_key])
        latent_df.to_csv(paths["output_dir"] / latent_filename, index=False)

    logger.info("\n" + "=" * 70)
    logger.info("SUMMARY")
    logger.info("=" * 70)
    logger.info("Parameters estimated on: 2008 - %s (excl COVID)", train_end.date())
    logger.info("Out-of-sample period: %s onwards", eval_start.date())
    logger.info("")
    for variant in ["raw"] + (["latent"] if result_latent is not None else []):
        oos = metrics[variant][out_sample_key]
        ins = metrics[variant][in_sample_key]
        logger.info("%s:", variant.upper())
        logger.info(
            "  In-sample (2018-%d):  corr=%.3f  RMSE=%.2f  N=%d",
            train_end.year,
            ins.get("correlation") or 0,
            ins.get("rmse") or 0,
            ins.get("n_obs", 0),
        )
        logger.info(
            "  Out-of-sample (%d+): corr=%.3f  RMSE=%.2f  N=%d",
            eval_start.year,
            oos.get("correlation") or 0,
            oos.get("rmse") or 0,
            oos.get("n_obs", 0),
        )
    logger.info("=" * 70)
    logger.info("Done!")


if __name__ == "__main__":
    main()
