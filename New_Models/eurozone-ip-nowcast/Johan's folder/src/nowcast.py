from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.data_loader import REALTIME_MODES, DataLoader, VintageDataLoader
from src.data_panel import DataPanelBuilder
from src.db import VintageDB
from src.model import BridgeEquationModel, DFMModel, EquationSpec, MIDASModel
from src.release_lags import load_release_calendar, resolve_release_lags
from src.utils import confidence_interval


@dataclass
class NowcastResult:
    as_of: pd.Timestamp
    target_month: pd.Timestamp
    nowcast: float
    nowcast_se: float
    ci_low: float
    ci_high: float
    model_type: str
    equation_details: List[Dict[str, Any]]
    news: Optional[Dict[str, Any]] = None


class NowcastEngine:
    """Orchestrate data handling, estimation, and nowcasting."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        logger,
        use_vintage_db: bool = False,
        vintage_db: Optional[VintageDB] = None,
        mode: Optional[str] = None,
        csv_fallback_series: Optional[List[str]] = None,
    ) -> None:
        """
        Initialize the nowcast engine.
        
        Args:
            cfg: Configuration dictionary
            logger: Logger instance
            use_vintage_db: If True, use VintageDB for historical data queries
            vintage_db: Optional VintageDB instance. If None and use_vintage_db=True,
                       will create one from config path.
        """
        self.cfg = cfg
        self.logger = logger
        self.series_meta = cfg.get("series", {})
        self.target = cfg.get("target", {}).get("series")
        if not self.target:
            raise ValueError("config.target.series is required")

        paths = cfg["paths"]
        self.raw_dir = paths["raw_dir"]
        self.output_dir = paths["output_dir"]
        self.root_dir = paths["root_dir"]

        release_cfg = cfg.get("release_lags", {})
        default_lag = int(release_cfg.get("default_lag_days", 0))
        calendar = load_release_calendar(paths["release_calendar_path"])
        self.release_lags = resolve_release_lags(self.series_meta, calendar, default_lag)

        self.panel_builder = DataPanelBuilder(
            self.series_meta,
            self.release_lags,
            cfg.get("processing", {}),
            logger,
        )
        
        realtime_cfg = cfg.get("realtime", {}) or {}
        if mode is None and use_vintage_db:
            resolved_mode = "true_realtime"
        else:
            resolved_mode = str(mode or realtime_cfg.get("default_mode", "pseudo_realtime")).lower()
        if resolved_mode not in REALTIME_MODES:
            raise ValueError(f"Unknown realtime mode: {resolved_mode}")
        self.mode = resolved_mode
        self.csv_fallback_series = (
            csv_fallback_series
            if csv_fallback_series is not None
            else (realtime_cfg.get("csv_fallback_series", []) or [])
        )

        # Set up data loader (standard or vintage-aware)
        self.use_vintage_db = use_vintage_db
        self.vintage_db = vintage_db
        
        use_vintage = bool(cfg.get("vintage", {}).get("enabled", False)) or use_vintage_db
        if use_vintage:
            # Initialize vintage database if not provided
            if self.vintage_db is None:
                vintage_cfg = cfg.get("vintage", {})
                db_path = vintage_cfg.get("db_path", "data/vintages.db")
                if not Path(db_path).is_absolute():
                    db_path = self.root_dir / db_path
                self.vintage_db = VintageDB(db_path)
                self.logger.info("Using VintageDB: %s", db_path)
            
            self.data_loader = VintageDataLoader(
                self.raw_dir,
                self.vintage_db,
                logger,
                mode=self.mode,
                csv_fallback_series=self.csv_fallback_series,
                on_missing_vintage=realtime_cfg.get("on_missing_vintage", "raise"),
            )
        else:
            self.data_loader = DataLoader(self.raw_dir, logger)

    def build_panel(self, as_of: pd.Timestamp) -> pd.DataFrame:
        """
        Build the monthly data panel as of a specific date.
        
        If use_vintage_db is True, loads vintage data as it was known at as_of.
        Otherwise, loads current data and applies publication lag masking.
        
        Args:
            as_of: Date to build panel for (determines data availability)
            
        Returns:
            Monthly panel DataFrame with transformed series
        """
        # Pass as_of to data loader for vintage queries
        raw_series = self.data_loader.load_all(self.series_meta, as_of=as_of)
        panel = self.panel_builder.build(raw_series, as_of)
        return panel

    def run(self, as_of: pd.Timestamp, target_month: Optional[pd.Timestamp] = None) -> NowcastResult:
        as_of = pd.Timestamp(as_of).normalize()
        panel = self.build_panel(as_of)
        if panel.empty:
            raise ValueError("Monthly panel is empty. Check data inputs.")

        if target_month is None:
            target_month = self._select_target_month(panel)
        else:
            target_month = pd.Timestamp(target_month).to_period("M").to_timestamp("M")
            if target_month not in panel.index:
                raise ValueError(f"Requested target month not in panel: {target_month}")
        model = self._build_model()
        model.fit(panel)
        prediction = model.predict(panel, target_month)

        confidence_level = float(self.cfg.get("nowcast", {}).get("confidence_level", 0.68))
        ci_low, ci_high = confidence_interval(
            prediction.nowcast, prediction.nowcast_se, confidence_level
        )

        return NowcastResult(
            as_of=as_of,
            target_month=target_month,
            nowcast=prediction.nowcast,
            nowcast_se=prediction.nowcast_se,
            ci_low=ci_low,
            ci_high=ci_high,
            model_type=str(self.cfg.get("model", {}).get("type", "bridge")),
            equation_details=prediction.equation_predictions,
        )

    def save_vintage(self, result: NowcastResult, path: Optional[Path] = None) -> None:
        path = path or Path(self.cfg.get("nowcast", {}).get("vintages_path", "nowcast_vintages.csv"))
        if not path.is_absolute():
            path = self.root_dir / path

        record = {
            "as_of": result.as_of.date().isoformat(),
            "target_month": result.target_month.date().isoformat(),
            "nowcast": result.nowcast,
            "nowcast_se": result.nowcast_se,
            "ci_low": result.ci_low,
            "ci_high": result.ci_high,
            "model_type": result.model_type,
        }
        df = pd.DataFrame([record])
        df.to_csv(path, mode="a", header=not path.exists(), index=False)

    def backtest(
        self,
        start: str,
        end: str,
        step_days: int = 7,
        progress_callback: Optional[callable] = None,
    ) -> pd.DataFrame:
        """
        Run backtest over a date range.
        
        Args:
            start: Start date (YYYY-MM-DD)
            end: End date (YYYY-MM-DD)
            step_days: Days between backtest points
            progress_callback: Optional callback(current, total) for progress
            
        Returns:
            DataFrame with backtest results
        """
        dates = pd.date_range(start=start, end=end, freq=f"{step_days}D")
        rows: List[Dict[str, Any]] = []
        
        mode = self.mode
        if self.logger:
            self.logger.info(
                "Starting backtest: %s to %s (%d points, %s mode)",
                start, end, len(dates), mode
            )

        for i, as_of in enumerate(dates):
            try:
                result = self.run(as_of)
                rows.append(
                    {
                        "as_of": result.as_of.date().isoformat(),
                        "target_month": result.target_month.date().isoformat(),
                        "nowcast": result.nowcast,
                        "nowcast_se": result.nowcast_se,
                        "ci_low": result.ci_low,
                        "ci_high": result.ci_high,
                    }
                )
                if progress_callback:
                    progress_callback(i + 1, len(dates))
            except Exception as exc:
                if self.logger:
                    self.logger.warning("Backtest failed for %s: %s", as_of.date(), exc)

        if self.logger:
            self.logger.info("Backtest complete: %d successful predictions", len(rows))
        
        return pd.DataFrame(rows)

    def compute_news(self, as_of: pd.Timestamp, window_days: int = 7) -> Optional[Dict[str, Any]]:
        as_of = pd.Timestamp(as_of).normalize()
        prev_as_of = as_of - pd.Timedelta(days=int(window_days))

        panel_prev = self.build_panel(prev_as_of)
        panel_curr = self.build_panel(as_of)
        if panel_curr.empty:
            return None

        target_month = self._select_target_month(panel_curr)
        model = self._build_model()
        model.fit(panel_curr)

        if hasattr(model, "news_decomposition"):
            return model.news_decomposition(panel_prev, panel_curr, target_month)

        return None

    def _select_target_month(self, panel: pd.DataFrame) -> pd.Timestamp:
        if self.target not in panel.columns:
            raise ValueError(f"Target series not found in panel: {self.target}")

        missing = panel[self.target].isna()
        if missing.any():
            return panel.index[missing].max()
        return panel.index.max()

    def _build_model(self):
        model_cfg = self.cfg.get("model", {})
        model_type = str(model_cfg.get("type", "bridge")).lower()
        
        # Get COVID protection config
        covid_cfg = self.cfg.get("covid_handling", {})
        # Merge with estimation.covid_dummies if present
        if self.cfg.get("estimation", {}).get("covid_dummies"):
            covid_cfg["use_dummies"] = True

        if model_type == "bridge":
            equations = [EquationSpec.from_dict(e) for e in model_cfg.get("equations", [])]
            min_obs = int(self.cfg.get("estimation", {}).get("min_obs", 36))
            ar_lags = int(model_cfg.get("ar_lags", 1))
            max_nw = int(model_cfg.get("max_nw_lags", 3))
            return BridgeEquationModel(
                self.target, ar_lags, max_nw, min_obs, equations, self.logger,
                covid_cfg=covid_cfg
            )

        if model_type == "dfm":
            dfm_cfg = model_cfg.get("dfm", {})
            min_obs = int(dfm_cfg.get("min_obs", self.cfg.get("estimation", {}).get("min_obs", 36)))
            return DFMModel(
                target=self.target,
                k_factors=int(dfm_cfg.get("k_factors", 1)),
                factor_order=int(dfm_cfg.get("factor_order", 2)),
                error_cov_type=str(dfm_cfg.get("error_cov_type", "diagonal")),
                maxiter=int(dfm_cfg.get("maxiter", 200)),
                standardize=bool(dfm_cfg.get("standardize", True)),
                covid_cfg=covid_cfg,
                min_obs=min_obs,
                logger=self.logger,
            )

        if model_type == "midas":
            return MIDASModel()

        raise ValueError(f"Unknown model type: {model_type}")
