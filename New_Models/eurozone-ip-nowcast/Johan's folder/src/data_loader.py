from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from src.db import VintageDB


class DataLoader:
    """Load raw series from CSV or Excel files."""

    def __init__(self, raw_dir: Path, logger: logging.Logger | None = None) -> None:
        self.raw_dir = raw_dir
        self.logger = logger or logging.getLogger(__name__)

    def load_series(
        self,
        name: str,
        meta: Dict[str, Any],
        as_of: Optional[pd.Timestamp] = None,
    ) -> pd.Series:
        """Load a single series based on metadata."""
        file_path = Path(str(meta.get("file", "")))
        if not file_path.is_absolute():
            file_path = self.raw_dir / file_path

        if not file_path.exists():
            self.logger.warning("Missing file for %s: %s", name, file_path)
            return pd.Series(dtype=float, name=name)

        suffix = file_path.suffix.lower()
        if suffix in [".csv", ".txt"]:
            df = pd.read_csv(file_path)
        elif suffix in [".xlsx", ".xls"]:
            sheet = meta.get("sheet", 0)
            df = pd.read_excel(file_path, sheet_name=sheet)
        else:
            self.logger.error("Unsupported file type for %s: %s", name, suffix)
            return pd.Series(dtype=float, name=name)

        date_col = meta.get("date_col", "date")
        value_col = meta.get("value_col", "value")

        if date_col not in df.columns or value_col not in df.columns:
            # Backward-compatible fallback for known external files whose headers differ
            # from canonical `date`/`value` naming.
            if name == "TRUCK_TOLL" and "Date" in df.columns and "German_Tolls" in df.columns:
                self.logger.warning(
                    "%s: expected columns (%s,%s) missing; falling back to (Date,German_Tolls)",
                    name,
                    date_col,
                    value_col,
                )
                date_col = "Date"
                value_col = "German_Tolls"
            else:
                self.logger.error(
                    "Missing columns for %s: expected %s and %s", name, date_col, value_col
                )
                return pd.Series(dtype=float, name=name)

        raw_date_tail: List[str] = df[date_col].tail(5).astype(str).tolist()

        df = df[[date_col, value_col]].copy()
        dayfirst = bool(meta.get("dayfirst", False))
        date_format = meta.get("date_format")
        if date_format:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce", format=str(date_format))
        else:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=dayfirst)
        df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
        df = df.dropna(subset=[date_col])

        if as_of is None and not df.empty:
            today = pd.Timestamp.today().normalize()
            max_allowed = today + pd.Timedelta(days=30)
            max_date = pd.to_datetime(df[date_col], errors="coerce").max()
            if pd.notna(max_date) and max_date > max_allowed:
                parsed_tail = df[[date_col, value_col]].tail(5)
                raise ValueError(
                    f"{name}: parsed max date {pd.Timestamp(max_date).date().isoformat()} "
                    f"> today+30d ({max_allowed.date().isoformat()}). "
                    f"Possible date parsing issue. "
                    f"file={file_path} dayfirst={dayfirst} date_format={date_format!r} "
                    f"raw_tail_dates={raw_date_tail} "
                    f"parsed_tail=\n{parsed_tail.to_string(index=False)}"
                )

        series = pd.Series(df[value_col].values, index=df[date_col])
        series = series.sort_index()
        series.name = name
        
        # Apply exclude_dates if specified (set those dates to NaN)
        exclude_dates = meta.get("exclude_dates", [])
        if exclude_dates:
            for excl in exclude_dates:
                start = pd.Timestamp(excl.get("start"))
                end = pd.Timestamp(excl.get("end"))
                mask = (series.index >= start) & (series.index <= end)
                n_excluded = mask.sum()
                if n_excluded > 0:
                    series.loc[mask] = np.nan
                    self.logger.info(f"{name}: excluded {n_excluded} observations ({start.date()} to {end.date()})")
        
        return series

    def load_all(
        self, series_meta: Dict[str, Any], as_of: Optional[pd.Timestamp] = None
    ) -> Dict[str, pd.Series]:
        """Load all series defined in the config."""
        data: Dict[str, pd.Series] = {}
        for name, meta in series_meta.items():
            data[name] = self.load_series(name, meta, as_of=as_of)
        return data


REALTIME_MODES = {"true_realtime", "pseudo_realtime"}


class VintageDataLoader(DataLoader):
    """
    Data loader that uses VintageDB for historical vintage queries.
    
    For series with vintage data (IP series), loads the data as it was known
    at the as_of date. For other series (PMI, ESI), falls back to CSV loading
    with publication lag masking.
    
    This enables true real-time backtesting using historical data vintages.
    """
    
    # Series with vintage data available in VintageDB
    VINTAGE_SERIES = ["EZ_IP", "DE_IP", "FR_IP", "IT_IP", "ES_IP"]
    
    def __init__(
        self,
        raw_dir: Path,
        vintage_db: "VintageDB",
        logger: logging.Logger | None = None,
        vintage_series: Optional[List[str]] = None,
        mode: str = "pseudo_realtime",
        csv_fallback_series: Optional[List[str]] = None,
        on_missing_vintage: str = "raise",
    ) -> None:
        """
        Initialize the vintage-aware data loader.
        
        Args:
            raw_dir: Directory containing CSV files for non-vintage series
            vintage_db: VintageDB instance for as_of queries
            logger: Optional logger
            vintage_series: Override list of series to load from vintage DB
        """
        super().__init__(raw_dir, logger)
        self.vintage_db = vintage_db
        self.vintage_series = vintage_series or self.VINTAGE_SERIES
        self.mode = str(mode or "pseudo_realtime").lower()
        if self.mode not in REALTIME_MODES:
            raise ValueError(f"Unknown realtime mode: {self.mode}")
        self.csv_fallback_series = set(csv_fallback_series or [])
        self.on_missing_vintage = str(on_missing_vintage or "raise").lower()
        if self.on_missing_vintage not in ["raise", "skip"]:
            raise ValueError(f"Unknown on_missing_vintage policy: {self.on_missing_vintage}")
        self.provenance: Dict[str, Dict[str, Any]] = {}

    def _csv_fallback_allowed(self, name: str, as_of: Optional[pd.Timestamp]) -> bool:
        if as_of is None:
            return True
        return name in self.csv_fallback_series

    def _record_provenance(
        self,
        name: str,
        prov: Dict[str, Any],
        series: pd.Series,
        cutoff_date: Optional[pd.Timestamp] = None,
        lag_days: Optional[int] = None,
    ) -> None:
        prov["lag_days"] = lag_days if lag_days is not None else prov.get("lag_days")
        prov["cutoff_date"] = (
            cutoff_date.date().isoformat() if cutoff_date is not None else prov.get("cutoff_date", "")
        )
        # Use only non-NaN values for max_date check (release lag masking may leave NaN tails)
        valid_series = series.dropna() if series is not None else pd.Series(dtype=float)
        if valid_series.empty:
            prov["max_date_used"] = ""
            prov["n_obs_used"] = 0
        else:
            max_date = pd.Timestamp(valid_series.index.max())
            prov["max_date_used"] = max_date.date().isoformat()
            prov["n_obs_used"] = int(len(valid_series))
            if cutoff_date is not None and max_date > cutoff_date:
                raise ValueError(
                    f"{name}: max_date_used {max_date.date().isoformat()} exceeds cutoff_date "
                    f"{cutoff_date.date().isoformat()} (lag_days={lag_days})"
                )
        self.provenance[name] = prov
    
    def load_series(
        self,
        name: str,
        meta: Dict[str, Any],
        as_of: Optional[pd.Timestamp] = None,
    ) -> pd.Series:
        """
        Load a series, using vintage data if available and as_of is specified.
        
        Args:
            name: Series identifier
            meta: Series metadata from config
            as_of: Optional date to query vintage data as-of
            
        Returns:
            Series with values as known at as_of (or latest if as_of is None)
        """
        prov: Dict[str, Any] = {
            "series_name": name,
            "source": "",
            "vintage_date_used": "",
            "as_of_applied": as_of is not None,
            "lag_days": None,
            "cutoff_date": "",
            "max_date_used": "",
            "n_obs_used": 0,
        }

        # Use vintage data if available and as_of is specified
        if as_of is not None and name in self.vintage_series:
            vintage_data = self.vintage_db.get_vintage(name, as_of)
            
            if not vintage_data.empty:
                # Align index to month-end for consistency with other series
                vintage_data.index = pd.to_datetime(vintage_data.index)
                vintage_data.name = name
                prov["source"] = "vintage_db"
                vintage_date = self.vintage_db.get_latest_vintage_date(name, as_of)
                prov["vintage_date_used"] = vintage_date or ""
                self.logger.debug(
                    "Loaded %s from vintage DB as of %s: %d observations",
                    name,
                    as_of.date(),
                    len(vintage_data),
                )
                self._record_provenance(name, prov, vintage_data)
                return vintage_data
            else:
                message = f"No vintage data found for {name} as of {as_of.date()}"
                if self.mode == "true_realtime":
                    if self.on_missing_vintage == "skip":
                        self.logger.warning("%s; skipping series (true_realtime)", message)
                        self._record_provenance(name, prov, pd.Series(dtype=float))
                        return pd.Series(dtype=float, name=name)
                    raise ValueError(f"{message}; true_realtime forbids CSV fallback")
                if not self._csv_fallback_allowed(name, as_of):
                    raise ValueError(f"{message}; CSV fallback not allowed for {name}")
                self.logger.warning("%s; falling back to CSV (pseudo_realtime)", message)
        
        if as_of is not None and name not in self.vintage_series:
            if not self._csv_fallback_allowed(name, as_of):
                raise ValueError(
                    f"CSV fallback not allowed for {name} as_of={as_of.date().isoformat()}"
                )

        # Fall back to CSV loading for non-vintage series
        series = super().load_series(name, meta, as_of=as_of)
        prov["source"] = "csv_fallback"
        
        # If as_of is provided, we MUST truncate data to avoid look-ahead bias
        # even for non-vintage series (simulating "pseudo-vintage" from CSV).
        # We use the release lag from metadata if available.
        if as_of is not None and not series.empty:
            lag_days = int(meta.get("release_lag_days", 0))
            
            # Filter: observation_date + lag <= as_of
            # i.e., observation_date <= as_of - lag
            cutoff_date = as_of - pd.Timedelta(days=lag_days)
            series = series.loc[series.index <= cutoff_date]
            self._record_provenance(name, prov, series, cutoff_date=cutoff_date, lag_days=lag_days)
            return series
            
        self._record_provenance(name, prov, series)
        return series
    
    def load_all(
        self, series_meta: Dict[str, Any], as_of: Optional[pd.Timestamp] = None
    ) -> Dict[str, pd.Series]:
        """
        Load all series, using vintage data where available.
        
        Args:
            series_meta: Dictionary of series configurations
            as_of: Optional date to query vintage data as-of
            
        Returns:
            Dictionary mapping series names to their data
        """
        data: Dict[str, pd.Series] = {}
        for name, meta in series_meta.items():
            data[name] = self.load_series(name, meta, as_of=as_of)
        return data
    
    def get_available_vintages(self, series_id: str) -> List[str]:
        """Get list of available vintage dates for a series."""
        return self.vintage_db.list_vintages(series_id)
    
    def has_vintage_data(self, series_id: str) -> bool:
        """Check if a series has vintage data in the database."""
        return series_id in self.vintage_series and len(
            self.vintage_db.list_vintages(series_id)
        ) > 0
