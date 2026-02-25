"""
VintageDB: Professional-grade SQLite database for real-time data management.

This module provides a complete vintage database implementation following
the schema and patterns outlined in the project's vintage_guide.md.

Features:
- Store data snapshots with vintage dates
- Retrieve data as it was known at any point in time (as_of queries)
- Track release types (flash, preliminary, final)
- Extract first-release series
- Analyze revision patterns and statistics
- Full audit trail for forecast reproducibility

Schema:
    series_vintages:
        series_id: Unique identifier for the series (e.g., 'EZ_IP')
        vintage_date: When this data snapshot was taken (publication date)
        observation_date: The period the value refers to (reference period)
        value: The numerical value
        release_type: Classification of release (first, preliminary, final)
        source: Data source identifier
"""
from __future__ import annotations

import sqlite3
import logging
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class VintageDB:
    """
    SQLite-based vintage database for storing and querying real-time data.
    
    Implements the professional vintage architecture with:
    - Vintage snapshots (data as known at a specific date)
    - Release type tracking (first, preliminary, final)
    - First-release extraction
    - Revision path analysis
    - Full audit trail
    
    Example:
        db = VintageDB("data/vintages.db")
        
        # Store today's snapshot
        db.store_vintage("EZ_IP", series, vintage_date=date.today())
        
        # Query data as it was known on a past date
        as_of_data = db.get_vintage("EZ_IP", as_of="2024-06-15")
        
        # Get first-release values only
        first_releases = db.get_first_release_series("EZ_IP")
        
        # Analyze revisions
        revision_stats = db.get_revision_statistics("EZ_IP")
    """
    
    # Release type classification
    RELEASE_TYPES = ("first", "preliminary", "final", "revised")
    
    def __init__(self, db_path: Union[str, Path]):
        """
        Initialize the vintage database.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
    
    def _init_db(self):
        """Initialize database schema with professional-grade structure."""
        with self.conn() as conn:
            # Main vintages table with release type tracking
            conn.execute("""
                CREATE TABLE IF NOT EXISTS series_vintages (
                    series_id TEXT NOT NULL,
                    vintage_date TEXT NOT NULL,
                    observation_date TEXT NOT NULL,
                    value REAL,
                    release_type TEXT DEFAULT 'unknown',
                    source TEXT DEFAULT 'eurostat',
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (series_id, vintage_date, observation_date)
                )
            """)
            
            # Index for efficient as_of queries
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_vintages_lookup 
                ON series_vintages (series_id, vintage_date)
            """)
            
            # Index for first-release queries
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_vintages_obs
                ON series_vintages (series_id, observation_date, vintage_date)
            """)
            
            # Metadata table for series information
            conn.execute("""
                CREATE TABLE IF NOT EXISTS series_metadata (
                    series_id TEXT PRIMARY KEY,
                    description TEXT,
                    frequency TEXT,
                    unit TEXT,
                    geo TEXT,
                    typical_release_lag_days INTEGER,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Forecast log table for audit trail
            conn.execute("""
                CREATE TABLE IF NOT EXISTS forecast_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    forecast_date TEXT NOT NULL,
                    target_period TEXT NOT NULL,
                    model_type TEXT,
                    nowcast_value REAL,
                    nowcast_se REAL,
                    ci_low REAL,
                    ci_high REAL,
                    inputs_hash TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
    
    @contextmanager
    def conn(self):
        """Context manager for database connections."""
        connection = sqlite3.connect(self.db_path)
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
    
    # ========================================================================
    # CORE VINTAGE STORAGE
    # ========================================================================
    
    def store_vintage(
        self,
        series_id: str,
        data: pd.Series,
        vintage_date: Optional[Union[str, date, pd.Timestamp]] = None,
        release_type: str = "unknown",
        source: str = "eurostat",
    ) -> int:
        """
        Store a vintage snapshot of a series.
        
        Args:
            series_id: Identifier for the series (e.g., 'EZ_IP')
            data: pandas Series with DatetimeIndex and numeric values
            vintage_date: Publication date for this data. Defaults to today.
            release_type: Classification ('first', 'preliminary', 'final')
            source: Data source identifier
            
        Returns:
            Number of records inserted
        """
        if vintage_date is None:
            vintage_date = date.today()
        
        vintage_str = pd.Timestamp(vintage_date).strftime("%Y-%m-%d")
        
        # Prepare records
        data = data.dropna()
        records = [
            (
                series_id,
                vintage_str,
                idx.strftime("%Y-%m-%d"),
                float(val),
                release_type,
                source,
            )
            for idx, val in data.items()
        ]
        
        if not records:
            return 0
        
        with self.conn() as conn:
            conn.executemany("""
                INSERT OR REPLACE INTO series_vintages 
                (series_id, vintage_date, observation_date, value, release_type, source)
                VALUES (?, ?, ?, ?, ?, ?)
            """, records)
        
        logger.debug(f"Stored {len(records)} records for {series_id} vintage {vintage_str}")
        return len(records)
    
    def store_vintage_matrix(
        self,
        series_id: str,
        matrix: pd.DataFrame,
        source: str = "eurostat",
    ) -> int:
        """
        Store a complete vintage matrix (all vintages at once).
        
        The matrix should have:
        - Index: observation_date (reference periods)
        - Columns: vintage_date (release dates)
        - Values: observed values
        
        Args:
            series_id: Series identifier
            matrix: Vintage matrix DataFrame
            source: Data source
            
        Returns:
            Total records inserted
        """
        if matrix.empty:
            return 0
        
        total_count = 0
        
        # Iterate over vintage columns
        for vintage_date in matrix.columns:
            vintage_str = pd.Timestamp(vintage_date).strftime("%Y-%m-%d")
            
            # Get values for this vintage
            vintage_data = matrix[vintage_date].dropna()
            
            if vintage_data.empty:
                continue
            
            # Classify release type based on position
            # First vintage for each observation is "first" release
            release_type = self._classify_release_type(
                series_id, vintage_date, vintage_data.index, matrix
            )
            
            records = [
                (
                    series_id,
                    vintage_str,
                    idx.strftime("%Y-%m-%d"),
                    float(val),
                    release_type.get(idx, "unknown"),
                    source,
                )
                for idx, val in vintage_data.items()
            ]
            
            with self.conn() as conn:
                conn.executemany("""
                    INSERT OR REPLACE INTO series_vintages 
                    (series_id, vintage_date, observation_date, value, release_type, source)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, records)
            
            total_count += len(records)
        
        logger.info(f"Stored vintage matrix for {series_id}: {total_count} total records")
        return total_count
    
    def _classify_release_type(
        self,
        series_id: str,
        vintage_date: pd.Timestamp,
        observation_dates: pd.DatetimeIndex,
        matrix: pd.DataFrame,
    ) -> Dict[pd.Timestamp, str]:
        """
        Classify release types for observations in a vintage.
        
        Logic:
        - If this is the earliest vintage containing an observation → 'first'
        - If 30-90 days after first release → 'preliminary'
        - If 90+ days after first release → 'final'
        """
        release_types = {}
        
        for obs_date in observation_dates:
            # Find all vintages that have this observation
            obs_row = matrix.loc[obs_date]
            valid_vintages = obs_row.dropna().index.sort_values()
            
            if len(valid_vintages) == 0:
                release_types[obs_date] = "unknown"
                continue
            
            earliest_vintage = valid_vintages[0]
            
            if vintage_date == earliest_vintage:
                release_types[obs_date] = "first"
            else:
                days_since_first = (vintage_date - earliest_vintage).days
                if days_since_first <= 30:
                    release_types[obs_date] = "first"  # Still considered first
                elif days_since_first <= 90:
                    release_types[obs_date] = "preliminary"
                else:
                    release_types[obs_date] = "final"
        
        return release_types
    
    # ========================================================================
    # VINTAGE RETRIEVAL
    # ========================================================================
    
    def get_vintage(
        self,
        series_id: str,
        as_of: Optional[Union[str, date, pd.Timestamp]] = None,
    ) -> pd.Series:
        """
        Retrieve data as it was known at a specific date.
        
        This is the core "as_of" query that simulates what information
        was available to a forecaster on a given date.
        
        Args:
            series_id: Series identifier
            as_of: The date to simulate. Defaults to today.
            
        Returns:
            Series with values as known on as_of date
        """
        if as_of is None:
            as_of = date.today()
        
        as_of_str = pd.Timestamp(as_of).strftime("%Y-%m-%d")
        
        # Get the most recent vintage <= as_of
        query = """
            SELECT observation_date, value
            FROM series_vintages
            WHERE series_id = ? 
              AND vintage_date = (
                  SELECT MAX(vintage_date)
                  FROM series_vintages
                  WHERE series_id = ? AND vintage_date <= ?
              )
            ORDER BY observation_date
        """
        
        with self.conn() as conn:
            rows = conn.execute(query, (series_id, series_id, as_of_str)).fetchall()
        
        if not rows:
            return pd.Series(dtype=float)
        
        index = pd.to_datetime([r[0] for r in rows])
        values = [r[1] for r in rows]
        
        return pd.Series(values, index=index, name=series_id)

    def get_latest_vintage_date(
        self,
        series_id: str,
        as_of: Optional[Union[str, date, pd.Timestamp]] = None,
    ) -> Optional[str]:
        """
        Return the latest vintage_date <= as_of for a series, or None if missing.
        """
        if as_of is None:
            as_of = date.today()
        as_of_str = pd.Timestamp(as_of).strftime("%Y-%m-%d")
        query = """
            SELECT MAX(vintage_date)
            FROM series_vintages
            WHERE series_id = ? AND vintage_date <= ?
        """
        with self.conn() as conn:
            row = conn.execute(query, (series_id, as_of_str)).fetchone()
        if not row or row[0] is None:
            return None
        return str(row[0])
    
    def get_vintage_matrix(
        self,
        series_id: str,
        start_obs: Optional[str] = None,
        end_obs: Optional[str] = None,
        start_vintage: Optional[str] = None,
        end_vintage: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Retrieve the full vintage matrix for a series.
        
        Returns:
            DataFrame with:
            - Index: observation_date
            - Columns: vintage_date
            - Values: observed values
        """
        query = """
            SELECT observation_date, vintage_date, value
            FROM series_vintages
            WHERE series_id = ?
        """
        params = [series_id]
        
        if start_obs:
            query += " AND observation_date >= ?"
            params.append(start_obs)
        if end_obs:
            query += " AND observation_date <= ?"
            params.append(end_obs)
        if start_vintage:
            query += " AND vintage_date >= ?"
            params.append(start_vintage)
        if end_vintage:
            query += " AND vintage_date <= ?"
            params.append(end_vintage)
        
        query += " ORDER BY observation_date, vintage_date"
        
        with self.conn() as conn:
            rows = conn.execute(query, params).fetchall()
        
        if not rows:
            return pd.DataFrame()
        
        # Build matrix
        df = pd.DataFrame(rows, columns=["observation_date", "vintage_date", "value"])
        df["observation_date"] = pd.to_datetime(df["observation_date"])
        df["vintage_date"] = pd.to_datetime(df["vintage_date"])
        
        matrix = df.pivot(
            index="observation_date",
            columns="vintage_date",
            values="value"
        )
        
        return matrix.sort_index(axis=0).sort_index(axis=1)
    
    # ========================================================================
    # FIRST-RELEASE EXTRACTION
    # ========================================================================
    
    def get_first_release_series(
        self,
        series_id: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Extract first-release values for all observations.
        
        For each observation period, returns the value from the earliest
        vintage where it appeared (the first publication).
        
        Args:
            series_id: Series identifier
            start_date: Filter observations from this date
            end_date: Filter observations to this date
            
        Returns:
            DataFrame with columns: observation_date, first_release_date, value
        """
        query = """
            SELECT 
                observation_date,
                MIN(vintage_date) as first_release_date,
                value
            FROM series_vintages
            WHERE series_id = ?
        """
        params = [series_id]
        
        if start_date:
            query += " AND observation_date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND observation_date <= ?"
            params.append(end_date)
        
        query += """
            GROUP BY observation_date
            HAVING vintage_date = MIN(vintage_date)
            ORDER BY observation_date
        """
        
        # More reliable approach: get first vintage per observation
        inner_query = """
            SELECT observation_date, MIN(vintage_date) as first_vintage
            FROM series_vintages
            WHERE series_id = ?
            GROUP BY observation_date
        """
        
        outer_query = f"""
            SELECT v.observation_date, v.vintage_date as first_release_date, v.value
            FROM series_vintages v
            INNER JOIN ({inner_query}) f
                ON v.observation_date = f.observation_date 
                AND v.vintage_date = f.first_vintage
                AND v.series_id = ?
            ORDER BY v.observation_date
        """
        
        with self.conn() as conn:
            rows = conn.execute(outer_query, (series_id, series_id)).fetchall()
        
        if not rows:
            return pd.DataFrame()
        
        df = pd.DataFrame(rows, columns=["observation_date", "first_release_date", "value"])
        df["observation_date"] = pd.to_datetime(df["observation_date"])
        df["first_release_date"] = pd.to_datetime(df["first_release_date"])
        
        return df
    
    def get_first_release_as_series(self, series_id: str) -> pd.Series:
        """
        Get first-release values as a simple Series.
        
        Returns:
            Series indexed by observation_date with first-release values
        """
        df = self.get_first_release_series(series_id)
        if df.empty:
            return pd.Series(dtype=float, name=f"{series_id}_first_release")
        
        series = pd.Series(
            df["value"].values,
            index=df["observation_date"],
            name=f"{series_id}_first_release"
        )
        return series
    
    # ========================================================================
    # REVISION ANALYSIS
    # ========================================================================
    
    def get_revision_path(
        self,
        series_id: str,
        observation_date: Union[str, pd.Timestamp],
    ) -> pd.Series:
        """
        Get the complete revision path for a specific observation.
        
        Shows how the value for a given reference period evolved
        across all available vintages.
        
        Args:
            series_id: Series identifier
            observation_date: The reference period to track
            
        Returns:
            Series indexed by vintage_date showing value evolution
        """
        obs_str = pd.Timestamp(observation_date).strftime("%Y-%m-%d")
        
        query = """
            SELECT vintage_date, value
            FROM series_vintages
            WHERE series_id = ? AND observation_date = ?
            ORDER BY vintage_date
        """
        
        with self.conn() as conn:
            rows = conn.execute(query, (series_id, obs_str)).fetchall()
        
        if not rows:
            return pd.Series(dtype=float)
        
        index = pd.to_datetime([r[0] for r in rows])
        values = [r[1] for r in rows]
        
        return pd.Series(values, index=index, name=f"revision_path_{obs_str}")
    
    def get_revision_statistics(
        self,
        series_id: str,
        final_lag_months: int = 12,
    ) -> pd.DataFrame:
        """
        Compute comprehensive revision statistics.
        
        For each observation, calculates:
        - First release value and date
        - Final value (after final_lag_months or latest)
        - Total revision magnitude
        - Number of revisions
        
        Also computes aggregate statistics accessible via DataFrame.attrs:
        - revision_rmse: Root mean squared revision
        - revision_mean: Mean revision (indicates systematic bias)
        - revision_std: Standard deviation of revisions
        
        Args:
            series_id: Series identifier
            final_lag_months: Months after which value is "final"
            
        Returns:
            DataFrame with revision statistics per observation
        """
        matrix = self.get_vintage_matrix(series_id)
        
        if matrix.empty:
            return pd.DataFrame()
        
        stats = []
        
        for obs_date in matrix.index:
            row = matrix.loc[obs_date].dropna()
            
            if len(row) < 1:
                continue
            
            vintages = row.index.sort_values()
            first_vintage = vintages[0]
            first_value = row[first_vintage]
            
            # Find final value
            final_cutoff = obs_date + pd.DateOffset(months=final_lag_months)
            later_vintages = vintages[vintages >= final_cutoff]
            
            if len(later_vintages) > 0:
                final_vintage = later_vintages[-1]
            else:
                final_vintage = vintages[-1]
            
            final_value = row[final_vintage]
            total_revision = final_value - first_value
            
            stats.append({
                "observation_date": obs_date,
                "first_release_date": first_vintage,
                "first_release_value": first_value,
                "final_vintage_date": final_vintage,
                "final_value": final_value,
                "total_revision": total_revision,
                "num_vintages": len(row),
                "revision_pct": (total_revision / first_value * 100) if first_value != 0 else np.nan,
            })
        
        if not stats:
            return pd.DataFrame()
        
        df = pd.DataFrame(stats)
        df.set_index("observation_date", inplace=True)
        
        # Compute aggregate statistics
        revisions = df["total_revision"].dropna()
        if len(revisions) > 0:
            df.attrs["revision_rmse"] = np.sqrt((revisions ** 2).mean())
            df.attrs["revision_mean"] = revisions.mean()
            df.attrs["revision_std"] = revisions.std()
            df.attrs["revision_mae"] = revisions.abs().mean()
        else:
            df.attrs["revision_rmse"] = np.nan
            df.attrs["revision_mean"] = np.nan
            df.attrs["revision_std"] = np.nan
            df.attrs["revision_mae"] = np.nan
        
        return df
    
    # ========================================================================
    # METADATA AND DISCOVERY
    # ========================================================================
    
    def list_series(self) -> List[str]:
        """List all available series IDs."""
        with self.conn() as conn:
            rows = conn.execute(
                "SELECT DISTINCT series_id FROM series_vintages"
            ).fetchall()
        return [r[0] for r in rows]
    
    def list_vintages(self, series_id: str) -> List[str]:
        """List available vintage dates for a series."""
        with self.conn() as conn:
            rows = conn.execute(
                "SELECT DISTINCT vintage_date FROM series_vintages "
                "WHERE series_id = ? ORDER BY vintage_date",
                (series_id,)
            ).fetchall()
        return [r[0] for r in rows]
    
    def get_series_info(self, series_id: str) -> Dict:
        """Get summary information about a series."""
        with self.conn() as conn:
            # Count records
            count = conn.execute(
                "SELECT COUNT(*) FROM series_vintages WHERE series_id = ?",
                (series_id,)
            ).fetchone()[0]
            
            # Date ranges
            dates = conn.execute("""
                SELECT 
                    MIN(observation_date), MAX(observation_date),
                    MIN(vintage_date), MAX(vintage_date),
                    COUNT(DISTINCT vintage_date)
                FROM series_vintages WHERE series_id = ?
            """, (series_id,)).fetchone()
            
            # Release type distribution
            types = conn.execute("""
                SELECT release_type, COUNT(*) 
                FROM series_vintages 
                WHERE series_id = ?
                GROUP BY release_type
            """, (series_id,)).fetchall()
        
        return {
            "series_id": series_id,
            "total_records": count,
            "observation_range": (dates[0], dates[1]),
            "vintage_range": (dates[2], dates[3]),
            "num_vintages": dates[4],
            "release_types": dict(types),
        }
    
    def update_series_metadata(
        self,
        series_id: str,
        description: Optional[str] = None,
        frequency: Optional[str] = None,
        unit: Optional[str] = None,
        geo: Optional[str] = None,
        typical_release_lag_days: Optional[int] = None,
    ):
        """Update metadata for a series."""
        with self.conn() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO series_metadata 
                (series_id, description, frequency, unit, geo, typical_release_lag_days)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (series_id, description, frequency, unit, geo, typical_release_lag_days))
    
    # ========================================================================
    # FORECAST LOGGING (Audit Trail)
    # ========================================================================
    
    def log_forecast(
        self,
        forecast_date: Union[str, date],
        target_period: Union[str, date],
        nowcast_value: float,
        nowcast_se: Optional[float] = None,
        ci_low: Optional[float] = None,
        ci_high: Optional[float] = None,
        model_type: Optional[str] = None,
        inputs_hash: Optional[str] = None,
    ):
        """
        Log a forecast for audit trail and reproducibility.
        
        Args:
            forecast_date: When the forecast was made
            target_period: The period being forecast
            nowcast_value: Point forecast
            nowcast_se: Standard error
            ci_low: Confidence interval lower bound
            ci_high: Confidence interval upper bound
            model_type: Model identifier
            inputs_hash: Hash of input data for reproducibility
        """
        forecast_str = pd.Timestamp(forecast_date).strftime("%Y-%m-%d")
        target_str = pd.Timestamp(target_period).strftime("%Y-%m-%d")
        
        with self.conn() as conn:
            conn.execute("""
                INSERT INTO forecast_log 
                (forecast_date, target_period, model_type, nowcast_value, 
                 nowcast_se, ci_low, ci_high, inputs_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (forecast_str, target_str, model_type, nowcast_value,
                  nowcast_se, ci_low, ci_high, inputs_hash))
    
    def get_forecast_history(
        self,
        target_period: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Retrieve historical forecasts.
        
        Args:
            target_period: Filter by specific target period
            start_date: Filter forecasts from this date
            end_date: Filter forecasts to this date
            
        Returns:
            DataFrame with forecast history
        """
        query = "SELECT * FROM forecast_log WHERE 1=1"
        params = []
        
        if target_period:
            query += " AND target_period = ?"
            params.append(target_period)
        if start_date:
            query += " AND forecast_date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND forecast_date <= ?"
            params.append(end_date)
        
        query += " ORDER BY forecast_date"
        
        with self.conn() as conn:
            df = pd.read_sql_query(query, conn, params=params)
        
        if not df.empty:
            df["forecast_date"] = pd.to_datetime(df["forecast_date"])
            df["target_period"] = pd.to_datetime(df["target_period"])
        
        return df
