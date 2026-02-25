"""
Eurostat API Client for fetching vintage (real-time) data.

Supports two data access patterns:
1. Standard datasets (sts_inpr_m) - Latest values only, snapshot on fetch date
2. Vintage datasets (ei_is_m_vtg, ei_is_m_vtgfix) - Full revision history with RELEASE dimension

The vintage datasets contain a dedicated dimension for publication/release date,
allowing reconstruction of the complete vintage matrix for backtesting.

References:
- Eurostat SDMX 2.1 API: https://wikis.ec.europa.eu/display/EUROSTATHELP/API+SDMX+2.1
- Euro-indicators vintage datasets: ei_is_m_vtg, ei_is_m_vtgfix
"""
from __future__ import annotations

import logging
import requests
from datetime import datetime, date
from typing import Any, Dict, List, Optional, Tuple, Union
from io import StringIO
import xml.etree.ElementTree as ET

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# Try to import the eurostat package for standard dataset access
try:
    import eurostat
    HAS_EUROSTAT_PKG = True
except ImportError:
    HAS_EUROSTAT_PKG = False
    logger.warning("eurostat package not installed. Install with: pip install eurostat")


# ============================================================================
# VINTAGE DATASET CONFIGURATIONS
# ============================================================================

# Eurostat Real-Time Database datasets with RELEASE dimension
VINTAGE_DATASETS = {
    "ei_is_m_vtg": {
        "description": "Industrial production - monthly data (vintages)",
        "has_release_dim": True,
        "release_dim_name": "release",  # or TIME_RELE depending on API version
        "indicators": {
            "PROD": "Industrial production index",
        },
    },
    "ei_is_m_vtgfix": {
        "description": "Industrial production - monthly data (vintages, fixed composition)",
        "has_release_dim": True,
        "release_dim_name": "release",
        "indicators": {
            "PROD": "Industrial production index",
        },
    },
}

# Standard datasets (latest-only, no vintage dimension)
STANDARD_DATASETS = {
    "sts_inpr_m": {
        "description": "Industrial production - monthly data",
        "has_release_dim": False,
    },
    "ei_bssi_m_r2": {
        "description": "Economic sentiment indicator",
        "has_release_dim": False,
    },
}


class EurostatVintageClient:
    """
    Professional-grade client for fetching Eurostat vintage (real-time) data.
    
    Supports:
    - Full vintage matrix retrieval (all releases for all reference periods)
    - First-release extraction (earliest vintage per reference month)
    - Revision path analysis (track how values change over time)
    - Standard snapshot fetching (for series without vintage datasets)
    
    The vintage matrix is structured as:
    - Rows: Reference periods (the month the data refers to)
    - Columns: Release dates (when the value was published)
    """
    
    # Eurostat API base URL
    BASE_URL = "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1"
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/vnd.sdmx.data+csv;version=1.0.0",
            "User-Agent": "EurostatVintageClient/1.0"
        })
        self._sdmx_dimension_cache: Dict[str, List[str]] = {}

    def _sdmx_dimension_order(self, dataset: str) -> List[str]:
        """
        Return the ordered list of non-time dimensions for a given SDMX dataset.

        Eurostat SDMX 2.1 data queries require a dot-separated key whose order
        matches the dataset's DimensionList (excluding TIME_PERIOD).
        """
        cache_key = dataset.strip()
        if cache_key in self._sdmx_dimension_cache:
            return self._sdmx_dimension_cache[cache_key]

        url = f"{self.BASE_URL}/datastructure/ESTAT/{dataset}/1.0"
        response = self.session.get(
            url,
            timeout=60,
            headers={"Accept": "application/vnd.sdmx.structure+xml;version=2.1"},
        )
        response.raise_for_status()

        root = ET.fromstring(response.text)
        ns = {
            "m": "http://www.sdmx.org/resources/sdmxml/schemas/v2_1/message",
            "s": "http://www.sdmx.org/resources/sdmxml/schemas/v2_1/structure",
            "c": "http://www.sdmx.org/resources/sdmxml/schemas/v2_1/common",
        }
        dim_list = root.find(".//s:DataStructureComponents/s:DimensionList", ns)
        if dim_list is None:
            raise ValueError(f"Could not locate DimensionList for dataset '{dataset}'")

        dims: List[Tuple[int, str]] = []
        for child in list(dim_list):
            local_tag = child.tag.split("}")[-1]
            if local_tag != "Dimension":
                continue
            dim_id = child.get("id")
            if not dim_id:
                continue
            pos_raw = child.get("position", "0")
            try:
                pos = int(pos_raw)
            except ValueError:
                pos = 0
            dims.append((pos, dim_id))

        dims.sort(key=lambda x: x[0])
        order = [dim_id for _, dim_id in dims]
        if not order:
            raise ValueError(f"No non-time dimensions found for dataset '{dataset}'")

        self._sdmx_dimension_cache[cache_key] = order
        return order

    def _sdmx_build_key(self, dataset: str, dim_values: Dict[str, Optional[str]]) -> str:
        """
        Build the SDMX data key for a dataset, using empty segments as wildcards.
        """
        order = self._sdmx_dimension_order(dataset)
        parts: List[str] = []
        for dim_id in order:
            val = dim_values.get(dim_id)
            parts.append("" if val is None else str(val))
        return ".".join(parts)
    
    # ========================================================================
    # VINTAGE DATA FETCHING (Primary Methods)
    # ========================================================================
    
    def fetch_vintage_matrix(
        self,
        dataset: str = "ei_is_m_vtg",
        freq: str = "M",
        geo: str = "EA",
        s_adj: str = "SCA",
        nace_r2: str = "B-D",
        unit: str = "I21",
        revdate: Optional[str] = None,
        start_period: Optional[str] = None,
        end_period: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Fetch the full vintage matrix for a series.
        
        Returns a DataFrame where:
        - Index: Reference period (observation_date)
        - Columns: Release dates (vintage_date)
        - Values: The value as published on that release date
        
        This is the core method for professional-grade vintage analysis.
        
        Notes:
            For Eurostat's industrial production RTD datasets:
              - The release/vintage dimension is named `revdate`.
              - The industry aggregate is carried via `nace_r2` (e.g., B-D).
              - The Euro area aggregate is often `EA` (not `EA20`).

        Args:
            dataset: Vintage dataset code (e.g., ei_is_m_vtg or ei_is_m_vtgfix)
            freq: Frequency code (typically M)
            geo: Geographic area (e.g., EA, DE, FR, IT, ES)
            s_adj: Seasonal adjustment (SCA, SA, NSA)
            nace_r2: NACE aggregate (e.g., B-D)
            unit: Unit code (I21 for Index 2021=100, I15 for 2015=100)
            revdate: Optional release-date filter; None pulls all vintages
            start_period: Start period filter (YYYY-MM)
            end_period: End period filter (YYYY-MM)
            
        Returns:
            DataFrame with vintage matrix structure
        """
        self.logger.info(f"Fetching vintage matrix from {dataset} for {geo}")

        dim_values: Dict[str, Optional[str]] = {
            "freq": freq,
            "revdate": revdate,  # None -> wildcard (all release dates)
            "s_adj": s_adj,
            "nace_r2": nace_r2,
            "unit": unit,
            "geo": geo,
        }
        key = self._sdmx_build_key(dataset, dim_values)
        url = f"{self.BASE_URL}/data/{dataset}/{key}"

        params: Dict[str, str] = {"format": "SDMX-CSV", "compressed": "false"}
        if start_period:
            params["startPeriod"] = start_period
        if end_period:
            params["endPeriod"] = end_period

        self.logger.debug("Request URL: %s", url)
        
        try:
            response = self.session.get(url, params=params, timeout=120)
            response.raise_for_status()
            
            # Parse SDMX-CSV response
            df = pd.read_csv(StringIO(response.text))
            
            if df.empty:
                self.logger.warning(f"No data returned from {dataset}")
                return pd.DataFrame()
            
            self.logger.info(f"Retrieved {len(df)} rows from {dataset}")
            self.logger.debug(f"Columns: {df.columns.tolist()}")
            
            # Convert to vintage matrix format
            return self._to_vintage_matrix(df)
            
        except requests.exceptions.HTTPError as e:
            self.logger.error("HTTP error fetching %s: %s", dataset, e)
            return pd.DataFrame()
        except Exception as e:
            self.logger.error(f"Error fetching vintage matrix: {e}", exc_info=True)
            return pd.DataFrame()
    
    def _to_vintage_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Convert raw SDMX response to vintage matrix format.
        
        The response typically has columns like:
        - TIME_PERIOD: Reference period (the month data refers to)
        - RELEASE or TIME_RELE: Publication date (the vintage date)
        - OBS_VALUE: The observed value
        """
        # Identify the release/vintage dimension
        release_col = None
        for candidate in [
            "RELEASE",
            "TIME_RELE",
            "REVDATE",
            "revdate",
            "release",
            "VINTAGE",
            "vintage",
        ]:
            if candidate in df.columns:
                release_col = candidate
                break
        
        # Identify time period column
        time_col = None
        for candidate in ["TIME_PERIOD", "time", "TIME"]:
            if candidate in df.columns:
                time_col = candidate
                break
        
        # Identify value column
        value_col = None
        for candidate in ["OBS_VALUE", "value", "Value"]:
            if candidate in df.columns:
                value_col = candidate
                break
        
        if not all([time_col, value_col]):
            self.logger.error(f"Could not identify required columns. Found: {df.columns.tolist()}")
            return pd.DataFrame()
        
        if release_col is None:
            # No vintage dimension - this is a standard dataset
            self.logger.warning("No RELEASE dimension found - returning single-vintage format")
            # Treat current date as the only vintage
            today = date.today().isoformat()
            df["_vintage"] = today
            release_col = "_vintage"
        
        # Pivot to vintage matrix
        try:
            matrix = df.pivot_table(
                index=time_col,
                columns=release_col,
                values=value_col,
                aggfunc="first"  # In case of duplicates
            )
            
            # Convert index to datetime
            matrix.index = pd.to_datetime(matrix.index)
            matrix.index.name = "observation_date"
            
            # Convert columns to datetime if possible
            try:
                matrix.columns = pd.to_datetime(matrix.columns)
                matrix.columns.name = "vintage_date"
            except:
                self.logger.warning("Could not parse vintage dates as datetime")
            
            # Sort by observation date and vintage date
            matrix = matrix.sort_index(axis=0).sort_index(axis=1)
            
            self.logger.info(f"Built vintage matrix: {matrix.shape[0]} periods x {matrix.shape[1]} vintages")
            return matrix
            
        except Exception as e:
            self.logger.error(f"Error building vintage matrix: {e}", exc_info=True)
            return pd.DataFrame()
    
    def _fetch_vintage_fallback(
        self,
        dataset: str,
        geo: str,
        indic: str,
        s_adj: str,
        unit: str,
        start_period: Optional[str],
    ) -> pd.DataFrame:
        """
        Fallback method using eurostat package if direct API fails.
        """
        if not HAS_EUROSTAT_PKG:
            self.logger.error("Fallback not available: eurostat package not installed")
            return pd.DataFrame()
        
        self.logger.info(f"Attempting fallback fetch via eurostat package for {dataset}")
        
        try:
            filter_pars = {}
            if geo:
                filter_pars["GEO"] = geo
            if indic:
                filter_pars["INDIC"] = indic
            if s_adj:
                filter_pars["S_ADJ"] = s_adj
            if unit:
                filter_pars["UNIT"] = unit
            
            df = eurostat.get_data_df(dataset.lower(), filter_pars=filter_pars)
            
            if df is None or df.empty:
                self.logger.warning(f"No data from eurostat package for {dataset}")
                return pd.DataFrame()
            
            self.logger.info(f"Retrieved DataFrame with shape {df.shape}")
            return self._eurostat_pkg_to_vintage_matrix(df)
            
        except Exception as e:
            self.logger.error(f"Fallback fetch failed: {e}", exc_info=True)
            return pd.DataFrame()
    
    def _eurostat_pkg_to_vintage_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert eurostat package DataFrame to vintage matrix."""
        # The eurostat package returns wide format with time columns
        # Identify dimension vs time columns
        time_cols = [col for col in df.columns if self._is_time_col(col)]
        dim_cols = [col for col in df.columns if col not in time_cols]
        
        if not time_cols:
            self.logger.error("No time columns found in eurostat package response")
            return pd.DataFrame()
        
        # Check if there's a RELEASE dimension among dim_cols
        release_col = None
        for col in dim_cols:
            if "RELEASE" in col.upper() or "VINTAGE" in col.upper():
                release_col = col
                break
        
        if release_col:
            # Has vintage dimension - need to reshape
            self.logger.info(f"Found release dimension: {release_col}")
            # Melt time columns, then pivot on release
            id_vars = dim_cols
            value_vars = time_cols
            
            melted = df.melt(id_vars=id_vars, value_vars=value_vars, 
                            var_name="TIME_PERIOD", value_name="OBS_VALUE")
            
            # Now pivot with release as columns
            matrix = melted.pivot_table(
                index="TIME_PERIOD",
                columns=release_col,
                values="OBS_VALUE",
                aggfunc="first"
            )
            matrix.index = pd.to_datetime(matrix.index)
            matrix.index.name = "observation_date"
            matrix.columns.name = "vintage_date"
            return matrix.sort_index(axis=0).sort_index(axis=1)
        else:
            # No vintage dimension - single vintage (today)
            self.logger.warning("No RELEASE dimension - treating as single vintage")
            today = pd.Timestamp.today().normalize()
            
            # Take first row if multiple (already filtered)
            if len(df) > 1:
                df = df.iloc[[0]]
            
            # Build single-column vintage matrix
            row = df.iloc[0]
            series_data = {}
            for col in time_cols:
                val = row[col]
                if pd.notna(val):
                    try:
                        series_data[pd.to_datetime(col)] = float(val)
                    except:
                        pass
            
            if not series_data:
                return pd.DataFrame()
            
            matrix = pd.DataFrame({today: series_data})
            matrix.index.name = "observation_date"
            matrix.columns.name = "vintage_date"
            return matrix.sort_index()
    
    def _is_time_col(self, col: str) -> bool:
        """Check if column name is a time period."""
        if not isinstance(col, str):
            return False
        try:
            test_str = col.replace("M", "-").replace("Q", "-")
            pd.to_datetime(test_str)
            return True
        except:
            return False
    
    # ========================================================================
    # FIRST-RELEASE AND REVISION EXTRACTION
    # ========================================================================
    
    def get_first_release_series(self, vintage_matrix: pd.DataFrame) -> pd.Series:
        """
        Extract the first-release series from a vintage matrix.
        
        For each reference period, returns the value from the earliest
        available vintage (first publication).
        
        Args:
            vintage_matrix: DataFrame from fetch_vintage_matrix()
            
        Returns:
            Series with first-release values, indexed by observation_date
        """
        if vintage_matrix.empty:
            return pd.Series(dtype=float)
        
        first_releases = {}
        for obs_date in vintage_matrix.index:
            row = vintage_matrix.loc[obs_date]
            # Find earliest non-NaN value
            valid_values = row.dropna()
            if not valid_values.empty:
                earliest_vintage = valid_values.index.min()
                first_releases[obs_date] = valid_values[earliest_vintage]
        
        series = pd.Series(first_releases, name="first_release")
        series.index.name = "observation_date"
        return series.sort_index()
    
    def get_revision_path(
        self,
        vintage_matrix: pd.DataFrame,
        reference_period: Union[str, pd.Timestamp],
    ) -> pd.Series:
        """
        Get the revision path for a specific reference period.
        
        Shows how the value for a given month evolved across vintages.
        
        Args:
            vintage_matrix: DataFrame from fetch_vintage_matrix()
            reference_period: The observation month to track (e.g., "2024-01")
            
        Returns:
            Series indexed by vintage_date showing value evolution
        """
        ref_date = pd.to_datetime(reference_period)
        
        if ref_date not in vintage_matrix.index:
            self.logger.warning(f"Reference period {reference_period} not in matrix")
            return pd.Series(dtype=float)
        
        path = vintage_matrix.loc[ref_date].dropna()
        path.name = f"revision_path_{reference_period}"
        return path.sort_index()
    
    def compute_revision_statistics(
        self,
        vintage_matrix: pd.DataFrame,
        final_lag_months: int = 12,
    ) -> pd.DataFrame:
        """
        Compute revision statistics for the vintage matrix.
        
        Calculates:
        - First release value
        - Final value (latest vintage or value after final_lag_months)
        - Total revision (final - first)
        - Revision RMSE
        - Mean revision (bias indicator)
        
        Args:
            vintage_matrix: DataFrame from fetch_vintage_matrix()
            final_lag_months: Months after which value is considered "final"
            
        Returns:
            DataFrame with revision statistics per observation period
        """
        if vintage_matrix.empty:
            return pd.DataFrame()
        
        stats = []
        
        for obs_date in vintage_matrix.index:
            row = vintage_matrix.loc[obs_date].dropna()
            
            if len(row) < 2:
                continue
            
            first_vintage = row.index.min()
            first_value = row[first_vintage]
            
            # Find "final" value - either after final_lag_months or latest
            final_cutoff = obs_date + pd.DateOffset(months=final_lag_months)
            vintages_after_cutoff = row[row.index >= final_cutoff]
            
            if not vintages_after_cutoff.empty:
                final_value = vintages_after_cutoff.iloc[-1]
                final_vintage = vintages_after_cutoff.index[-1]
            else:
                final_value = row.iloc[-1]
                final_vintage = row.index[-1]
            
            total_revision = final_value - first_value
            
            stats.append({
                "observation_date": obs_date,
                "first_release_date": first_vintage,
                "first_release_value": first_value,
                "final_vintage_date": final_vintage,
                "final_value": final_value,
                "total_revision": total_revision,
                "num_vintages": len(row),
            })
        
        if not stats:
            return pd.DataFrame()
        
        df = pd.DataFrame(stats)
        df.set_index("observation_date", inplace=True)
        
        # Add aggregate statistics
        df.attrs["revision_rmse"] = np.sqrt((df["total_revision"] ** 2).mean())
        df.attrs["revision_mean"] = df["total_revision"].mean()
        df.attrs["revision_std"] = df["total_revision"].std()
        
        self.logger.info(
            f"Revision stats: RMSE={df.attrs['revision_rmse']:.4f}, "
            f"Mean={df.attrs['revision_mean']:.4f}, "
            f"Std={df.attrs['revision_std']:.4f}"
        )
        
        return df
    
    # ========================================================================
    # STANDARD DATASET FETCHING (Snapshot Mode)
    # ========================================================================
    
    def fetch_series(
        self,
        dataset: str,
        params: Dict[str, str],
        start_period: Optional[str] = None,
        end_period: Optional[str] = None,
    ) -> pd.Series:
        """
        Fetch a single time series from a standard (non-vintage) dataset.
        
        This method is for backward compatibility and daily snapshot collection.
        For vintage analysis, use fetch_vintage_matrix() instead.
        
        Args:
            dataset: Dataset code (e.g., 'sts_inpr_m')
            params: Filter parameters
            start_period: Start year (YYYY)
            end_period: End year (YYYY)
            
        Returns:
            Series with DatetimeIndex
        """
        if not HAS_EUROSTAT_PKG:
            self.logger.error("Cannot fetch: eurostat package not installed")
            return pd.Series(dtype=float)
        
        dataset_code = dataset.lower()
        self.logger.info(f"Fetching {dataset_code} with filters: {params}")
        
        try:
            filter_params = {k.upper(): v for k, v in params.items() if k.lower() != "freq"}
            df = eurostat.get_data_df(dataset_code, filter_pars=filter_params)
            
            if df is None or df.empty:
                self.logger.warning(f"No data returned for {dataset}")
                return pd.Series(dtype=float)
            
            self.logger.info(f"Retrieved DataFrame with shape {df.shape}")
            
            # Identify time and dimension columns
            time_cols = [col for col in df.columns if self._is_time_col(col)]
            dim_cols = [col for col in df.columns if col not in time_cols]
            
            if not time_cols:
                self.logger.error("No time columns found")
                return pd.Series(dtype=float)
            
            # Apply filters
            filtered_df = self._apply_filters(df, filter_params, dim_cols)
            
            if filtered_df.empty:
                return pd.Series(dtype=float)
            
            # Extract series from first matching row
            row = filtered_df.iloc[0]
            series_data = {}
            for col in time_cols:
                val = row[col]
                if pd.notna(val):
                    try:
                        series_data[col] = float(val)
                    except:
                        pass
            
            if not series_data:
                return pd.Series(dtype=float)
            
            series = pd.Series(series_data)
            series.index = pd.to_datetime(series.index)
            series = series.sort_index()
            
            # Apply date filters
            if start_period:
                series = series[series.index >= pd.to_datetime(start_period)]
            if end_period:
                series = series[series.index <= pd.to_datetime(end_period)]
            
            return series
            
        except Exception as e:
            self.logger.error(f"Error fetching {dataset}: {e}", exc_info=True)
            return pd.Series(dtype=float)
    
    def _apply_filters(
        self,
        df: pd.DataFrame,
        filter_params: Dict[str, str],
        dim_cols: List[str],
    ) -> pd.DataFrame:
        """Apply dimension filters to DataFrame."""
        # Build column mapping
        col_mapping = {}
        for col in dim_cols:
            col_clean = col.split("\\")[0].upper().replace("_", "")
            for key in filter_params.keys():
                key_clean = key.upper().replace("_", "")
                if key_clean in col_clean or col_clean in key_clean:
                    col_mapping[key.upper()] = col
                    break
        
        filtered_df = df.copy()
        
        for key, value in filter_params.items():
            key_upper = key.upper()
            col_name = col_mapping.get(key_upper)
            
            if col_name and col_name in filtered_df.columns:
                if key_upper == "GEO":
                    mask = filtered_df[col_name] == value
                    if not mask.any():
                        mask = filtered_df[col_name].str.upper() == value.upper()
                    if not mask.any() and value.startswith("EA"):
                        mask = filtered_df[col_name].str.upper().str.startswith("EA")
                    filtered_df = filtered_df[mask]
                else:
                    mask = filtered_df[col_name] == value
                    if mask.any():
                        filtered_df = filtered_df[mask]
        
        if len(filtered_df) > 1:
            self.logger.warning(f"Multiple series after filtering ({len(filtered_df)} rows)")
        
        return filtered_df
    
    # ========================================================================
    # METADATA AND DISCOVERY
    # ========================================================================
    
    def get_dataset_structure(self, dataset: str) -> Dict[str, Any]:
        """
        Fetch dataset structure definition (DSD) to discover dimensions.
        
        Args:
            dataset: Dataset code
            
        Returns:
            Dictionary with dimension information
        """
        url = f"{self.BASE_URL}/datastructure/ESTAT/DSD_{dataset}"
        
        try:
            response = self.session.get(url, timeout=60)
            response.raise_for_status()
            
            # Parse XML response (simplified)
            # In production, use proper SDMX parsing
            return {
                "dataset": dataset,
                "raw_response": response.text[:2000],  # First 2000 chars for inspection
                "status": "success"
            }
        except Exception as e:
            self.logger.error(f"Error fetching structure for {dataset}: {e}")
            return {"dataset": dataset, "error": str(e), "status": "failed"}
    
    def check_vintage_availability(self, dataset: str) -> bool:
        """
        Check if a dataset has vintage/release dimension available.
        
        Args:
            dataset: Dataset code to check
            
        Returns:
            True if vintage dimension exists
        """
        if dataset.lower() in [d.lower() for d in VINTAGE_DATASETS.keys()]:
            return True
        
        # Could also query metadata API to verify
        structure = self.get_dataset_structure(dataset)
        if structure.get("status") == "success":
            raw = structure.get("raw_response", "")
            # Look for RELEASE dimension indicators
            return any(kw in raw.upper() for kw in ["RELEASE", "VINTAGE", "TIME_RELE"])
        
        return False


# ============================================================================
# BACKWARD COMPATIBILITY ALIAS
# ============================================================================

# Alias for backward compatibility with existing code
EurostatClient = EurostatVintageClient
