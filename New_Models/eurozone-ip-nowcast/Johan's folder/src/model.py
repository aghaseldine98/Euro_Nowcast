from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.decomposition import PCA
from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor


# =============================================================================
# COVID NOISE PROTECTION
# =============================================================================
# Default COVID shock period (can be overridden via config)
COVID_START = pd.Timestamp("2020-03-01")
COVID_END = pd.Timestamp("2021-06-30")


def _get_covid_dummies(index: pd.Index) -> pd.DataFrame:
    """
    Generate pulse dummy variables for the peak COVID shock months.
    
    Professional models use pulse dummies for Mar-June 2020 to prevent
    extreme outliers from biasing the structural coefficients.
    """
    dummies = pd.DataFrame(0.0, index=index, columns=[
        "covid_2020_03", "covid_2020_04", "covid_2020_05", "covid_2020_06"
    ])
    
    # Map each month to its corresponding dummy
    month_map = {
        3: "covid_2020_03",
        4: "covid_2020_04",
        5: "covid_2020_05",
        6: "covid_2020_06"
    }
    
    for i, date in enumerate(index):
        if date.year == 2020 and date.month in month_map:
            dummies.iloc[i][month_map[date.month]] = 1.0
            
    return dummies


def exclude_covid_period(
    df: pd.DataFrame,
    covid_start: pd.Timestamp = COVID_START,
    covid_end: pd.Timestamp = COVID_END,
) -> pd.DataFrame:
    """
    Exclude COVID shock period from training data.
    
    Professional models (NY Fed, ECB, Bundesbank) exclude or downweight
    the COVID period because:
    1. Extreme values distort parameter estimates
    2. COVID dynamics are not representative of normal business cycles
    3. Including them inflates variance estimates
    
    Args:
        df: DataFrame with DatetimeIndex
        covid_start: Start of COVID shock period
        covid_end: End of COVID shock period
        
    Returns:
        DataFrame with COVID period rows removed
    """
    if df.empty or not isinstance(df.index, pd.DatetimeIndex):
        return df
    
    mask = (df.index < covid_start) | (df.index > covid_end)
    return df[mask]


def cap_prediction(value: float, cap: float = 10.0) -> float:
    """Cap extreme predictions (especially during volatile periods)."""
    return max(-cap, min(cap, value))


@dataclass
class PredictorSpec:
    series: str
    lag: int = 0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PredictorSpec":
        return cls(series=data["series"], lag=int(data.get("lag", 0)))


@dataclass
class EquationSpec:
    name: str
    predictors: List[PredictorSpec]
    weight: float = 1.0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EquationSpec":
        preds = [PredictorSpec.from_dict(p) for p in data.get("predictors", [])]
        return cls(name=data["name"], predictors=preds, weight=float(data.get("weight", 1.0)))


@dataclass
class EquationResult:
    spec: EquationSpec
    params: pd.Series
    cov: pd.DataFrame
    resid_std: float
    nobs: int
    x_columns: List[str]


@dataclass
class BridgePrediction:
    target_month: pd.Timestamp
    nowcast: float
    nowcast_se: float
    equation_predictions: List[Dict[str, Any]]


@dataclass
class DFMPrediction:
    target_month: pd.Timestamp
    nowcast: float
    nowcast_se: float
    equation_predictions: List[Dict[str, Any]]


class BridgeEquationModel:
    """Bridge equations with AR terms, HAC standard errors, and COVID protection."""

    def __init__(
        self,
        target: str,
        ar_lags: int,
        max_nw_lags: int,
        min_obs: int,
        equations: List[EquationSpec],
        logger=None,
        covid_cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.target = target
        self.ar_lags = int(ar_lags)
        self.max_nw_lags = int(max_nw_lags)
        self.min_obs = int(min_obs)
        self.equations = equations
        self.logger = logger
        self.results: Dict[str, EquationResult] = {}
        
        # COVID protection settings
        self.covid_cfg = covid_cfg or {}
        self.exclude_covid = self.covid_cfg.get("enabled", False)
        self.use_dummies = self.covid_cfg.get("use_dummies", True)
        self.covid_start = pd.Timestamp(self.covid_cfg.get("shock_start", "2020-03-01"))
        self.covid_end = pd.Timestamp(self.covid_cfg.get("shock_end", "2021-06-30"))
        self.prediction_cap = float(self.covid_cfg.get("prediction_cap", 10.0))

    def fit(self, panel: pd.DataFrame) -> Dict[str, EquationResult]:
        self.results = {}
        for spec in self.equations:
            y, X = _build_design_matrix(panel, self.target, spec.predictors, self.ar_lags)
            
            # COVID PROTECTION: Add pulse dummies
            if self.use_dummies:
                dummies = _get_covid_dummies(X.index)
                X = pd.concat([X, dummies], axis=1)
                
            df = pd.concat([y, X], axis=1).dropna()
            
            # COVID PROTECTION: Exclude shock period from training (alternative to dummies)
            if self.exclude_covid and not df.empty:
                df_pre_covid = len(df)
                df = exclude_covid_period(df, self.covid_start, self.covid_end)
                if self.logger and df_pre_covid != len(df):
                    self.logger.info(
                        "COVID protection: excluded %d observations from %s estimation",
                        df_pre_covid - len(df),
                        spec.name,
                    )

            if df.empty or len(df) < self.min_obs:
                if self.logger:
                    self.logger.warning(
                        "Skipping equation %s due to insufficient data (%d obs)",
                        spec.name,
                        len(df),
                    )
                continue

            y_clean = df[self.target]
            X_clean = df.drop(columns=[self.target])
            X_clean = sm.add_constant(X_clean, has_constant="add")

            res = sm.OLS(y_clean, X_clean).fit()
            max_nw = min(self.max_nw_lags, max(1, len(y_clean) - 1))
            robust = res.get_robustcov_results(cov_type="HAC", maxlags=max_nw)

            params = pd.Series(robust.params, index=X_clean.columns)
            cov = pd.DataFrame(robust.cov_params(), index=X_clean.columns, columns=X_clean.columns)

            self.results[spec.name] = EquationResult(
                spec=spec,
                params=params,
                cov=cov,
                resid_std=float(np.sqrt(res.scale)),
                nobs=int(res.nobs),
                x_columns=list(X_clean.columns),
            )

        return self.results

    def predict(self, panel: pd.DataFrame, target_month: pd.Timestamp) -> BridgePrediction:
        if not self.results:
            raise ValueError("Model is not fitted or no equations were estimated.")

        eq_preds: List[Dict[str, Any]] = []
        for name, result in self.results.items():
            x_row = _build_feature_row(
                panel, self.target, result.spec.predictors, self.ar_lags, target_month
            )
            if x_row is None:
                if self.logger:
                    self.logger.info("Skipping equation %s due to missing inputs", name)
                continue

            # COVID PROTECTION: Add dummies to feature row
            if self.use_dummies:
                dummies = _get_covid_dummies(pd.DatetimeIndex([target_month]))
                x_row = pd.concat([x_row, dummies.iloc[0]])

            x = sm.add_constant(x_row.to_frame().T, has_constant="add")
            x = x.reindex(columns=result.x_columns, fill_value=0.0)
            
            if x.isna().any(axis=None):
                if self.logger:
                    self.logger.info("Skipping equation %s due to NaNs in features", name)
                continue

            y_hat = float((x.values @ result.params.values).item())
            
            # COVID PROTECTION: Cap extreme predictions
            y_hat = cap_prediction(y_hat, self.prediction_cap)
            
            var = float((x.values @ result.cov.values @ x.values.T).item())
            se = float(np.sqrt(max(var + result.resid_std ** 2, 0.0)))

            eq_preds.append(
                {
                    "equation": name,
                    "nowcast": y_hat,
                    "se": se,
                    "weight": result.spec.weight,
                    "nobs": result.nobs,
                }
            )

        if not eq_preds:
            raise ValueError("No equation produced a nowcast for the target month.")

        weights = np.array([p["weight"] for p in eq_preds], dtype=float)
        if weights.sum() == 0:
            weights = np.ones_like(weights)
        weights = weights / weights.sum()

        nowcast = float(sum(w * p["nowcast"] for w, p in zip(weights, eq_preds)))
        nowcast_var = float(sum((w ** 2) * (p["se"] ** 2) for w, p in zip(weights, eq_preds)))
        nowcast_se = float(np.sqrt(max(nowcast_var, 0.0)))

        return BridgePrediction(
            target_month=target_month,
            nowcast=nowcast,
            nowcast_se=nowcast_se,
            equation_predictions=eq_preds,
        )

    def news_decomposition(
        self,
        panel_prev: pd.DataFrame,
        panel_curr: pd.DataFrame,
        target_month: pd.Timestamp,
    ) -> Dict[str, Dict[str, Any]]:
        news: Dict[str, Dict[str, Any]] = {}
        for name, result in self.results.items():
            x_prev = _build_feature_row(
                panel_prev, self.target, result.spec.predictors, self.ar_lags, target_month
            )
            x_curr = _build_feature_row(
                panel_curr, self.target, result.spec.predictors, self.ar_lags, target_month
            )
            if x_prev is None or x_curr is None:
                continue

            x_prev = sm.add_constant(x_prev.to_frame().T, has_constant="add")
            x_curr = sm.add_constant(x_curr.to_frame().T, has_constant="add")
            x_prev = x_prev.reindex(columns=result.x_columns)
            x_curr = x_curr.reindex(columns=result.x_columns)

            if x_prev.isna().any(axis=None) or x_curr.isna().any(axis=None):
                continue

            delta = (x_curr - x_prev).iloc[0]
            contrib = (result.params * delta).to_dict()
            total = float(np.nansum(list(contrib.values())))
            news[name] = {"total": total, "contributions": contrib}
        return news


class DFMModel:
    """Dynamic factor model with ragged-edge handling via Kalman filtering and COVID protection."""

    def __init__(
        self,
        target: str,
        k_factors: int = 1,
        factor_order: int = 2,
        error_cov_type: str = "diagonal",
        maxiter: int = 200,
        standardize: bool = True,
        min_obs: int = 36,
        logger=None,
        covid_cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.target = target
        self.k_factors = int(k_factors)
        self.factor_order = int(factor_order)
        self.error_cov_type = str(error_cov_type)
        self.maxiter = int(maxiter)
        self.standardize = bool(standardize)
        self.min_obs = int(min_obs)
        self.logger = logger
        self.model = None
        self.result = None
        self.means: Optional[pd.Series] = None
        self.stds: Optional[pd.Series] = None
        self.columns: List[str] = []
        self.index: Optional[pd.DatetimeIndex] = None
        
        # COVID protection settings
        self.covid_cfg = covid_cfg or {}
        self.exclude_covid = self.covid_cfg.get("enabled", False)
        self.covid_start = pd.Timestamp(self.covid_cfg.get("shock_start", "2020-03-01"))
        self.covid_end = pd.Timestamp(self.covid_cfg.get("shock_end", "2021-06-30"))

    def fit(self, panel: pd.DataFrame) -> None:
        if self.target not in panel.columns:
            raise KeyError(f"Target series not found: {self.target}")

        counts = panel.count()
        keep = counts[counts >= self.min_obs].index.tolist()
        if self.target not in keep:
            keep.append(self.target)
        endog = panel[keep].copy()
        
        # COVID PROTECTION: Add pulse dummies as exog
        exog = None
        if self.exclude_covid and self.covid_cfg.get("method") == "dummy":
            exog = _get_covid_dummies(endog.index)
        elif self.exclude_covid and self.covid_cfg.get("method") == "exclude":
            endog_pre_covid = len(endog)
            endog = exclude_covid_period(endog, self.covid_start, self.covid_end)
            if self.logger and endog_pre_covid != len(endog):
                self.logger.info(
                    "COVID protection (DFM): excluded %d observations from estimation",
                    endog_pre_covid - len(endog),
                )

        if endog.empty:
            raise ValueError("DFM endog panel is empty after filtering.")

        means = endog.mean(skipna=True)
        stds = endog.std(skipna=True)
        valid = stds.notna() & (stds != 0)
        if self.target not in valid.index or not valid[self.target]:
            raise ValueError("Target series has zero or undefined variance.")

        endog = endog.loc[:, valid]
        means = means[valid]
        stds = stds[valid]

        if self.standardize:
            endog = (endog - means) / stds
        else:
            means = pd.Series(0.0, index=endog.columns)
            stds = pd.Series(1.0, index=endog.columns)

        self.means = means
        self.stds = stds
        self.columns = list(endog.columns)
        self.index = endog.index

        self.model = DynamicFactor(
            endog,
            k_factors=self.k_factors,
            factor_order=self.factor_order,
            error_cov_type=self.error_cov_type,
            exog=exog,
        )
        self.result = self.model.fit(disp=False, maxiter=self.maxiter)

    def predict(self, panel: pd.DataFrame, target_month: pd.Timestamp) -> DFMPrediction:
        if self.result is None or self.means is None or self.stds is None:
            raise ValueError("DFM model is not fitted.")
        if self.target not in self.columns:
            raise KeyError(f"Target series not found in DFM columns: {self.target}")

        # COVID PROTECTION: Handle exog for prediction
        exog_pred = None
        if self.exclude_covid and self.covid_cfg.get("method") == "dummy":
            exog_pred = _get_covid_dummies(pd.DatetimeIndex([target_month]))

        pred = self.result.get_prediction(exog=exog_pred)
        pred_mean = pred.predicted_mean
        if target_month not in pred_mean.index:
            # If target_month not in index, it might be a future prediction
            # DynamicFactor.get_prediction handles this if start/end are provided
            pass
            
        target_idx = self.columns.index(self.target)
        std = float(self.stds[self.target])
        mean = float(self.means[self.target])
        
        # Get point forecast
        try:
            nowcast_std = float(pred_mean.loc[target_month, self.target])
        except KeyError:
            # Fallback for future target months
            nowcast_std = float(pred_mean.iloc[-1][self.target])
            
        nowcast = nowcast_std * std + mean
        
        # COVID PROTECTION: Cap extreme predictions
        nowcast = cap_prediction(nowcast, float(self.covid_cfg.get("prediction_cap", 10.0)))

        se = float("nan")
        if hasattr(pred, "var_pred_mean"):
            try:
                loc = pred_mean.index.get_loc(target_month)
                var = pred.var_pred_mean[loc, target_idx, target_idx]
            except (KeyError, IndexError):
                var = pred.var_pred_mean[-1, target_idx, target_idx]
                
            if var >= 0 and std > 0:
                se = float(np.sqrt(var) * std)

        eq_preds = [
            {
                "equation": "DFM",
                "nowcast": nowcast,
                "se": se,
                "weight": 1.0,
                "nobs": int(self.result.nobs),
                "k_factors": self.k_factors,
                "factor_order": self.factor_order,
            }
        ]

        return DFMPrediction(
            target_month=target_month,
            nowcast=nowcast,
            nowcast_se=se,
            equation_predictions=eq_preds,
        )


class MIDASModel:
    """
    U-MIDAS regression model for mixed-frequency data.
    Regresses low-frequency target on high-frequency lags directly.
    Supports bootstrap confidence intervals.
    """

    def __init__(
        self,
        target: str,
        high_freq_series: List[str],
        lags: int = 12,
        ar_lags: int = 1,
        bootstrap_samples: int = 0,
        logger=None,
    ) -> None:
        self.target = target
        self.high_freq_series = high_freq_series
        self.lags = int(lags)
        self.ar_lags = int(ar_lags)
        self.bootstrap_samples = int(bootstrap_samples)
        self.logger = logger
        self.model = None
        self.result = None
        self.params: Optional[pd.Series] = None
        self.cov: Optional[pd.DataFrame] = None
        self.resid: Optional[pd.Series] = None
        self.bootstrap_preds: List[float] = []

    def fit(self, panel: pd.DataFrame) -> None:
        if self.target not in panel.columns:
            raise KeyError(f"Target series not found: {self.target}")

        y, X = self._build_design_matrix(panel)
        df = pd.concat([y, X], axis=1).dropna()

        if df.empty:
            raise ValueError("MIDAS design matrix is empty after dropping NaNs.")

        y_clean = df[self.target]
        X_clean = df.drop(columns=[self.target])
        X_clean = sm.add_constant(X_clean, has_constant="add")

        self.model = sm.OLS(y_clean, X_clean)
        self.result = self.model.fit()
        self.params = self.result.params
        self.cov = self.result.cov_params()
        self.resid = self.result.resid

    def predict(self, panel: pd.DataFrame, target_month: pd.Timestamp) -> Dict[str, Any]:
        if self.result is None:
            raise ValueError("MIDAS model is not fitted.")

        # Build feature row for the target month
        x_row = self._build_feature_row(panel, target_month)
        if x_row is None:
            raise ValueError(f"Insufficient data to predict for {target_month}")

        x = sm.add_constant(x_row.to_frame().T, has_constant="add")
        # Ensure columns align with trained model
        x = x.reindex(columns=self.params.index, fill_value=0.0)

        # Point forecast
        y_hat = float((x.values @ self.params.values).item())

        # Standard Error (Analytic)
        # Variance of prediction = x * Cov * x' + residual_variance
        # Use robust HC3 or HAC if configured, but here standard OLS cov is used unless updated
        pred_var = float((x.values @ self.cov.values @ x.values.T).item())
        resid_var = float(self.result.scale)
        se = float(np.sqrt(pred_var + resid_var))

        # Bootstrap CIs if requested
        ci_low, ci_high = np.nan, np.nan
        if self.bootstrap_samples > 0 and self.resid is not None:
            sim_preds = []
            fitted = self.result.fittedvalues
            n = len(self.resid)

            for _ in range(self.bootstrap_samples):
                # Resample residuals
                boot_resid = np.random.choice(self.resid, size=n, replace=True)
                y_boot = fitted + boot_resid

                # Re-estimate model
                model_boot = sm.OLS(y_boot, self.model.exog).fit()

                # Predict
                pred_boot = float((x.values @ model_boot.params.values).item())
                sim_preds.append(pred_boot)

            self.bootstrap_preds = sim_preds
            ci_low = float(np.percentile(sim_preds, 16))  # ~ 1 SD
            ci_high = float(np.percentile(sim_preds, 84))

        return {
            "nowcast": y_hat,
            "se": se,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "model": "MIDAS",
        }

    def _build_design_matrix(self, panel: pd.DataFrame) -> Tuple[pd.Series, pd.DataFrame]:
        y = panel[self.target]
        X = pd.DataFrame(index=panel.index)

        # AR lags of target (monthly)
        # Note: panel is expected to be indexed by day or week, but target is monthly.
        # We assume target is expanded to weekly/daily or we resample.
        # Ideally, we work at the high-frequency index, and y is sparse (only end of month).

        # In this implementation, we assume panel is ALREADY aligned to the target frequency (Monthly)
        # OR we select only Monthly rows.
        # Strategy:
        # 1. Resample panel to Monthly (end of month)
        # 2. For each month T, predictors are:
        #    - AR(1): y_{T-1}
        #    - HF Lag k: X_{T - k_weeks} or X_{T_days - k_days}
        # For weekly factor -> monthly target, we just take specific lags from the weekly series relative to month end.

        # Convert panel index to periods to align safely
        if not isinstance(panel.index, pd.DatetimeIndex):
            raise ValueError("Panel index must be DatetimeIndex")

        # Identify target months (where y is not NaN)
        # We assume y is already monthly-sampled in the input panel for training
        valid_dates = y.dropna().index

        design_rows = []
        design_y = []

        for date in valid_dates:
            row = self._build_feature_row(panel, date)
            if row is not None:
                design_rows.append(row)
                design_y.append(y.loc[date])

        if not design_rows:
            return pd.Series(dtype=float), pd.DataFrame()

        X = pd.DataFrame(design_rows, index=valid_dates[: len(design_rows)])
        y_out = pd.Series(design_y, index=valid_dates[: len(design_rows)], name=self.target)

        return y_out, X

    def _build_feature_row(
        self, panel: pd.DataFrame, target_date: pd.Timestamp
    ) -> Optional[pd.Series]:
        # For U-MIDAS with Weekly regressors and Monthly target:
        # We take the Weekly values at [target_date, target_date - 1w, ..., target_date - kw]
        # This ignores the " ragged edge" nuances within the month for training (assumes complete history),
        # but correctly handles it for prediction if panel has the latest available data.

        row_dict = {}

        # 1. AR terms (Monthly lags)
        # We need y_{T-1}. In the panel, y might be sparse.
        # We look for the value at the previous month-end.
        target_series = panel[self.target]
        prev_month = target_date - pd.DateOffset(months=1)
        # Find nearest previous valid target observation
        # Simple approach: exact match on month-end
        lag_val = target_series.asof(prev_month)  # asof finds last valid
        if pd.isna(lag_val):
            return None  # Cannot build row without AR term

        for lag in range(1, self.ar_lags + 1):
            # For higher AR lags, go back further
            d = target_date - pd.DateOffset(months=lag)
            val = target_series.asof(d)
            if pd.isna(val):
                return None
            row_dict[f"{self.target}_ar{lag}"] = val

        # 2. High Frequency Lags
        # We assume the panel has the high-freq series filled at weekly/daily frequency.
        # We take `lags` snapshots backward from target_date.
        for series_name in self.high_freq_series:
            if series_name not in panel.columns:
                continue

            s = panel[series_name]
            # U-MIDAS: simple lags 0, 1, ..., K
            # We assume the input series is at the high frequency (e.g. Weekly).
            # We need to find the index locations.

            # Find the location of target_date in the index
            # If target_date (e.g. 31st) is not in weekly index (e.g. Sundays), we find the preceding week.
            loc_idx = s.index.searchsorted(target_date, side="right") - 1
            if loc_idx < 0:
                return None

            current_idx = loc_idx
            for k in range(self.lags):
                if current_idx - k < 0:
                    return None

                # Get value at lag k
                # Note: this assumes the panel index is regular high-freq.
                val = s.iloc[current_idx - k]
                if pd.isna(val):
                    return None
                row_dict[f"{series_name}_lag{k}"] = val

        return pd.Series(row_dict)

    def news_decomposition(
        self,
        panel_prev: pd.DataFrame,
        panel_curr: pd.DataFrame,
        target_month: pd.Timestamp,
    ) -> Dict[str, float]:
        """
        Decompose the change in forecast between two vintages.
        Forecast_{new} - Forecast_{old} = Sum(Weight_i * (Data_{new, i} - Data_{old, i}))
        """
        if self.params is None:
            return {}

        row_prev = self._build_feature_row(panel_prev, target_month)
        row_curr = self._build_feature_row(panel_curr, target_month)

        if row_prev is None or row_curr is None:
            return {}

        # Align with params
        x_prev = row_prev.reindex(self.params.index, fill_value=0.0)
        x_curr = row_curr.reindex(self.params.index, fill_value=0.0)

        # Constant term difference is 0, so ignore it or handle it
        # Delta = (x_curr - x_prev) * beta
        diff = x_curr - x_prev
        contribs = diff * self.params

        # We can group contributions by series if we want
        # e.g. sum all lags of "WeeklyFactor"
        grouped_contribs = {}
        for col, val in contribs.items():
            if col == "const":
                continue
            # Extract base series name (remove _lagX or _arX)
            if "_lag" in col:
                base = col.split("_lag")[0]
            elif "_ar" in col:
                base = col.split("_ar")[0]
            else:
                base = col

            grouped_contribs[base] = grouped_contribs.get(base, 0.0) + val

        return grouped_contribs


def _build_design_matrix(
    panel: pd.DataFrame,
    target: str,
    predictors: List[PredictorSpec],
    ar_lags: int,
) -> tuple[pd.Series, pd.DataFrame]:
    if target not in panel.columns:
        raise KeyError(f"Target series not found: {target}")

    y = panel[target]
    X = pd.DataFrame(index=panel.index)

    for lag in range(1, ar_lags + 1):
        X[f"{target}_lag{lag}"] = y.shift(lag)

    for spec in predictors:
        if spec.series not in panel.columns:
            raise KeyError(f"Predictor series not found: {spec.series}")
        X[f"{spec.series}_lag{spec.lag}"] = panel[spec.series].shift(spec.lag)

    return y, X


def _build_feature_row(
    panel: pd.DataFrame,
    target: str,
    predictors: List[PredictorSpec],
    ar_lags: int,
    target_month: pd.Timestamp,
) -> pd.Series | None:
    if target not in panel.columns or target_month not in panel.index:
        return None
    for spec in predictors:
        if spec.series not in panel.columns:
            return None

    row: Dict[str, float] = {}
    y = panel[target]

    for lag in range(1, ar_lags + 1):
        row[f"{target}_lag{lag}"] = y.shift(lag).loc[target_month]

    for spec in predictors:
        row[f"{spec.series}_lag{spec.lag}"] = panel[spec.series].shift(spec.lag).loc[target_month]

    series = pd.Series(row)
    if series.isna().any():
        return None
    return series


# --- Factor Extraction Helpers (Moved from weekly_index.py) ---


def pca_complete(panel: pd.DataFrame) -> Tuple[pd.Series, pd.Series, float]:
    df = panel.dropna()
    if df.empty:
        raise ValueError("No complete rows for PCA.")
    pca = PCA(n_components=1)
    factor_vals = pca.fit_transform(df.values).ravel()
    factor = pd.Series(factor_vals, index=df.index)
    loadings = pd.Series(pca.components_[0], index=df.columns)
    return factor, loadings, float(pca.explained_variance_ratio_[0])


def pca_em(
    panel: pd.DataFrame, n_factors: int, max_iter: int, tol: float
) -> Tuple[pd.Series, pd.Series, float]:
    X = panel.values.astype(float)
    mask = np.isnan(X)
    X_filled = X.copy()
    col_means = np.nanmean(X, axis=0)
    col_means = np.where(np.isnan(col_means), 0.0, col_means)
    X_filled[mask] = np.take(col_means, np.where(mask)[1])

    last = X_filled.copy()
    loadings = None
    factors = None

    for _ in range(max_iter):
        U, s, Vt = np.linalg.svd(X_filled, full_matrices=False)
        factors = U[:, :n_factors] * s[:n_factors]
        loadings = Vt[:n_factors, :].T
        X_hat = factors @ loadings.T
        X_filled[mask] = X_hat[mask]
        diff = np.nanmean((X_filled - last) ** 2)
        if diff < tol:
            break
        last = X_filled.copy()

    if factors is None or loadings is None:
        raise ValueError("PCA-EM failed to converge.")

    factor = pd.Series(factors[:, 0], index=panel.index)
    loading_series = pd.Series(loadings[:, 0], index=panel.columns)
    X_hat = factors @ loadings.T
    total_var = float(np.var(X_filled, ddof=1))
    resid_var = float(np.var(X_filled - X_hat, ddof=1))
    explained = 1.0 - resid_var / total_var if total_var > 0 else float("nan")
    return factor, loading_series, explained


def estimate_loadings_from_factor(panel: pd.DataFrame, factor: pd.Series) -> pd.Series:
    loadings = pd.Series(index=panel.columns, dtype=float)
    factor_aligned = factor.loc[panel.index]
    factor_centered = factor_aligned - factor_aligned.mean()
    denom = float(np.nansum(factor_centered.values ** 2))
    if denom == 0 or np.isnan(denom):
        return loadings

    for col in panel.columns:
        series = panel[col].dropna()
        if series.empty:
            continue
        f = factor_centered.loc[series.index]
        s = series - series.mean()
        num = float(np.nansum(f.values * s.values))
        loadings[col] = num / denom
    return loadings


def variance_explained_by_factor(panel: pd.DataFrame, factor: pd.Series, loadings: pd.Series) -> float:
    if panel.empty:
        return float("nan")
    factor_aligned = factor.reindex(panel.index)
    pred = pd.DataFrame(index=panel.index, columns=panel.columns, dtype=float)
    for col in panel.columns:
        loading = loadings.get(col)
        if pd.isna(loading):
            continue
        pred[col] = loading * factor_aligned

    mask = panel.notna() & pred.notna()
    if not mask.any(axis=None):
        return float("nan")
    resid = panel.where(mask) - pred.where(mask)
    total_var = float(np.nanvar(panel.where(mask).values, ddof=1))
    resid_var = float(np.nanvar(resid.values, ddof=1))
    if total_var <= 0 or np.isnan(total_var):
        return float("nan")
    return 1.0 - resid_var / total_var


def dfm_factor(
    panel: pd.DataFrame, cfg: Dict[str, Any], logger
) -> Tuple[pd.Series, pd.Series, float]:
    dfm_cfg = cfg.get("dfm", {})
    k_factors = int(dfm_cfg.get("k_factors", 1))
    factor_order = int(dfm_cfg.get("factor_order", 2))
    error_cov = str(dfm_cfg.get("error_cov_type", "diagonal"))
    maxiter = int(dfm_cfg.get("maxiter", 200))
    min_obs = int(dfm_cfg.get("min_obs", 6))

    counts = panel.count()
    keep = counts[counts >= min_obs].index.tolist()
    dfm_panel = panel[keep].copy()
    if dfm_panel.empty:
        raise ValueError("DFM panel has no usable series after filtering.")

    model = DynamicFactor(
        dfm_panel,
        k_factors=k_factors,
        factor_order=factor_order,
        error_cov_type=error_cov,
    )
    result = model.fit(disp=False, maxiter=maxiter)

    factors = result.factors.smoothed
    if isinstance(factors, pd.DataFrame):
        values = factors.iloc[:, 0].values
    else:
        arr = np.asarray(factors)
        if arr.ndim == 1:
            values = arr
        elif arr.shape[0] == k_factors and arr.shape[1] == len(dfm_panel.index):
            values = arr[0, :]
        else:
            values = arr[:, 0]
    factor_series = pd.Series(values, index=dfm_panel.index)
    factor_series = factor_series.reindex(panel.index)

    loadings = estimate_loadings_from_factor(dfm_panel, factor_series)
    full_loadings = pd.Series(index=panel.columns, dtype=float)
    full_loadings.loc[loadings.index] = loadings
    explained = variance_explained_by_factor(panel, factor_series, full_loadings)

    return factor_series, full_loadings, explained


def apply_fixed_loadings(
    panel: pd.DataFrame,
    loadings: pd.Series,
    standardization_params: Optional[Dict[str, Tuple[float, float]]] = None,
) -> pd.Series:
    """
    Project panel data onto fixed loadings to compute factor values.
    
    This is the key function for institutional-grade nowcasting:
    - Loadings are estimated ONCE on a long historical sample
    - New data is projected onto these fixed loadings each week
    - This avoids the instability of re-estimating the model each period
    
    The factor is computed as a weighted average of standardized series,
    where weights are the loadings normalized to sum to 1.
    
    For missing values, we compute the factor using only available series,
    which is equivalent to Kalman filtering with diagonal observation noise.
    
    Args:
        panel: DataFrame with series as columns, dates as index
        loadings: Pre-estimated factor loadings (from full-sample estimation)
        standardization_params: Optional dict mapping series name to (mean, std)
                               If None, uses full-sample mean/std from panel
    
    Returns:
        Factor series indexed by panel dates
    """
    if panel.empty:
        return pd.Series(dtype=float)
    
    # Align loadings with panel columns
    common_cols = panel.columns.intersection(loadings.index)
    if len(common_cols) == 0:
        return pd.Series(np.nan, index=panel.index)
    
    aligned_loadings = loadings[common_cols]
    aligned_panel = panel[common_cols]
    
    # Standardize the panel
    if standardization_params is not None:
        # Use pre-computed standardization parameters
        standardized = aligned_panel.copy()
        for col in common_cols:
            if col in standardization_params:
                mean, std = standardization_params[col]
                if std > 0:
                    standardized[col] = (aligned_panel[col] - mean) / std
                else:
                    standardized[col] = 0.0
            else:
                # Fallback to column mean/std
                col_mean = aligned_panel[col].mean()
                col_std = aligned_panel[col].std()
                if col_std > 0:
                    standardized[col] = (aligned_panel[col] - col_mean) / col_std
                else:
                    standardized[col] = 0.0
    else:
        # Use full-sample standardization
        col_means = aligned_panel.mean()
        col_stds = aligned_panel.std()
        col_stds = col_stds.replace(0, np.nan)  # Avoid division by zero
        standardized = (aligned_panel - col_means) / col_stds
    
    # Compute factor as weighted sum of standardized series
    # Handle missing values by computing weighted average of available series
    factor_values = []
    
    for idx in standardized.index:
        row = standardized.loc[idx]
        available = row.notna()
        
        if not available.any():
            factor_values.append(np.nan)
            continue
        
        # Get loadings for available series
        avail_loadings = aligned_loadings[available]
        avail_values = row[available]
        
        # Normalize loadings to sum to 1 (for available series)
        # This ensures consistent scaling regardless of which series are available
        loading_sum = np.abs(avail_loadings).sum()
        if loading_sum > 0:
            normalized_loadings = avail_loadings / loading_sum
            factor_val = float((normalized_loadings * avail_values).sum())
        else:
            factor_val = float(avail_values.mean())
        
        factor_values.append(factor_val)
    
    factor = pd.Series(factor_values, index=standardized.index)
    
    # Standardize the resulting factor to have mean 0, std 1
    factor_mean = factor.mean()
    factor_std = factor.std()
    if factor_std > 0 and not np.isnan(factor_std):
        factor = (factor - factor_mean) / factor_std
    
    return factor


def compute_standardization_params(panel: pd.DataFrame) -> Dict[str, Tuple[float, float]]:
    """
    Compute standardization parameters (mean, std) for each series in the panel.
    
    These parameters should be computed ONCE on the full historical sample
    and then applied consistently during real-time application.
    
    Args:
        panel: DataFrame with series as columns
        
    Returns:
        Dictionary mapping column name to (mean, std) tuple
    """
    params = {}
    for col in panel.columns:
        col_data = panel[col].dropna()
        if len(col_data) > 1:
            params[col] = (float(col_data.mean()), float(col_data.std()))
        else:
            params[col] = (0.0, 1.0)
    return params


def compute_scaling_regression(
    factor: pd.Series,
    target_monthly: pd.Series,
    exclude_covid: bool = True,
    covid_start: str = "2020-03-01",
    covid_end: str = "2021-06-30",
) -> Tuple[float, float]:
    """
    Compute regression coefficients to scale factor to target units.
    
    scaled_factor = alpha + beta * factor
    
    where alpha and beta are chosen to minimize squared error between
    monthly-averaged factor and target MoM.
    
    Args:
        factor: Weekly factor series
        target_monthly: Monthly target series (e.g., IP MoM %)
        exclude_covid: Whether to exclude COVID period from regression
        covid_start: Start of COVID exclusion period
        covid_end: End of COVID exclusion period
        
    Returns:
        Tuple of (alpha, beta) coefficients
    """
    # Resample factor to monthly
    factor_monthly = factor.resample("ME").mean()
    
    # Align with target
    joined = pd.concat([factor_monthly, target_monthly], axis=1).dropna()
    joined.columns = ["factor", "target"]
    
    if joined.empty:
        return 0.0, 1.0
    
    # Exclude COVID period if requested
    if exclude_covid:
        covid_mask = (joined.index >= pd.Timestamp(covid_start)) & (joined.index <= pd.Timestamp(covid_end))
        joined = joined[~covid_mask]
    
    if len(joined) < 3:
        return 0.0, 1.0
    
    # OLS regression: target = alpha + beta * factor
    x = joined["factor"].values
    y = joined["target"].values
    
    X = np.column_stack([np.ones_like(x), x])
    try:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        alpha, slope = float(beta[0]), float(beta[1])
    except Exception:
        alpha, slope = 0.0, 1.0
    
    return alpha, slope
