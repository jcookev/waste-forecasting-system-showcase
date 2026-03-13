"""
================================================================================
FINAL WASTE FORECASTING MODEL - VERSION 3.0
================================================================================
Date: January 2026

MAJOR REFACTOR: Unified semantics for single-horizon and multi-horizon models.

Key Changes from v2:
1. Standardized "origin month" = max_complete_month in input history
2. Both models forecast using synthetic future rows:
   - Single-horizon: creates row for origin+1
   - Multi-horizon: creates rows for origin+1, origin+2, origin+3
3. Feature engineering computes lags/rolling/dormancy from history up to origin
4. Seasonality (month_sin/cos) based on the forecast row's month (future month)
5. Multi-horizon routes each forecast row to its horizon submodel
6. Walk-forward validation mimics production exactly

Architecture:
- Treat t as the last closed month (final data known)
- Output forecasts for t+1 (current running month), t+2, t+3 as final month totals
- Bottom-up aggregation for hierarchy sums
================================================================================
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
import sklearn
import joblib
import logging
import warnings
from pathlib import Path
from typing import Tuple, Dict, Optional, List, Union
from dataclasses import dataclass
from datetime import datetime
from dateutil.relativedelta import relativedelta

# Configure logging
logger = logging.getLogger(__name__)

# sklearn version check for sparse_output parameter (added in 1.2)
_SKLEARN_VERSION = tuple(int(x) for x in sklearn.__version__.split('.')[:2])
_USE_SPARSE_OUTPUT = _SKLEARN_VERSION >= (1, 2)


# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

@dataclass
class ModelConfig:
    """Model configuration - all values justified by experiments"""
    
    # RF Regressor hyperparameters
    n_estimators: int = 200
    max_depth: int = 3
    min_samples_split: int = 5
    min_samples_leaf: int = 2
    random_state: int = 42
    
    # RF Classifier for probability gate
    clf_n_estimators: int = 100
    clf_max_depth: int = 3
    
    # Hybrid gate thresholds
    prob_threshold: float = 0.4
    safeguard_prob_threshold: float = 0.5
    safeguard_value_threshold: float = 1000.0
    
    # Reporting thresholds
    # LERs with < this % of total volume are excluded from per-LER metrics
    volume_threshold_pct: float = 2.0
    
    # Feature configuration
    use_long_memory: bool = False
    
    # Minimum months of history required
    min_history_months: int = 18
    min_feature_months: int = 4  # Absolute minimum for predict()
    
    # Gap handling
    strict_consecutive: bool = True


# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

class FeatureEngineer:
    """
    Feature engineering with STRICT past-only computation.
    
    All features are computed from history up to (but not including) the target month.
    For a forecast row at month T:
    - lag_1 = y(T-1) (the origin month's actual value)
    - rolling_mean_3 = mean of T-2, T-3, T-4
    - month_sin/cos = based on T (the forecast month)
    """
    
    FEATURE_DESCRIPTIONS = {
        'lag_1': 'Value from 1 month ago (origin month)',
        'lag_2': 'Value from 2 months ago',
        'lag_3': 'Value from 3 months ago',
        'rolling_mean_3': 'Mean of months t-2, t-3, t-4',
        'rolling_std_3': 'Std dev of months t-2, t-3, t-4',
        'zero_ratio_6': 'Fraction of zeros in last 6 months',
        'months_since_nonzero': 'Consecutive zero months before current',
        'is_dormant': '1 if rolling_mean_3 == 0, else 0',
        'month_sin': 'Sine of target month (seasonality)',
        'month_cos': 'Cosine of target month (seasonality)',
    }
    
    BASE_FEATURE_COLS = [
        'lag_1', 'lag_2', 'lag_3', 'rolling_mean_3', 'rolling_std_3',
        'zero_ratio_6', 'months_since_nonzero', 'is_dormant'
    ]
    
    def __init__(self):
        self.feature_cols = self.BASE_FEATURE_COLS + ['month_sin', 'month_cos']
    
    @staticmethod
    def validate_consecutive_months(df: pd.DataFrame, min_consecutive: int = 4) -> Dict[str, dict]:
        """Validate that each LER has consecutive monthly data."""
        validation = {}
        
        for ler in df['ler_code'].unique():
            ler_df = df[df['ler_code'] == ler].sort_values('month')
            months = pd.to_datetime(ler_df['month'])
            
            # Check for gaps
            gaps = []
            if len(months) > 1:
                expected = pd.date_range(months.min(), months.max(), freq='MS')
                missing = set(expected) - set(months)
                if missing:
                    gaps = sorted(missing)
            
            # Check last N months are consecutive
            last_n_consecutive = True
            if len(months) >= min_consecutive:
                last_n = months.tail(min_consecutive).tolist()
                expected_last_n = pd.date_range(last_n[0], periods=min_consecutive, freq='MS').tolist()
                last_n_consecutive = (last_n == expected_last_n)
            
            validation[ler] = {
                'has_gaps': len(gaps) > 0,
                'n_months': len(months),
                'gap_details': [str(g)[:7] for g in gaps[:5]],
                'last_n_consecutive': last_n_consecutive
            }
        
        return validation
    
    def create_features_for_history(self, df: pd.DataFrame, warn_gaps: bool = True) -> pd.DataFrame:
        """
        Create features for historical data (for training).
        
        Each row gets features computed from its past.
        Seasonal features are for the row's own month.
        """
        df = df.sort_values(['ler_code', 'month']).copy()
        
        if warn_gaps:
            validation = self.validate_consecutive_months(df)
            for ler, info in validation.items():
                if info['has_gaps']:
                    logger.warning(
                        f"LER {ler} has gaps in monthly data: {info['gap_details']}"
                    )
        
        features = []
        
        for ler in df['ler_code'].unique():
            ler_df = df[df['ler_code'] == ler].copy()
            ler_df = ler_df.sort_values('month')
            
            # LAGS (past-only: shift looks backward)
            ler_df['lag_1'] = ler_df['total_kg'].shift(1)
            ler_df['lag_2'] = ler_df['total_kg'].shift(2)
            ler_df['lag_3'] = ler_df['total_kg'].shift(3)
            
            # ROLLING STATS (past-only: shift(1) then rolling)
            ler_df['rolling_mean_3'] = ler_df['total_kg'].shift(1).rolling(3, min_periods=1).mean()
            ler_df['rolling_std_3'] = ler_df['total_kg'].shift(1).rolling(3, min_periods=1).std().fillna(0)
            
            # DORMANCY FEATURES (past-only)
            zero_indicator = (ler_df['total_kg'].shift(1) == 0).astype(float)
            ler_df['zero_ratio_6'] = zero_indicator.rolling(6, min_periods=1).mean()
            
            # months_since_nonzero
            shifted_series = ler_df['total_kg'].shift(1)
            ler_df['months_since_nonzero'] = 0
            running_count = 0
            for idx in ler_df.index:
                if pd.isna(shifted_series.loc[idx]):
                    ler_df.loc[idx, 'months_since_nonzero'] = 0
                elif shifted_series.loc[idx] == 0:
                    running_count += 1
                    ler_df.loc[idx, 'months_since_nonzero'] = running_count
                else:
                    running_count = 0
                    ler_df.loc[idx, 'months_since_nonzero'] = 0
            
            # is_dormant: based on rolling_mean_3
            ler_df['is_dormant'] = (ler_df['rolling_mean_3'] == 0).astype(int)
            
            # SEASONAL FEATURES - for the row's own month
            ler_df['month_num'] = ler_df['month'].dt.month
            ler_df['month_sin'] = np.sin(2 * np.pi * ler_df['month_num'] / 12)
            ler_df['month_cos'] = np.cos(2 * np.pi * ler_df['month_num'] / 12)
            
            features.append(ler_df)
        
        result = pd.concat(features).dropna(subset=['lag_1', 'lag_2', 'lag_3'])
        
        if len(result) == 0:
            raise ValueError(
                "Insufficient history for feature creation. "
                "Need at least 4 months of data per LER."
            )
        
        return result
    
    def create_forecast_features(
        self, 
        history_df: pd.DataFrame, 
        forecast_months: List[pd.Timestamp],
        ler_code: str
    ) -> pd.DataFrame:
        """
        Create features for forecast rows given historical data.
        
        Args:
            history_df: Historical data for ONE LER up to origin month (complete)
            forecast_months: List of future months to forecast (e.g., [origin+1, origin+2, origin+3])
            ler_code: The LER code
            
        Returns:
            DataFrame with one row per forecast month, with all features computed
        """
        history_df = history_df.sort_values('month').copy()
        
        if len(history_df) < 4:
            raise ValueError(f"LER {ler_code}: need at least 4 months history, got {len(history_df)}")
        
        # Get recent history for lag/rolling features
        recent = history_df.tail(6)  # Last 6 months for rolling features
        values = recent['total_kg'].values
        
        forecast_rows = []
        
        for target_month in forecast_months:
            # Compute features based on history
            # lag_1 = value at origin (most recent)
            # lag_2 = value at origin-1
            # lag_3 = value at origin-2
            lag_1 = values[-1] if len(values) >= 1 else 0
            lag_2 = values[-2] if len(values) >= 2 else 0
            lag_3 = values[-3] if len(values) >= 3 else 0
            
            # rolling_mean_3 uses lag_1 through lag_3
            rolling_mean_3 = np.mean([lag_1, lag_2, lag_3]) if len(values) >= 3 else np.mean(values)
            rolling_std_3 = np.std([lag_1, lag_2, lag_3]) if len(values) >= 3 else 0
            
            # zero_ratio_6: fraction of zeros in last 6 months
            last_6 = values[-6:] if len(values) >= 6 else values
            zero_ratio_6 = np.mean(last_6 == 0)
            
            # months_since_nonzero
            months_since_nonzero = 0
            for v in reversed(values):
                if v == 0:
                    months_since_nonzero += 1
                else:
                    break
            
            # is_dormant
            is_dormant = 1 if rolling_mean_3 == 0 else 0
            
            # Seasonal features - based on the TARGET month
            target_month_num = target_month.month
            month_sin = np.sin(2 * np.pi * target_month_num / 12)
            month_cos = np.cos(2 * np.pi * target_month_num / 12)
            
            forecast_rows.append({
                'ler_code': ler_code,
                'month': target_month,
                'total_kg': 0,  # Placeholder - will be predicted
                'lag_1': lag_1,
                'lag_2': lag_2,
                'lag_3': lag_3,
                'rolling_mean_3': rolling_mean_3,
                'rolling_std_3': rolling_std_3,
                'zero_ratio_6': zero_ratio_6,
                'months_since_nonzero': months_since_nonzero,
                'is_dormant': is_dormant,
                'month_sin': month_sin,
                'month_cos': month_cos,
            })
        
        return pd.DataFrame(forecast_rows)


# =============================================================================
# SHARED GATING LOGIC
# =============================================================================

def get_prob_positive(classifier, X: np.ndarray) -> np.ndarray:
    """
    Get P(y > 0) from classifier, handling single-class edge case.
    Shared across all model types.
    """
    if len(classifier.classes_) > 1:
        class_1_idx = np.where(classifier.classes_ == 1)[0][0]
        return classifier.predict_proba(X)[:, class_1_idx]
    else:
        single_class = classifier.classes_[0]
        if single_class == 1:
            return np.ones(len(X))
        else:
            return np.zeros(len(X))


def apply_gate(
    reg_pred: np.ndarray, 
    prob_positive: np.ndarray, 
    is_dormant: np.ndarray,
    config: ModelConfig
) -> Tuple[np.ndarray, List[str]]:
    """
    Apply hybrid gate logic to predictions.
    Shared single source of truth across all model types.
    
    Gate priority:
    1. DORMANT: rolling_mean_3 == 0 → always predict 0
    2. HIGH_CONF: prob >= threshold → use full prediction
    3. SAFEGUARD: prob < safeguard_threshold AND pred < value_threshold → predict 0
    4. SOFT_GATE: otherwise → scale by probability
    """
    preds = np.zeros(len(reg_pred))
    gate_labels = []
    
    for i in range(len(preds)):
        if is_dormant[i] == 1:
            preds[i] = 0
            gate_labels.append('DORMANT')
        elif prob_positive[i] >= config.prob_threshold:
            preds[i] = reg_pred[i]
            gate_labels.append('HIGH_CONF')
        elif (prob_positive[i] < config.safeguard_prob_threshold and 
              reg_pred[i] < config.safeguard_value_threshold):
            preds[i] = 0
            gate_labels.append('SAFEGUARD')
        else:
            preds[i] = prob_positive[i] * reg_pred[i]
            gate_labels.append('SOFT_GATE')
    
    return preds, gate_labels


# =============================================================================
# UNIFIED FORECAST MODEL
# =============================================================================

class WasteForecastModel:
    """
    Unified Waste Forecasting Model (Single and Multi-Horizon)
    
    Semantics:
    - origin = max_complete_month in input history
    - For horizon h, predicts origin + h
    - Features computed from history up to origin
    - Seasonal features based on the target month (origin + h)
    
    Single-horizon: horizons=[1] (predicts origin+1)
    Multi-horizon: horizons=[1,2,3] (predicts origin+1, origin+2, origin+3)
    """
    
    def __init__(self, horizons: List[int] = None, config: Optional[ModelConfig] = None):
        """
        Initialize model.
        
        Args:
            horizons: List of horizons to predict (default: [1] for single-horizon)
            config: Model configuration
        """
        self.horizons = horizons or [1]
        self.config = config or ModelConfig()
        self.feature_engineer = FeatureEngineer()
        
        # Initialize encoder (shared across horizons)
        if _USE_SPARSE_OUTPUT:
            self.ler_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        else:
            self.ler_encoder = OneHotEncoder(handle_unknown='ignore', sparse=False)
        
        # Initialize submodels - one regressor + classifier per horizon
        self.regressors: Dict[int, RandomForestRegressor] = {}
        self.classifiers: Dict[int, RandomForestClassifier] = {}
        
        for h in self.horizons:
            self.regressors[h] = RandomForestRegressor(
                n_estimators=self.config.n_estimators,
                max_depth=self.config.max_depth,
                min_samples_split=self.config.min_samples_split,
                min_samples_leaf=self.config.min_samples_leaf,
                random_state=self.config.random_state
            )
            self.classifiers[h] = RandomForestClassifier(
                n_estimators=self.config.clf_n_estimators,
                max_depth=self.config.clf_max_depth,
                random_state=self.config.random_state
            )
        
        self.is_fitted = False
        self.training_lers = []
    
    @property
    def is_multi_horizon(self) -> bool:
        return len(self.horizons) > 1
    
    @property
    def max_horizon(self) -> int:
        return max(self.horizons)
    
    def _prepare_features(self, df: pd.DataFrame, fit_encoder: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare feature matrix with LER encoding"""
        if fit_encoder:
            ler_encoded = self.ler_encoder.fit_transform(df[['ler_code']])
            self.training_lers = list(self.ler_encoder.categories_[0])
        else:
            ler_encoded = self.ler_encoder.transform(df[['ler_code']])
        
        base_features = df[self.feature_engineer.feature_cols].values
        X = np.hstack([ler_encoded, base_features])
        y = df['total_kg'].values if 'total_kg' in df.columns else np.zeros(len(df))
        
        return X, y
    
    def fit(self, df: pd.DataFrame) -> 'WasteForecastModel':
        """
        Fit the model on training data.
        
        For each horizon h:
        - Features are computed at time t (past-only)
        - Seasonal features are for time t+h (the target month)
        - Target is y(t+h)
        """
        # Validate minimum history
        n_months = df['month'].nunique()
        min_required = self.config.min_history_months + self.max_horizon
        
        if n_months < min_required:
            warnings.warn(
                f"Training with {n_months} months, but {min_required} recommended "
                f"(min_history={self.config.min_history_months}, max_horizon={self.max_horizon}). "
                "Results may be unreliable.",
                UserWarning
            )
        
        self.training_lers = sorted(df['ler_code'].unique())
        logger.info(f"Training model: horizons={self.horizons}, n_lers={len(self.training_lers)}")
        
        # Fit encoder once on full dataset
        encoder_fitted = False
        
        for h in self.horizons:
            logger.info(f"Training H{h} submodel...")
            
            # Create features with horizon-aware seasonality
            df_feat = self._create_training_features(df, horizon=h)
            
            if len(df_feat) == 0:
                raise ValueError(f"Insufficient data for H{h}: no samples after target shift")
            
            logger.info(f"H{h}: {len(df_feat)} training samples (dropped last {h} months per LER)")
            
            # Prepare features
            if not encoder_fitted:
                X, _ = self._prepare_features(df_feat, fit_encoder=True)
                encoder_fitted = True
            else:
                X, _ = self._prepare_features(df_feat, fit_encoder=False)
            
            y = df_feat['target'].values
            
            # Fit regressor
            self.regressors[h].fit(X, y)
            
            # Fit classifier for P(y > 0)
            y_binary = (y > 0).astype(int)
            self.classifiers[h].fit(X, y_binary)
        
        self.is_fitted = True
        logger.info("Model training complete")
        return self
    
    def _create_training_features(self, df: pd.DataFrame, horizon: int) -> pd.DataFrame:
        """
        Create training features for a specific horizon.
        
        For horizon h:
        - Features computed from history at time t
        - Seasonal features for time t+h
        - Target is y(t+h)
        """
        df = df.sort_values(['ler_code', 'month']).copy()
        
        features = []
        
        for ler in df['ler_code'].unique():
            ler_df = df[df['ler_code'] == ler].copy()
            ler_df = ler_df.sort_values('month')
            
            # LAGS
            ler_df['lag_1'] = ler_df['total_kg'].shift(1)
            ler_df['lag_2'] = ler_df['total_kg'].shift(2)
            ler_df['lag_3'] = ler_df['total_kg'].shift(3)
            
            # ROLLING STATS
            ler_df['rolling_mean_3'] = ler_df['total_kg'].shift(1).rolling(3, min_periods=1).mean()
            ler_df['rolling_std_3'] = ler_df['total_kg'].shift(1).rolling(3, min_periods=1).std().fillna(0)
            
            # DORMANCY
            zero_indicator = (ler_df['total_kg'].shift(1) == 0).astype(float)
            ler_df['zero_ratio_6'] = zero_indicator.rolling(6, min_periods=1).mean()
            
            shifted_series = ler_df['total_kg'].shift(1)
            ler_df['months_since_nonzero'] = 0
            running_count = 0
            for idx in ler_df.index:
                if pd.isna(shifted_series.loc[idx]):
                    ler_df.loc[idx, 'months_since_nonzero'] = 0
                elif shifted_series.loc[idx] == 0:
                    running_count += 1
                    ler_df.loc[idx, 'months_since_nonzero'] = running_count
                else:
                    running_count = 0
                    ler_df.loc[idx, 'months_since_nonzero'] = 0
            
            ler_df['is_dormant'] = (ler_df['rolling_mean_3'] == 0).astype(int)
            
            # SEASONAL FEATURES - for target month (base + horizon)
            target_month = ler_df['month'] + pd.DateOffset(months=horizon)
            ler_df['month_num'] = target_month.dt.month
            ler_df['month_sin'] = np.sin(2 * np.pi * ler_df['month_num'] / 12)
            ler_df['month_cos'] = np.cos(2 * np.pi * ler_df['month_num'] / 12)
            
            # TARGET: y(t+h)
            ler_df['target'] = ler_df['total_kg'].shift(-horizon)
            
            features.append(ler_df)
        
        result = pd.concat(features)
        result = result.dropna(subset=['lag_1', 'lag_2', 'lag_3', 'target'])
        
        return result
    
    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Make predictions for origin+h months.
        
        Semantics:
        - origin = max_complete_month in df (last closed month)
        - Predicts origin+1, origin+2, ... origin+max_horizon
        
        Args:
            df: DataFrame with historical data up to origin month
            
        Returns:
            DataFrame with predictions for each LER and horizon
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Determine origin month
        origin = df['month'].max()
        logger.info(f"Origin month (last complete): {origin.strftime('%Y-%m')}")
        
        # Compute forecast months
        forecast_months = [origin + relativedelta(months=h) for h in self.horizons]
        
        results = []
        
        for ler in sorted(df['ler_code'].unique()):
            ler_df = df[df['ler_code'] == ler].copy()
            
            if len(ler_df) < self.config.min_feature_months:
                logger.warning(f"LER {ler}: insufficient history ({len(ler_df)} months)")
                continue
            
            # Validate consecutive
            if self.config.strict_consecutive:
                validation = FeatureEngineer.validate_consecutive_months(
                    ler_df, min_consecutive=self.config.min_feature_months
                )
                if not validation[ler]['last_n_consecutive']:
                    logger.warning(f"LER {ler}: non-consecutive months, skipping")
                    continue
            
            # Create forecast features for this LER
            forecast_df = self.feature_engineer.create_forecast_features(
                ler_df, forecast_months, ler
            )
            
            row = {
                'ler_code': ler,
                'origin_month': origin,
            }
            
            # Predict for each horizon
            for h in self.horizons:
                target_month = origin + relativedelta(months=h)
                forecast_row = forecast_df[forecast_df['month'] == target_month]
                
                if len(forecast_row) == 0:
                    row[f'target_month_h{h}'] = target_month
                    row[f'pred_h{h}'] = np.nan
                    row[f'gate_h{h}'] = 'NO_DATA'
                    continue
                
                # Prepare features
                X, _ = self._prepare_features(forecast_row, fit_encoder=False)
                
                # Get predictions from horizon-specific model
                reg_pred = np.maximum(self.regressors[h].predict(X), 0)
                prob_positive = get_prob_positive(self.classifiers[h], X)
                is_dormant = forecast_row['is_dormant'].values
                
                # Apply gate
                preds, gates = apply_gate(reg_pred, prob_positive, is_dormant, self.config)
                
                row[f'target_month_h{h}'] = target_month
                row[f'pred_h{h}'] = preds[0]
                row[f'gate_h{h}'] = gates[0]
                row[f'prob_h{h}'] = prob_positive[0]
                row[f'is_dormant_h{h}'] = is_dormant[0]
            
            results.append(row)
        
        return pd.DataFrame(results)
    
    def predict_with_details(self, df: pd.DataFrame) -> pd.DataFrame:
        """Alias for predict() - returns same detailed output"""
        return self.predict(df)
    
    def save(self, path: str):
        """Save model to disk"""
        save_data = {
            'model_type': 'WasteForecastModel_v3',
            'version': '3.0',
            'horizons': self.horizons,
            'config': self.config,
            'training_lers': self.training_lers,
            'ler_encoder': self.ler_encoder,
            'regressors': self.regressors,
            'classifiers': self.classifiers,
            'feature_cols': self.feature_engineer.feature_cols
        }
        
        joblib.dump(save_data, path)
        logger.info(f"Saved model to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'WasteForecastModel':
        """Load model from disk"""
        data = joblib.load(path)
        
        model = cls(horizons=data['horizons'], config=data['config'])
        model.training_lers = data['training_lers']
        model.ler_encoder = data['ler_encoder']
        model.regressors = data['regressors']
        model.classifiers = data['classifiers']
        model.is_fitted = True
        
        logger.info(f"Loaded model: horizons={model.horizons}")
        return model


# =============================================================================
# METRICS
# =============================================================================

class Metrics:
    """Evaluation metrics - robust to zeros"""
    
    @staticmethod
    def mae(actual: np.ndarray, pred: np.ndarray) -> float:
        return np.mean(np.abs(actual - pred))
    
    @staticmethod
    def wape(actual: np.ndarray, pred: np.ndarray) -> float:
        total_actual = np.sum(np.abs(actual))
        if total_actual == 0:
            return 0.0
        return np.sum(np.abs(actual - pred)) / total_actual * 100
    
    @staticmethod
    def smape(actual: np.ndarray, pred: np.ndarray) -> float:
        denom = (np.abs(actual) + np.abs(pred)) / 2
        mask = denom > 0
        if mask.sum() == 0:
            return 0.0
        return np.mean(np.abs(actual[mask] - pred[mask]) / denom[mask]) * 100
    
    @staticmethod
    def report(name: str, actual: np.ndarray, pred: np.ndarray) -> Dict:
        total_actual = np.sum(actual)
        total_abs_error = np.sum(np.abs(actual - pred))
        
        return {
            'name': name,
            'MAE': Metrics.mae(actual, pred),
            'WAPE': Metrics.wape(actual, pred),
            'sMAPE': Metrics.smape(actual, pred),
            'n_samples': len(actual),
            'actual_mean': np.mean(actual),
            'pred_mean': np.mean(pred),
            'total_actual_kg': float(total_actual),
            'total_abs_error_kg': float(total_abs_error)
        }


# =============================================================================
# WALK-FORWARD VALIDATOR
# =============================================================================

class WalkForwardValidator:
    """
    Walk-Forward Cross-Validation that mimics production exactly.
    
    For each origin month t:
    1. Train on data up to t (exclusive)
    2. Create synthetic forecast rows for t+1, t+2, t+3
    3. Predict using the trained model
    4. Evaluate against actual values from t+1, t+2, t+3
    
    CRITICAL: For fair H1 comparison between single and multi-horizon,
    both must use the SAME origin months. Multi-horizon simply evaluates
    H2/H3 only where future actuals exist.
    """
    
    def __init__(self, n_test_months: int = 6):
        self.n_test_months = n_test_months
    
    def validate(
        self, 
        df: pd.DataFrame, 
        horizons: List[int] = None,
        config: Optional[ModelConfig] = None
    ) -> Dict:
        """
        Run walk-forward validation.
        
        Args:
            df: DataFrame with all data
            horizons: Horizons to validate (default: [1, 2, 3])
            config: Model configuration
            
        Returns:
            Dict with per-horizon results including MAE, WAPE, per-LER breakdown
        """
        horizons = horizons or [1, 2, 3]
        max_horizon = max(horizons)
        
        unique_months = sorted(df['month'].unique())
        
        # For FAIR COMPARISON, always use the same origin months
        # Origin months are selected so that even the longest horizon can be evaluated
        # This means: we need max_horizon months after each origin to evaluate
        if len(unique_months) < self.n_test_months + max_horizon:
            raise ValueError(
                f"Insufficient months for validation. Have {len(unique_months)}, "
                f"need at least {self.n_test_months + max_horizon}"
            )
        
        # Origin months: the "standing point" for each test
        # We reserve max_horizon months at the end for evaluation
        origin_months = unique_months[-(self.n_test_months + max_horizon):-max_horizon]
        
        logger.info(f"Validation: {len(origin_months)} origin months, horizons={horizons}")
        logger.info(f"Origin months: {[str(m)[:7] for m in origin_months]}")
        
        # Initialize results structure
        results = {
            f'h{h}': {
                'per_month': [],
                'per_ler': {},
                'all_actual': [],
                'all_pred': [],
                'gate_counts': {}
            }
            for h in horizons
        }
        
        for origin in origin_months:
            # Train on data strictly before origin
            train_df = df[df['month'] < origin].copy()
            
            if len(train_df) < 20:
                logger.warning(f"Skipping origin {origin}: insufficient training data")
                continue
            
            # Train model
            model = WasteForecastModel(horizons=horizons, config=config)
            try:
                model.fit(train_df)
            except Exception as e:
                logger.warning(f"Training failed for origin {origin}: {e}")
                continue
            
            # Predict from data up to and including origin
            # (origin is the last complete month we know)
            predict_df = df[df['month'] <= origin].copy()
            
            try:
                preds_df = model.predict(predict_df)
            except Exception as e:
                logger.warning(f"Prediction failed for origin {origin}: {e}")
                continue
            
            # Evaluate each horizon
            for h in horizons:
                h_key = f'h{h}'
                target_month = origin + relativedelta(months=h)
                
                # Get actual values for this month
                actual_df = df[df['month'] == target_month]
                
                if len(actual_df) == 0:
                    continue
                
                # Match predictions with actuals
                for _, pred_row in preds_df.iterrows():
                    ler = pred_row['ler_code']
                    
                    actual_row = actual_df[actual_df['ler_code'] == ler]
                    if len(actual_row) == 0:
                        continue
                    
                    actual_val = actual_row['total_kg'].values[0]
                    pred_col = f'pred_h{h}'
                    gate_col = f'gate_h{h}'
                    
                    if pred_col not in pred_row or pd.isna(pred_row[pred_col]):
                        continue
                    
                    pred_val = pred_row[pred_col]
                    gate = pred_row.get(gate_col, 'UNKNOWN')
                    
                    # Track results
                    results[h_key]['all_actual'].append(actual_val)
                    results[h_key]['all_pred'].append(pred_val)
                    
                    # Per-LER tracking
                    if ler not in results[h_key]['per_ler']:
                        results[h_key]['per_ler'][ler] = {'actual': [], 'pred': [], 'gates': []}
                    results[h_key]['per_ler'][ler]['actual'].append(actual_val)
                    results[h_key]['per_ler'][ler]['pred'].append(pred_val)
                    results[h_key]['per_ler'][ler]['gates'].append(gate)
                    
                    # Gate counts
                    results[h_key]['gate_counts'][gate] = results[h_key]['gate_counts'].get(gate, 0) + 1
        
        # Compute aggregate metrics per horizon
        for h in horizons:
            h_key = f'h{h}'
            actual = np.array(results[h_key]['all_actual'])
            pred = np.array(results[h_key]['all_pred'])
            
            if len(actual) > 0:
                results[h_key]['aggregate'] = Metrics.report(f'Horizon {h}', actual, pred)
                
                # Per-LER metrics
                for ler in results[h_key]['per_ler']:
                    ler_actual = np.array(results[h_key]['per_ler'][ler]['actual'])
                    ler_pred = np.array(results[h_key]['per_ler'][ler]['pred'])
                    results[h_key]['per_ler'][ler]['metrics'] = Metrics.report(ler, ler_actual, ler_pred)
            else:
                results[h_key]['aggregate'] = {
                    'MAE': np.nan, 'WAPE': np.nan, 'sMAPE': np.nan,
                    'n_samples': 0, 'total_actual_kg': 0, 'total_abs_error_kg': 0
                }
        
        return results


# =============================================================================
# EXPORT
# =============================================================================

__all__ = [
    'ModelConfig',
    'FeatureEngineer',
    'WasteForecastModel',
    'Metrics',
    'WalkForwardValidator',
    'get_prob_positive',
    'apply_gate'
]
