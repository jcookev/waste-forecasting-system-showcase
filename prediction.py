"""
================================================================================
PREDICTION SERVICE FOR WASTE FORECASTING - PRODUCTION VERSION
================================================================================
Version: 3.0
Date: January 2026

High-level prediction API that wraps WasteForecastModel for production use.
Handles data loading, preprocessing, and result formatting.

Supports multi-horizon predictions (H1, H2, H3) using the unified model.
================================================================================
"""

import pandas as pd
import numpy as np
import logging
import joblib
from datetime import datetime
from dateutil.relativedelta import relativedelta
from pathlib import Path
from typing import Optional, List, Dict, Any, Union

# Handle both package import and direct script execution
try:
    from .final_model import (
        WasteForecastModel, 
        ModelConfig, 
        FeatureEngineer
    )
    from .data_loader import (
        load_and_aggregate_data,
        filter_to_base_lers,
        is_base_ler,
        compute_hierarchy_from_lers,
        validate_data_for_prediction
    )
except ImportError:
    from final_model import (
        WasteForecastModel, 
        ModelConfig, 
        FeatureEngineer
    )
    from data_loader import (
        load_and_aggregate_data,
        filter_to_base_lers,
        is_base_ler,
        compute_hierarchy_from_lers,
        validate_data_for_prediction
    )

logger = logging.getLogger(__name__)


def load_model(model_path: str) -> WasteForecastModel:
    """
    Load a model from disk.
    
    Args:
        model_path: Path to model file
        
    Returns:
        WasteForecastModel instance
    """
    return WasteForecastModel.load(model_path)


class PredictionService:
    """
    Production prediction service for waste forecasting.
    
    Handles:
    - Model loading and caching
    - Data preparation for predictions
    - Aggregate computation (bottom-up from base LERs)
    - Result formatting for API responses
    
    Prediction Workflow:
    - Origin month = max(data months) = last complete month
    - Model creates synthetic forecast rows for origin+1, origin+2, origin+3
    - Features computed from history, seasonality from target month
    """
    
    def __init__(self, model_path: str, data_path: str):
        """
        Initialize prediction service.
        
        Args:
            model_path: Path to saved model (.joblib file)
            data_path: Path to data CSV for historical context
        """
        self.model_path = Path(model_path)
        self.data_path = Path(data_path)
        
        # Load model
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found at {model_path}")
        
        logger.info(f"Loading model from {model_path}")
        self.model = load_model(str(self.model_path))
        
        # Determine model type
        self.horizons = self.model.horizons
        self.is_multi_horizon = len(self.horizons) > 1
        
        logger.info(f"Model loaded. Horizons: {self.horizons}, "
                    f"LERs: {self.model.training_lers}")
        
        # Load and cache data
        self._data_cache = None
        self._last_data_load = None
    
    def _get_data(self, force_reload: bool = False) -> pd.DataFrame:
        """Load data with caching"""
        if self._data_cache is None or force_reload:
            logger.info(f"Loading data from {self.data_path}")
            self._data_cache = load_and_aggregate_data(str(self.data_path))
            self._data_cache['total_kg'] = self._data_cache['total_waste_collected']
            self._last_data_load = datetime.now()
        return self._data_cache
    
    def predict(
        self,
        ler_codes: Optional[List[str]] = None,
        include_details: bool = False
    ) -> Dict[str, Any]:
        """
        Make predictions for all horizons from latest available data.
        
        Uses the latest complete month as origin and predicts:
          - H1: origin + 1 month
          - H2: origin + 2 months (if model supports)
          - H3: origin + 3 months (if model supports)
        
        Args:
            ler_codes: Specific LERs to predict (None = all trained LERs)
            include_details: Include gate information in response
            
        Returns:
            Dict with predictions organized by horizon and metadata
        """
        # Get data
        df = self._get_data()
        
        # Filter to base LERs only
        df_base = filter_to_base_lers(df)
        
        # Filter LERs if specified
        if ler_codes:
            df_base = df_base[df_base['ler_code'].isin(ler_codes)]
            if len(df_base) == 0:
                raise ValueError(f"No data found for specified LERs: {ler_codes}")
        
        # Get origin month (last complete month)
        origin_month = df_base['month'].max()
        
        logger.info(f"Making predictions from origin month {origin_month.strftime('%Y-%m')}")
        
        # Get predictions
        preds_df = self.model.predict(df_base)
        
        # Organize predictions by horizon
        predictions_by_horizon = {}
        
        for h in self.horizons:
            target_month = origin_month + relativedelta(months=h)
            pred_col = f'pred_h{h}'
            gate_col = f'gate_h{h}'
            
            h_predictions = []
            for _, row in preds_df.iterrows():
                pred_val = row[pred_col] if pd.notna(row.get(pred_col)) else 0.0
                
                pred_entry = {
                    'ler_code': row['ler_code'],
                    'month': target_month.strftime('%Y-%m'),
                    'prediction': float(pred_val)
                }
                
                if include_details and gate_col in preds_df.columns:
                    pred_entry['gate_applied'] = row[gate_col]
                
                h_predictions.append(pred_entry)
            
            predictions_by_horizon[f'h{h}'] = {
                'horizon': h,
                'target_month': target_month.strftime('%Y-%m'),
                'predictions': h_predictions
            }
        
        return {
            'predictions_by_horizon': predictions_by_horizon,
            'metadata': {
                'model_version': '3.0',
                'timestamp': datetime.now().isoformat(),
                'origin_month': origin_month.strftime('%Y-%m'),
                'horizons': self.horizons,
                'n_lers': len(preds_df),
                'data_date': origin_month.strftime('%Y-%m')
            }
        }
    
    def predict_single_horizon(
        self,
        horizon: int = 1,
        ler_codes: Optional[List[str]] = None,
        include_details: bool = False
    ) -> Dict[str, Any]:
        """
        Get predictions for a single horizon.
        
        Args:
            horizon: Which horizon to return (1, 2, or 3)
            ler_codes: Specific LERs to predict
            include_details: Include gate information
            
        Returns:
            Dict with predictions for specified horizon
        """
        if horizon not in self.horizons:
            raise ValueError(f"Horizon {horizon} not supported. Model horizons: {self.horizons}")
        
        result = self.predict(ler_codes, include_details)
        h_key = f'h{horizon}'
        
        return {
            'predictions': result['predictions_by_horizon'][h_key]['predictions'],
            'metadata': {
                **result['metadata'],
                'horizon': horizon,
                'target_month': result['predictions_by_horizon'][h_key]['target_month']
            }
        }
    
    def predict_next_month(
        self,
        ler_codes: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Convenience method: predict next month (H1).
        
        Returns:
            Same format as predict_single_horizon(horizon=1)
        """
        return self.predict_single_horizon(horizon=1, ler_codes=ler_codes)
    
    def predict_with_aggregates(
        self,
        aggregates: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Make predictions with aggregate totals computed bottom-up.
        
        For each horizon, predicts base LERs and then sums to compute aggregates.
        
        Args:
            aggregates: Specific aggregates to compute (None = all in hierarchy)
            
        Returns:
            Dict with predictions and aggregates for each horizon
        """
        # Get base predictions for all horizons
        result = self.predict(include_details=True)
        
        # Build hierarchy from predicted LERs
        h1_preds = result['predictions_by_horizon']['h1']['predictions']
        predicted_base_lers = [p['ler_code'] for p in h1_preds if is_base_ler(p['ler_code'])]
        hierarchy = compute_hierarchy_from_lers(predicted_base_lers)
        
        # Compute aggregates for each horizon
        agg_list = aggregates if aggregates else list(hierarchy.keys())
        
        for horizon_key, horizon_data in result['predictions_by_horizon'].items():
            # Build lookup for this horizon
            base_preds = {p['ler_code']: p['prediction'] for p in horizon_data['predictions']}
            
            agg_results = []
            for agg_name in agg_list:
                if agg_name not in hierarchy:
                    continue
                
                child_lers = hierarchy[agg_name]
                total = sum(base_preds.get(ler, 0) for ler in child_lers)
                
                agg_results.append({
                    'aggregate': agg_name,
                    'month': horizon_data['target_month'],
                    'prediction': float(total),
                    'child_lers': child_lers,
                    'n_children_with_data': sum(1 for ler in child_lers if ler in base_preds)
                })
            
            horizon_data['aggregates'] = agg_results
        
        return result
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model"""
        return {
            'model_path': str(self.model_path),
            'model_version': '3.0',
            'horizons': self.horizons,
            'is_multi_horizon': self.is_multi_horizon,
            'trained_lers': self.model.training_lers,
            'data_path': str(self.data_path),
            'last_data_load': self._last_data_load.isoformat() if self._last_data_load else None,
            'config': {
                'prob_threshold': self.model.config.prob_threshold,
                'safeguard_prob_threshold': self.model.config.safeguard_prob_threshold,
                'safeguard_value_threshold': self.model.config.safeguard_value_threshold,
                'n_estimators': self.model.config.n_estimators,
                'max_depth': self.model.config.max_depth
            }
        }
    
    def predict_from_data(
        self,
        df: pd.DataFrame,
        include_details: bool = False
    ) -> Dict[str, Any]:
        """
        Make predictions from custom data (not from file).
        
        This allows passing historical data directly, similar to the old
        project's prediction interface. Useful for API calls where the
        client provides the data.
        
        Required DataFrame columns:
        - ler_code: str (e.g., '150106')
        - month: datetime/Period (e.g., '2025-10')
        - total_kg: float (waste collected in kg)
        
        Minimum 4 consecutive months of history required per LER.
        
        Args:
            df: DataFrame with historical data
            include_details: Include gate information in response
            
        Returns:
            Dict with predictions organized by horizon and metadata
        """
        # Validate required columns
        required_cols = ['ler_code', 'month', 'total_kg']
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            # Try to map common column names
            if 'total_waste_collected' in df.columns and 'total_kg' in missing:
                df = df.copy()
                df['total_kg'] = df['total_waste_collected']
                missing.remove('total_kg')
            if missing:
                raise ValueError(f"Missing required columns: {missing}")
        
        # Ensure month is datetime
        df = df.copy()
        if not pd.api.types.is_datetime64_any_dtype(df['month']):
            df['month'] = pd.to_datetime(df['month'])
        
        # Validate minimum data
        for ler in df['ler_code'].unique():
            ler_data = df[df['ler_code'] == ler]
            if len(ler_data) < self.model.config.min_feature_months:
                raise ValueError(
                    f"LER {ler} has {len(ler_data)} months of data, "
                    f"but {self.model.config.min_feature_months} required"
                )
        
        # Get origin month
        origin_month = df['month'].max()
        logger.info(f"Making predictions from custom data, origin: {origin_month.strftime('%Y-%m')}")
        
        # Get predictions directly from model
        preds_df = self.model.predict(df)
        
        if len(preds_df) == 0:
            raise ValueError("No predictions generated - check data format")
        
        # Format response (same as predict())
        predictions_by_horizon = {}
        
        for h in self.horizons:
            target_month = origin_month + relativedelta(months=h)
            pred_col = f'pred_h{h}'
            gate_col = f'gate_h{h}'
            
            h_predictions = []
            for _, row in preds_df.iterrows():
                pred_val = row[pred_col] if pd.notna(row.get(pred_col)) else 0.0
                
                pred_entry = {
                    'ler_code': row['ler_code'],
                    'month': target_month.strftime('%Y-%m'),
                    'prediction': float(pred_val)
                }
                
                if include_details and gate_col in preds_df.columns:
                    pred_entry['gate_applied'] = row[gate_col]
                
                h_predictions.append(pred_entry)
            
            predictions_by_horizon[f'h{h}'] = {
                'horizon': h,
                'target_month': target_month.strftime('%Y-%m'),
                'predictions': h_predictions
            }
        
        return {
            'predictions_by_horizon': predictions_by_horizon,
            'metadata': {
                'model_version': '3.0',
                'timestamp': datetime.now().isoformat(),
                'origin_month': origin_month.strftime('%Y-%m'),
                'horizons': self.horizons,
                'n_lers': len(preds_df),
                'data_source': 'custom'
            }
        }


def predict_from_dataframe(
    model_path: str,
    df: pd.DataFrame,
    include_details: bool = False
) -> Dict[str, Any]:
    """
    Standalone function to predict from a DataFrame without loading data from file.
    
    This is the recommended way to call the model from external code when
    you already have the historical data.
    
    Args:
        model_path: Path to the saved model
        df: DataFrame with columns [ler_code, month, total_kg]
        include_details: Include gate information
        
    Returns:
        Dict with predictions
        
    Example:
        >>> import pandas as pd
        >>> df = pd.DataFrame({
        ...     'ler_code': ['150106'] * 4,
        ...     'month': pd.date_range('2025-09', periods=4, freq='MS'),
        ...     'total_kg': [10000, 12000, 11000, 13000]
        ... })
        >>> result = predict_from_dataframe('models/model.joblib', df)
    """
    from final_model import WasteForecastModel
    
    model = WasteForecastModel.load(model_path)
    
    # Create a minimal service wrapper
    class MinimalService:
        def __init__(self, m):
            self.model = m
            self.horizons = m.horizons
    
    service = MinimalService(model)
    
    # Reuse the predict_from_data logic
    # Validate required columns
    required_cols = ['ler_code', 'month', 'total_kg']
    df = df.copy()
    
    if 'total_waste_collected' in df.columns and 'total_kg' not in df.columns:
        df['total_kg'] = df['total_waste_collected']
    
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    # Ensure month is datetime
    if not pd.api.types.is_datetime64_any_dtype(df['month']):
        df['month'] = pd.to_datetime(df['month'])
    
    # Get predictions
    origin_month = df['month'].max()
    preds_df = model.predict(df)
    
    if len(preds_df) == 0:
        raise ValueError("No predictions generated")
    
    # Format response
    predictions_by_horizon = {}
    
    for h in model.horizons:
        target_month = origin_month + relativedelta(months=h)
        pred_col = f'pred_h{h}'
        gate_col = f'gate_h{h}'
        
        h_predictions = []
        for _, row in preds_df.iterrows():
            pred_val = row[pred_col] if pd.notna(row.get(pred_col)) else 0.0
            
            pred_entry = {
                'ler_code': row['ler_code'],
                'month': target_month.strftime('%Y-%m'),
                'prediction': float(pred_val)
            }
            
            if include_details and gate_col in preds_df.columns:
                pred_entry['gate_applied'] = row[gate_col]
            
            h_predictions.append(pred_entry)
        
        predictions_by_horizon[f'h{h}'] = {
            'horizon': h,
            'target_month': target_month.strftime('%Y-%m'),
            'predictions': h_predictions
        }
    
    return {
        'predictions_by_horizon': predictions_by_horizon,
        'metadata': {
            'model_version': '3.0',
            'timestamp': datetime.now().isoformat(),
            'origin_month': origin_month.strftime('%Y-%m'),
            'horizons': model.horizons,
            'n_lers': len(preds_df)
        }
    }


def make_prediction(
    model_path: str,
    data_path: str,
    ler_codes: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Convenience function for one-off predictions.
    
    Returns:
        DataFrame with columns [ler_code, month, prediction, horizon]
    """
    service = PredictionService(model_path, data_path)
    result = service.predict(ler_codes)
    
    rows = []
    for h_key, h_data in result['predictions_by_horizon'].items():
        horizon = int(h_key[1])
        for pred in h_data['predictions']:
            rows.append({
                'ler_code': pred['ler_code'],
                'month': pred['month'],
                'prediction': pred['prediction'],
                'horizon': horizon
            })
    
    return pd.DataFrame(rows)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Make waste predictions')
    parser.add_argument('--model', default='models/waste_forecast_model.joblib',
                        help='Path to model file')
    parser.add_argument('--data', default='data/demo_daily_metrics.csv',
                        help='Path to data file')
    parser.add_argument('--ler', nargs='*', help='Specific LER codes')
    parser.add_argument('--aggregates', action='store_true', help='Include aggregates')
    parser.add_argument('--horizon', type=int, choices=[1, 2, 3],
                        help='Single horizon to show (default: all)')
    
    args = parser.parse_args()
    
    # Configure logging
    logging.basicConfig(
        format='%(asctime)s %(levelname)s: %(message)s',
        level=logging.INFO,
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    service = PredictionService(args.model, args.data)
    
    if args.aggregates:
        result = service.predict_with_aggregates()
    else:
        result = service.predict(args.ler, include_details=True)
    
    print(f"\nPredictions (origin: {result['metadata']['origin_month']})")
    print("=" * 60)
    
    horizons_to_show = [args.horizon] if args.horizon else service.horizons
    
    for h in horizons_to_show:
        h_key = f'h{h}'
        h_data = result['predictions_by_horizon'][h_key]
        print(f"\nH{h} - Target: {h_data['target_month']}")
        print("-" * 40)
        
        for pred in h_data['predictions']:
            gate = pred.get('gate_applied', '')
            gate_str = f" [{gate}]" if gate else ""
            print(f"  {pred['ler_code']}: {pred['prediction']:>10,.0f} kg{gate_str}")
        
        if 'aggregates' in h_data:
            print("\n  Aggregates:")
            for agg in h_data['aggregates']:
                print(f"    {agg['aggregate']}: {agg['prediction']:,.0f} kg")
    
    print(f"\nTotal LERs: {result['metadata']['n_lers']}")
