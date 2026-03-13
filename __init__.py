"""
Waste Forecasting System
========================

A production-ready waste collection prediction system using 
RandomForest with hybrid gating for zero-inflated time series.

Main Components:
- final_model.py: WasteForecastModel class for training and prediction
- prediction.py: PredictionService for production inference
- data_loader.py: Data loading and preprocessing utilities
- config.py: Environment and path configuration
- deploy/: Flask HTTP service for API deployment

Quick Start:
    from waste_forecasting_system import WasteForecastModel, PredictionService
    
    # Train a model
    model = WasteForecastModel()
    model.fit(training_data)
    model.save('model.joblib')
    
    # Make predictions
    service = PredictionService('model.joblib', 'data.csv')
    result = service.predict('2026-02')

LER Code Handling:
    # Dynamic detection (PREFERRED - handles new LERs automatically)
    from waste_forecasting_system import is_base_ler, get_base_lers_from_data
    
    base_lers = get_base_lers_from_data(df)  # Gets all 6-digit LERs from data
    is_base = is_base_ler('200101')  # True
    is_base = is_base_ler('20ALLALL')  # False (aggregate)
"""

from .final_model import (
    WasteForecastModel,
    ModelConfig,
    FeatureEngineer,
    Metrics,
    WalkForwardValidator
)

from .data_loader import (
    # Data loading
    load_and_aggregate_data,
    load_base_lers_only,
    filter_to_base_lers,
    compute_aggregates,
    validate_data_for_prediction,
    # Dynamic LER utilities (PREFERRED for production)
    is_base_ler,
    is_aggregate_ler,
    get_base_lers_from_data,
    compute_hierarchy_from_lers,
)

from .prediction import (
    PredictionService,
    make_prediction
)

__version__ = '2.2.0'  # Production-ready release

__all__ = [
    # Model
    'WasteForecastModel',
    'ModelConfig',
    'FeatureEngineer',
    'Metrics',
    'WalkForwardValidator',
    # Data loading
    'load_and_aggregate_data',
    'load_base_lers_only',
    'filter_to_base_lers',
    'compute_aggregates',
    'validate_data_for_prediction',
    # Dynamic LER utilities (PREFERRED)
    'is_base_ler',
    'is_aggregate_ler',
    'get_base_lers_from_data',
    'compute_hierarchy_from_lers',
    # Prediction
    'PredictionService',
    'make_prediction',
]


# =============================================================================
# DEPRECATED: Legacy constants for backward compatibility ONLY
# =============================================================================
# These are kept for old code that imports them, but new code should NOT use them.
# They are static snapshots that won't include new LERs added to data.

def __getattr__(name):
    """Lazy loading for deprecated constants with warning."""
    import warnings
    
    deprecated = {'BASE_LERS', 'AGGREGATE_LERS', 'HIERARCHY'}
    
    if name in deprecated:
        warnings.warn(
            f"{name} is deprecated. Use dynamic functions instead:\n"
            f"  - get_base_lers_from_data(df) instead of BASE_LERS\n"
            f"  - compute_hierarchy_from_lers(lers) instead of HIERARCHY\n"
            f"  - is_base_ler(code) / is_aggregate_ler(code) for checking",
            DeprecationWarning,
            stacklevel=2
        )
        from . import data_loader
        return getattr(data_loader, name)
    
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
