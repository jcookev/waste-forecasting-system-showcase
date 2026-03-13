"""
Configuration Management for Waste Forecasting System

Handles environment variables, paths, and deployment settings.
"""

import os
import logging
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================

logging.basicConfig(
    format='%(asctime)s %(levelname)s %(name)s: %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# =============================================================================
# PATHS
# =============================================================================

# Project root directory
PROJECT_ROOT = Path(__file__).parent

# Data directory
DATA_DIR = PROJECT_ROOT / 'data'

# Models directory
MODELS_DIR = PROJECT_ROOT / 'models'

# Default data file
DEFAULT_DATA_FILE = os.getenv(
    'DATA_FILE', 
    str(DATA_DIR / 'demo_daily_metrics.csv')
)

# Default model file
DEFAULT_MODEL_FILE = os.getenv(
    'MODEL_FILE',
    str(MODELS_DIR / 'waste_forecast_model.joblib')
)

# =============================================================================
# ENVIRONMENT SETTINGS (matching src/config.py pattern)
# =============================================================================

# Remote execution flags (same as src/config.py)
run_on_sagemaker = os.getenv('SEND_TO_SAGEMAKER', 'False') == 'True'
send_to_mlflow = os.getenv('SEND_TO_MLFLOW', 'False') == 'True'

logger.info(f"Run on SageMaker: {run_on_sagemaker}")
logger.info(f"Send to MLflow: {send_to_mlflow}")

# Deployment mode
ENVIRONMENT = os.getenv('ENVIRONMENT', 'development')
DEBUG = os.getenv('DEBUG', 'False').lower() == 'true'

# API settings
API_HOST = os.getenv('API_HOST', '0.0.0.0')
API_PORT = int(os.getenv('API_PORT', 8085))

# MLflow settings (optional)
MLFLOW_TRACKING_URI = os.getenv('ML_FLOW_URI', None)
MLFLOW_EXPERIMENT_NAME = os.getenv('MLFLOW_EXPERIMENT', 'waste_forecasting')


def get_mlflow_uri():
    """Get MLflow tracking URI from environment (same as src/config.py)"""
    return MLFLOW_TRACKING_URI


def get_sagemaker_config():
    """Get SageMaker configuration from environment variables (same as src/config.py)"""
    return {
        'region': os.getenv('SAGEMAKER_REGION', 'eu-west-3'),
        'role': os.getenv('SAGEMAKER_ROLE'),
        'instance_type': os.getenv('INSTANCE_TYPE', 'ml.g4dn.2xlarge'),
        'mlflow_uri': os.getenv('ML_FLOW_SAGEMAKER_ARN')
    }

# =============================================================================
# MODEL DEFAULTS
# =============================================================================

# These match ModelConfig defaults in final_model.py
MODEL_DEFAULTS = {
    'n_estimators': 200,
    'max_depth': 3,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'prob_threshold': 0.4,
    'safeguard_prob_threshold': 0.5,
    'safeguard_value_threshold': 1000.0,
    'min_history_months': 18,
    'min_feature_months': 4,
}

# =============================================================================
# VALIDATION
# =============================================================================

def validate_paths():
    """Validate that required paths exist"""
    issues = []
    
    if not DATA_DIR.exists():
        issues.append(f"Data directory not found: {DATA_DIR}")
    
    if not MODELS_DIR.exists():
        issues.append(f"Models directory not found: {MODELS_DIR}")
    
    if issues:
        for issue in issues:
            logger.warning(issue)
    
    return len(issues) == 0


def get_data_path() -> str:
    """Get the configured data path, creating directories if needed"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DEFAULT_DATA_FILE


def get_model_path() -> str:
    """Get the configured model path, creating directories if needed"""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return DEFAULT_MODEL_FILE


# =============================================================================
# LOGGING HELPERS
# =============================================================================

def get_logger(name: str) -> logging.Logger:
    """Get a configured logger for a module"""
    return logging.getLogger(name)


# =============================================================================
# PRINT CONFIG ON IMPORT (for debugging)
# =============================================================================

if __name__ == '__main__':
    print("\n=== Waste Forecasting System Configuration ===\n")
    print(f"Environment: {ENVIRONMENT}")
    print(f"Debug: {DEBUG}")
    print(f"Project Root: {PROJECT_ROOT}")
    print(f"Data Directory: {DATA_DIR}")
    print(f"Models Directory: {MODELS_DIR}")
    print(f"Default Data File: {DEFAULT_DATA_FILE}")
    print(f"Default Model File: {DEFAULT_MODEL_FILE}")
    print(f"API: {API_HOST}:{API_PORT}")
    print(f"MLflow URI: {MLFLOW_TRACKING_URI or 'Not configured'}")
    print(f"\nPaths valid: {validate_paths()}")
