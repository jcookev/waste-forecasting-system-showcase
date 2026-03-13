"""
HTTP Service for Waste Forecasting API

Production Flask service for making waste collection predictions.
Loads a trained WasteForecastModel and exposes REST endpoints.

Follows the same pattern as src/deploy/http_service.py for consistency:
- Supports loading models from local files or MLflow
- Same port (8085) and API structure
- Environment-based configuration

Run locally: python -m deploy.http_service
Docker: See Dockerfile in project root
"""

from flask import Flask, request, jsonify
import os
import sys
import logging
import pandas as pd
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from final_model import WasteForecastModel
from prediction import PredictionService, predict_from_dataframe

# Configure logging
logging.basicConfig(
    format='%(asctime)s %(levelname)s %(name)s: %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Configuration from environment
MODEL_PATH = os.getenv('MODEL_PATH', 'models/waste_forecast_model.joblib')
DATA_PATH = os.getenv('DATA_PATH', 'data/demo_daily_metrics.csv')

prediction_service = None


def get_prediction_service():
    """Lazy initialization of prediction service."""
    global prediction_service
    if prediction_service is None:
        logger.info(f"Loading model from {MODEL_PATH}")
        logger.info(f"Using data from {DATA_PATH}")
        prediction_service = PredictionService(
            model_path=MODEL_PATH,
            data_path=DATA_PATH
        )
        logger.info("Prediction service initialized successfully")
    return prediction_service


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint for load balancers"""
    return jsonify({'status': 'healthy', 'timestamp': datetime.now().isoformat()})


@app.route('/predict', methods=['POST'])
def predict():
    """
    Make multi-horizon predictions for specified LERs.
    
    The model predicts from the latest data origin month:
    - H1: next month (origin + 1)
    - H2: two months ahead (origin + 2)
    - H3: three months ahead (origin + 3)
    
    Request JSON:
    {
        "ler_codes": ["150106", "200138"],  # Optional, defaults to all trained LERs
        "include_details": false,            # Optional: include gate info
        "horizon": 1                         # Optional: single horizon (1, 2, or 3)
    }
    
    Response JSON:
    {
        "predictions_by_horizon": {
            "h1": {
                "horizon": 1,
                "target_month": "2026-01",
                "predictions": [
                    {"ler_code": "150106", "month": "2026-01", "prediction": 12345.67},
                    ...
                ]
            },
            ...
        },
        "metadata": {
            "model_version": "3.0",
            "timestamp": "2026-01-21T12:00:00",
            "origin_month": "2025-12"
        }
    }
    """
    try:
        data = request.json or {}
        
        ler_codes = data.get('ler_codes')
        include_details = data.get('include_details', False)
        horizon = data.get('horizon')
        
        service = get_prediction_service()
        
        if horizon is not None:
            # Single horizon requested
            result = service.predict_single_horizon(
                horizon=int(horizon),
                ler_codes=ler_codes,
                include_details=include_details
            )
        else:
            # All horizons
            result = service.predict(
                ler_codes=ler_codes,
                include_details=include_details
            )
        
        return jsonify(result)
    
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        logger.exception(f"Prediction error: {e}")
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/predict/custom', methods=['POST'])
def predict_custom():
    """
    Make predictions from custom historical data.
    
    This endpoint allows passing historical data directly instead of using
    the server's data file. Similar to the old project's prediction interface.
    
    Request JSON:
    {
        "data": [
            {"ler_code": "150106", "month": "2025-09", "total_kg": 10000},
            {"ler_code": "150106", "month": "2025-10", "total_kg": 12000},
            {"ler_code": "150106", "month": "2025-11", "total_kg": 11000},
            {"ler_code": "150106", "month": "2025-12", "total_kg": 13000}
        ],
        "include_details": false  # Optional
    }
    
    Note: Minimum 4 consecutive months of history required per LER.
    
    Response: Same format as /predict endpoint
    """
    try:
        data = request.json
        
        if not data or 'data' not in data:
            return jsonify({'error': 'Missing "data" field with historical records'}), 400
        
        records = data['data']
        if not records or not isinstance(records, list):
            return jsonify({'error': '"data" must be a non-empty array of records'}), 400
        
        include_details = data.get('include_details', False)
        
        # Convert to DataFrame
        df = pd.DataFrame(records)
        
        # Use the service's predict_from_data method
        service = get_prediction_service()
        result = service.predict_from_data(df, include_details=include_details)
        
        return jsonify(result)
    
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        logger.exception(f"Prediction error: {e}")
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/predict/next', methods=['GET'])
def predict_next():
    """
    Get predictions for the next month (H1) based on latest data.
    
    Query params:
        ler_codes: comma-separated LER codes (optional)
    
    Response: predictions for H1 only
    """
    try:
        ler_codes_param = request.args.get('ler_codes')
        ler_codes = ler_codes_param.split(',') if ler_codes_param else None
        
        service = get_prediction_service()
        result = service.predict_next_month(ler_codes=ler_codes)
        
        return jsonify(result)
    
    except Exception as e:
        logger.exception(f"Prediction error: {e}")
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/predict/aggregate', methods=['GET', 'POST'])
def predict_aggregate():
    """
    Get predictions with aggregate rollups (ALLALLALL, 20ALLALL, etc.)
    
    Aggregates are computed bottom-up from base LER predictions.
    
    Request JSON (POST) or Query params (GET):
        aggregates: list of aggregate codes to compute (optional, defaults to all)
    """
    try:
        if request.method == 'POST':
            data = request.json or {}
            aggregates = data.get('aggregates')
        else:
            agg_param = request.args.get('aggregates')
            aggregates = agg_param.split(',') if agg_param else None
        
        service = get_prediction_service()
        result = service.predict_with_aggregates(aggregates=aggregates)
        
        return jsonify(result)
    
    except Exception as e:
        logger.exception(f"Prediction error: {e}")
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/model/info', methods=['GET'])
def model_info():
    """Get information about the loaded model"""
    try:
        service = get_prediction_service()
        return jsonify(service.get_model_info())
    except Exception as e:
        logger.exception(f"Error getting model info: {e}")
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/model/lers', methods=['GET'])
def model_lers():
    """Get list of LERs the model was trained on"""
    try:
        service = get_prediction_service()
        return jsonify({
            'trained_lers': service.model.training_lers,
            'n_lers': len(service.model.training_lers)
        })
    except Exception as e:
        logger.exception(f"Error getting LERs: {e}")
        return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    port = int(os.getenv('PORT', 8085))
    debug = os.getenv('DEBUG', 'False').lower() == 'true'
    
    logger.info(f"Starting Waste Forecasting API on port {port}")
    app.run(host='0.0.0.0', port=port, debug=debug)
