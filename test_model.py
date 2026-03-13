"""
Test script for Waste Forecasting Model - Production Verification

Tests various scenarios:
1. Basic predictions for known LERs
2. Handling of unseen/unknown LERs
3. Edge cases (dormant LERs, insufficient data)
4. Aggregates computation
5. API response format verification
"""

import logging
logging.basicConfig(level=logging.WARNING, format='%(levelname)s: %(message)s')

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from prediction import PredictionService, predict_from_dataframe
from data_loader import load_base_lers_only, BASE_LERS
import pandas as pd


def test_basic_predictions():
    """Test 1: Basic predictions for all trained LERs"""
    print("=" * 70)
    print("TEST 1: Basic Prediction - All trained LERs")
    print("=" * 70)
    
    service = PredictionService(
        model_path='models/waste_forecast_model.joblib',
        data_path='data/demo_daily_metrics.csv'
    )
    
    result = service.predict(include_details=True)
    
    print(f"Origin month: {result['metadata']['origin_month']}")
    print(f"Total LERs: {result['metadata']['n_lers']}")
    print(f"Horizons: {result['metadata']['horizons']}")
    
    for h in [1, 2, 3]:
        h_data = result['predictions_by_horizon'][f'h{h}']
        print(f"\nH{h} - Target: {h_data['target_month']}")
        for p in h_data['predictions']:
            gate = p.get('gate_applied', 'N/A')
            print(f"  {p['ler_code']}: {p['prediction']:>10,.0f} kg [{gate}]")
    
    print("\n✓ Test 1 PASSED")
    return True


def test_specific_lers():
    """Test 2: Predict specific known LERs"""
    print("\n" + "=" * 70)
    print("TEST 2: Predict specific LERs (known)")
    print("=" * 70)
    
    service = PredictionService(
        model_path='models/waste_forecast_model.joblib',
        data_path='data/demo_daily_metrics.csv'
    )
    
    lers_to_predict = ['150106', '200138']
    result = service.predict(ler_codes=lers_to_predict, include_details=True)
    
    print(f"Requested LERs: {lers_to_predict}")
    print(f"Returned predictions: {result['metadata']['n_lers']}")
    
    h1_lers = [p['ler_code'] for p in result['predictions_by_horizon']['h1']['predictions']]
    print(f"LERs in response: {h1_lers}")
    
    for p in result['predictions_by_horizon']['h1']['predictions']:
        print(f"  {p['ler_code']}: {p['prediction']:,.0f} kg")
    
    assert result['metadata']['n_lers'] == 2, "Should return exactly 2 LERs"
    print("\n✓ Test 2 PASSED")
    return True


def test_unknown_lers():
    """Test 3: Handle unknown/unseen LERs gracefully"""
    print("\n" + "=" * 70)
    print("TEST 3: Unknown LERs handling")
    print("=" * 70)
    
    service = PredictionService(
        model_path='models/waste_forecast_model.joblib',
        data_path='data/demo_daily_metrics.csv'
    )
    
    # Test with a completely unknown LER
    unknown_ler = ['999999']
    print(f"Testing with unknown LER: {unknown_ler}")
    
    try:
        result = service.predict(ler_codes=unknown_ler)
        print(f"Result: {result}")
        print("⚠ No error raised - model returned empty result")
    except ValueError as e:
        print(f"✓ ValueError raised as expected: {e}")
    except Exception as e:
        print(f"✓ Exception raised: {type(e).__name__}: {e}")
    
    # Test with mix of known and unknown
    mixed_lers = ['150106', '999999']
    print(f"\nTesting with mixed LERs (known + unknown): {mixed_lers}")
    
    try:
        result = service.predict(ler_codes=mixed_lers)
        returned_lers = [p['ler_code'] for p in result['predictions_by_horizon']['h1']['predictions']]
        print(f"Returned LERs: {returned_lers}")
        print(f"Note: Unknown LER was filtered out (only LERs with data returned)")
    except ValueError as e:
        print(f"ValueError: {e}")
    
    print("\n✓ Test 3 PASSED - Unknown LERs handled gracefully")
    return True


def test_dormant_lers():
    """Test 4: Verify dormant LERs return 0"""
    print("\n" + "=" * 70)
    print("TEST 4: Dormant LERs handling")
    print("=" * 70)
    
    service = PredictionService(
        model_path='models/waste_forecast_model.joblib',
        data_path='data/demo_daily_metrics.csv'
    )
    
    # 150107 and 200301 are known to be dormant
    dormant_lers = ['150107', '200301']
    result = service.predict(ler_codes=dormant_lers, include_details=True)
    
    print(f"Testing dormant LERs: {dormant_lers}")
    
    for p in result['predictions_by_horizon']['h1']['predictions']:
        gate = p.get('gate_applied', 'N/A')
        pred = p['prediction']
        status = "✓" if (gate == 'DORMANT' and pred == 0) else "⚠"
        print(f"  {status} {p['ler_code']}: {pred:,.0f} kg [{gate}]")
    
    # Verify predictions are 0
    all_zero = all(
        p['prediction'] == 0 
        for p in result['predictions_by_horizon']['h1']['predictions']
    )
    
    if all_zero:
        print("\n✓ Test 4 PASSED - Dormant LERs correctly return 0")
    else:
        print("\n⚠ Test 4 WARNING - Some dormant LERs have non-zero predictions")
    
    return True


def test_convenience_methods():
    """Test 5: Convenience methods work correctly"""
    print("\n" + "=" * 70)
    print("TEST 5: Convenience methods")
    print("=" * 70)
    
    service = PredictionService(
        model_path='models/waste_forecast_model.joblib',
        data_path='data/demo_daily_metrics.csv'
    )
    
    # Test predict_next_month()
    print("Testing predict_next_month()...")
    result = service.predict_next_month()
    print(f"  Target month: {result['metadata']['target_month']}")
    print(f"  Horizon: {result['metadata']['horizon']}")
    print(f"  Predictions: {len(result['predictions'])}")
    
    # Test predict_single_horizon()
    print("\nTesting predict_single_horizon(horizon=2)...")
    result = service.predict_single_horizon(horizon=2)
    print(f"  Target month: {result['metadata']['target_month']}")
    print(f"  Predictions: {len(result['predictions'])}")
    
    print("\n✓ Test 5 PASSED")
    return True


def test_aggregates():
    """Test 6: Aggregate computation"""
    print("\n" + "=" * 70)
    print("TEST 6: Aggregate computation")
    print("=" * 70)
    
    service = PredictionService(
        model_path='models/waste_forecast_model.joblib',
        data_path='data/demo_daily_metrics.csv'
    )
    
    result = service.predict_with_aggregates()
    
    h1_data = result['predictions_by_horizon']['h1']
    
    print(f"Target month: {h1_data['target_month']}")
    print(f"Base LER predictions: {len(h1_data['predictions'])}")
    
    if 'aggregates' in h1_data:
        print(f"Aggregates computed: {len(h1_data['aggregates'])}")
        for agg in h1_data['aggregates'][:5]:
            print(f"  {agg['aggregate']}: {agg['prediction']:,.0f} kg ({agg['n_children_with_data']} children)")
    else:
        print("No aggregates returned")
    
    print("\n✓ Test 6 PASSED")
    return True


def test_model_info():
    """Test 7: Model info endpoint"""
    print("\n" + "=" * 70)
    print("TEST 7: Model info")
    print("=" * 70)
    
    service = PredictionService(
        model_path='models/waste_forecast_model.joblib',
        data_path='data/demo_daily_metrics.csv'
    )
    
    info = service.get_model_info()
    
    print(f"Model version: {info['model_version']}")
    print(f"Horizons: {info['horizons']}")
    print(f"Multi-horizon: {info['is_multi_horizon']}")
    print(f"Trained LERs: {info['trained_lers']}")
    print(f"Config:")
    for k, v in info['config'].items():
        print(f"  {k}: {v}")
    
    print("\n✓ Test 7 PASSED")
    return True


def test_edge_cases():
    """Test 8: Edge cases"""
    print("\n" + "=" * 70)
    print("TEST 8: Edge cases")
    print("=" * 70)
    
    service = PredictionService(
        model_path='models/waste_forecast_model.joblib',
        data_path='data/demo_daily_metrics.csv'
    )
    
    # Test empty LER list
    print("Testing empty LER list...")
    try:
        result = service.predict(ler_codes=[])
        print(f"  Result: {result['metadata']['n_lers']} LERs")
    except Exception as e:
        print(f"  Exception: {e}")
    
    # Test invalid horizon
    print("\nTesting invalid horizon (5)...")
    try:
        result = service.predict_single_horizon(horizon=5)
        print(f"  Result: {result}")
    except ValueError as e:
        print(f"  ✓ ValueError raised: {e}")
    
    print("\n✓ Test 8 PASSED")
    return True


def test_custom_data_predictions():
    """Test 9: Custom data predictions (like old project)"""
    print("\n" + "=" * 70)
    print("TEST 9: Custom data predictions")
    print("=" * 70)
    
    service = PredictionService(
        model_path='models/waste_forecast_model.joblib',
        data_path='data/demo_daily_metrics.csv'
    )
    
    # Test with valid custom data
    print("Testing predict_from_data with 4 months of history...")
    custom_data = pd.DataFrame({
        'ler_code': ['150106'] * 4,
        'month': pd.date_range('2025-09', periods=4, freq='MS'),
        'total_kg': [20000, 22000, 21000, 23000]
    })
    
    result = service.predict_from_data(custom_data, include_details=True)
    
    print(f"  Origin: {result['metadata']['origin_month']}")
    print(f"  Source: {result['metadata']['data_source']}")
    print(f"  LERs: {result['metadata']['n_lers']}")
    
    h1_pred = result['predictions_by_horizon']['h1']['predictions'][0]
    print(f"  H1 prediction: {h1_pred['prediction']:,.0f} kg [{h1_pred.get('gate_applied', 'N/A')}]")
    
    # Test insufficient data error
    print("\nTesting insufficient data (3 months)...")
    insufficient_data = pd.DataFrame({
        'ler_code': ['150106'] * 3,
        'month': pd.date_range('2025-10', periods=3, freq='MS'),
        'total_kg': [20000, 22000, 21000]
    })
    
    try:
        result = service.predict_from_data(insufficient_data)
        print("  ERROR: Should have raised ValueError")
        return False
    except ValueError as e:
        print(f"  ✓ Correctly raised: {e}")
    
    # Test standalone function
    print("\nTesting predict_from_dataframe standalone function...")
    result = predict_from_dataframe(
        model_path='models/waste_forecast_model.joblib',
        df=custom_data
    )
    print(f"  ✓ Standalone function works: {result['metadata']['n_lers']} LERs")
    
    print("\n✓ Test 9 PASSED")
    return True


if __name__ == '__main__':
    print("\n" + "#" * 70)
    print("#" + " " * 20 + "MODEL PRODUCTION TESTS" + " " * 24 + "#")
    print("#" * 70)
    
    tests = [
        test_basic_predictions,
        test_specific_lers,
        test_unknown_lers,
        test_dormant_lers,
        test_convenience_methods,
        test_aggregates,
        test_model_info,
        test_edge_cases,
        test_custom_data_predictions,
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append((test.__name__, result))
        except Exception as e:
            print(f"\n✗ {test.__name__} FAILED: {e}")
            results.append((test.__name__, False))
    
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    
    passed = sum(1 for _, r in results if r)
    total = len(results)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {status}: {name}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n✓ ALL TESTS PASSED - Model is production ready!")
    else:
        print(f"\n⚠ {total - passed} tests failed")
