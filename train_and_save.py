"""
================================================================================
WASTE FORECASTING MODEL - TRAINING AND VALIDATION SCRIPT
================================================================================
Version: 3.0
Date: January 2026

Run this script to:
1. Validate model accuracy with walk-forward testing
2. Train production model on full data
3. Generate per-LER accuracy reports

Usage:
    python train_and_save.py                    # Validate + Train multi-horizon
    python train_and_save.py --train-only       # Skip validation, just train
    python train_and_save.py --validate-only    # Only run validation
    python train_and_save.py --horizons 1       # Single-horizon model
    python train_and_save.py --horizons 1 2 3   # Multi-horizon model (default)
================================================================================
"""

import os
import argparse
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any

from final_model import (
    WasteForecastModel, 
    ModelConfig, 
    WalkForwardValidator, 
    Metrics
)
from data_loader import load_base_lers_only, validate_data_for_prediction

# Configure logging
logging.basicConfig(
    format='%(asctime)s %(levelname)s: %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Default paths
DEFAULT_DATA_PATH = "data/demo_daily_metrics.csv"
DEFAULT_MODEL_PATH = "models/waste_forecast_model.joblib"


def load_data(data_path: str, exclude_incomplete: bool = True) -> pd.DataFrame:
    """
    Load and prepare data for training/validation.
    
    Args:
        data_path: Path to CSV data file
        exclude_incomplete: If True, exclude last incomplete month
        
    Returns:
        DataFrame ready for training
    """
    logger.info(f"Loading data from {data_path}")
    df = load_base_lers_only(data_path)
    df['total_kg'] = df['total_waste_collected']
    
    if exclude_incomplete:
        # Exclude last month if it appears incomplete (less data than typical)
        max_month = df['month'].max()
        max_month_str = str(max_month)[:7]
        
        # Check if we're in the middle of a month
        today = datetime.now()
        if today.day < 25:  # If we're not near end of month
            current_month = today.strftime('%Y-%m')
            if max_month_str == current_month:
                logger.info(f"Excluding incomplete current month: {max_month_str}")
                df = df[df['month'] < max_month]
    
    return df


def run_validation(
    df: pd.DataFrame,
    horizons: List[int] = [1, 2, 3],
    n_test_months: int = 6
) -> Dict[str, Any]:
    """
    Run walk-forward validation and generate detailed report.
    
    Args:
        df: Training data
        horizons: Forecast horizons to validate
        n_test_months: Number of test months
        
    Returns:
        Dict with validation results
    """
    print("\n" + "=" * 70)
    print("WALK-FORWARD VALIDATION")
    print("=" * 70)
    
    config = ModelConfig()
    validator = WalkForwardValidator(n_test_months=n_test_months)
    
    print(f"\nConfiguration:")
    print(f"  Test months: {n_test_months}")
    print(f"  Horizons: {horizons}")
    print(f"  LERs: {df['ler_code'].nunique()}")
    print(f"  Date range: {df['month'].min().strftime('%Y-%m')} to {df['month'].max().strftime('%Y-%m')}")
    
    print("\nRunning validation...")
    results = validator.validate(df, horizons=horizons, config=config)
    
    # Print aggregate metrics per horizon
    print("\n" + "-" * 70)
    print("AGGREGATE METRICS BY HORIZON")
    print("-" * 70)
    print(f"{'Horizon':<10} {'MAE (kg)':<15} {'WAPE (%)':<12} {'sMAPE (%)':<12} {'Samples':<10}")
    print("-" * 60)
    
    for h in horizons:
        h_key = f'h{h}'
        if h_key in results:
            agg = results[h_key]['aggregate']
            print(f"H{h:<9} {agg['MAE']:>13,.0f} {agg['WAPE']:>10.2f}% {agg['sMAPE']:>10.2f}% {agg['n_samples']:>8}")
    
    # Calculate and print volume-weighted WAPE (excluding low-volume LERs)
    volume_threshold_pct = config.volume_threshold_pct
    print("\n" + "-" * 70)
    print(f"VOLUME-WEIGHTED METRICS (excluding LERs <{volume_threshold_pct}% of volume)")
    print("-" * 70)
    
    for h in horizons:
        h_key = f'h{h}'
        if h_key in results:
            per_ler = results[h_key].get('per_ler', {})
            
            # Calculate total volume
            total_volume = sum(
                data['metrics'].get('total_actual_kg', 0) 
                for data in per_ler.values()
            )
            
            if total_volume > 0:
                # Filter LERs above threshold
                threshold_kg = total_volume * volume_threshold_pct / 100
                included_lers = []
                excluded_lers = []
                
                for ler, data in per_ler.items():
                    ler_volume = data['metrics'].get('total_actual_kg', 0)
                    if ler_volume >= threshold_kg:
                        included_lers.append((ler, data['metrics']))
                    else:
                        excluded_lers.append((ler, ler_volume))
                
                # Calculate volume-weighted WAPE
                if included_lers:
                    total_mae = sum(
                        m.get('MAE', 0) * m.get('n_samples', 0) 
                        for _, m in included_lers
                    )
                    total_actual = sum(
                        m.get('total_actual_kg', 0) 
                        for _, m in included_lers
                    )
                    volume_wape = (total_mae / total_actual * 100) if total_actual > 0 else 0
                    
                    included_pct = (total_actual / total_volume * 100)
                    print(f"H{h}: Volume-Weighted WAPE = {volume_wape:.2f}% "
                          f"(covers {included_pct:.1f}% of volume, {len(included_lers)} LERs)")
                    
                    if excluded_lers:
                        excluded_str = ", ".join([f"{ler} ({vol:,.0f} kg)" for ler, vol in excluded_lers])
                        print(f"     Excluded (low-volume): {excluded_str}")
                
                # Store in results for reporting
                results[h_key]['volume_weighted_wape'] = volume_wape if included_lers else None
                results[h_key]['excluded_lers'] = excluded_lers
    
    # Print gate distribution
    print("\n" + "-" * 70)
    print("GATE DISTRIBUTION BY HORIZON")
    print("-" * 70)
    
    for h in horizons:
        h_key = f'h{h}'
        if h_key in results:
            gates = results[h_key]['gate_counts']
            total = sum(gates.values())
            gate_str = ", ".join([f"{k}: {v} ({100*v/total:.0f}%)" for k, v in sorted(gates.items())])
            print(f"H{h}: {gate_str}")
    
    # Print per-LER metrics (only significant volume LERs)
    print("\n" + "-" * 70)
    print(f"PER-LER METRICS (H1) - LERs >= {volume_threshold_pct}% of volume")
    print("-" * 70)
    
    h1_results = results.get('h1', {})
    per_ler = h1_results.get('per_ler', {})
    
    # Calculate threshold
    total_volume = sum(
        data['metrics'].get('total_actual_kg', 0) 
        for data in per_ler.values()
    )
    threshold_kg = total_volume * volume_threshold_pct / 100
    
    print(f"{'LER':<12} {'MAE (kg)':<15} {'WAPE (%)':<12} {'Total Actual':<15} {'Vol %':<8} {'Samples':<8}")
    print("-" * 75)
    
    # Sort by total actual (descending) to show most important LERs first
    ler_items = []
    for ler, data in per_ler.items():
        metrics = data['metrics']
        ler_items.append((ler, metrics))
    
    ler_items.sort(key=lambda x: x[1].get('total_actual_kg', 0), reverse=True)
    
    for ler, metrics in ler_items:
        mae = metrics.get('MAE', 0)
        wape = metrics.get('WAPE', 0)
        total = metrics.get('total_actual_kg', 0)
        samples = metrics.get('n_samples', 0)
        vol_pct = (total / total_volume * 100) if total_volume > 0 else 0
        
        # Mark low-volume LERs
        if total < threshold_kg:
            marker = " *"  # Excluded marker
        else:
            marker = ""
        
        print(f"{ler:<12} {mae:>13,.0f} {wape:>10.2f}% {total:>13,.0f} {vol_pct:>6.1f}% {samples:>6}{marker}")
    
    if any(m.get('total_actual_kg', 0) < threshold_kg for _, m in ler_items):
        print(f"\n* = excluded from volume-weighted metrics (<{volume_threshold_pct}% of total volume)")
    
    return results


def train_model(
    df: pd.DataFrame,
    horizons: List[int] = [1, 2, 3],
    output_path: str = DEFAULT_MODEL_PATH
) -> WasteForecastModel:
    """
    Train model on full data and save.
    
    Args:
        df: Training data
        horizons: Forecast horizons
        output_path: Where to save model
        
    Returns:
        Trained model
    """
    print("\n" + "=" * 70)
    print("TRAINING PRODUCTION MODEL")
    print("=" * 70)
    
    config = ModelConfig()
    model = WasteForecastModel(horizons=horizons, config=config)
    
    print(f"\nTraining on {len(df)} records, {df['ler_code'].nunique()} LERs")
    print(f"Horizons: {horizons}")
    
    model.fit(df)
    
    # Save model
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\nSaving model to {output_path}")
    model.save(str(output_path))
    
    print(f"Trained LERs: {model.training_lers}")
    
    return model


def test_predictions(model: WasteForecastModel, df: pd.DataFrame):
    """Test predictions with the trained model."""
    print("\n" + "=" * 70)
    print("TESTING PREDICTIONS")
    print("=" * 70)
    
    # Get predictions
    preds_df = model.predict(df)
    
    origin = df['month'].max()
    print(f"\nOrigin month: {origin.strftime('%Y-%m')}")
    print(f"Predictions for {len(preds_df)} LERs:\n")
    
    # Format output
    cols = ['ler_code', 'origin_month']
    for h in model.horizons:
        cols.extend([f'pred_h{h}', f'gate_h{h}'])
    
    # Display table
    print(f"{'LER':<10} {'Origin':<12}", end='')
    for h in model.horizons:
        print(f"  {'Pred H'+str(h):<12} {'Gate':<10}", end='')
    print()
    print("-" * (22 + 24 * len(model.horizons)))
    
    for _, row in preds_df.iterrows():
        print(f"{row['ler_code']:<10} {str(row['origin_month'])[:7]:<12}", end='')
        for h in model.horizons:
            pred = row.get(f'pred_h{h}', 0)
            gate = row.get(f'gate_h{h}', 'N/A')
            print(f"  {pred:>10,.0f}  {gate:<10}", end='')
        print()


def generate_report(
    validation_results: Dict[str, Any],
    model: WasteForecastModel,
    df: pd.DataFrame,
    output_file: str = None
):
    """Generate comprehensive accuracy report."""
    print("\n" + "=" * 70)
    print("MODEL PERFORMANCE SUMMARY")
    print("=" * 70)
    
    report_lines = []
    report_lines.append("WASTE FORECASTING MODEL - ACCURACY REPORT")
    report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("=" * 60)
    
    # Overall metrics
    report_lines.append("\n1. OVERALL METRICS BY HORIZON")
    report_lines.append("-" * 40)
    
    for h in model.horizons:
        h_key = f'h{h}'
        if h_key in validation_results:
            agg = validation_results[h_key]['aggregate']
            report_lines.append(f"\nHorizon {h} (origin + {h} month{'s' if h > 1 else ''}):")
            report_lines.append(f"  MAE:      {agg['MAE']:>10,.0f} kg")
            report_lines.append(f"  WAPE:     {agg['WAPE']:>10.2f}%")
            report_lines.append(f"  sMAPE:    {agg['sMAPE']:>10.2f}%")
            report_lines.append(f"  Samples:  {agg['n_samples']:>10}")
            
            # Interpretation
            if agg['WAPE'] < 50:
                quality = "GOOD"
            elif agg['WAPE'] < 75:
                quality = "MODERATE"
            else:
                quality = "NEEDS IMPROVEMENT"
            report_lines.append(f"  Quality:  {quality}")
    
    # Per-LER breakdown
    report_lines.append("\n2. PER-LER METRICS (H1 - Next Month)")
    report_lines.append("-" * 40)
    
    h1_results = validation_results.get('h1', {})
    per_ler = h1_results.get('per_ler', {})
    
    # Sort by total actual
    ler_items = [(ler, data['metrics']) for ler, data in per_ler.items()]
    ler_items.sort(key=lambda x: x[1].get('total_actual_kg', 0), reverse=True)
    
    for ler, metrics in ler_items:
        mae = metrics.get('MAE', 0)
        wape = metrics.get('WAPE', 0)
        total = metrics.get('total_actual_kg', 0)
        
        report_lines.append(f"\n{ler}:")
        report_lines.append(f"  MAE:          {mae:>10,.0f} kg")
        report_lines.append(f"  WAPE:         {wape:>10.2f}%")
        report_lines.append(f"  Total Actual: {total:>10,.0f} kg")
        
        # Interpretation
        if wape == 0 and mae == 0:
            status = "DORMANT (zero values)"
        elif wape < 40:
            status = "EXCELLENT"
        elif wape < 60:
            status = "GOOD"
        elif wape < 80:
            status = "MODERATE"
        else:
            status = "HIGH ERROR"
        report_lines.append(f"  Status:       {status}")
    
    # Model configuration
    report_lines.append("\n3. MODEL CONFIGURATION")
    report_lines.append("-" * 40)
    report_lines.append(f"  Horizons: {model.horizons}")
    report_lines.append(f"  n_estimators: {model.config.n_estimators}")
    report_lines.append(f"  max_depth: {model.config.max_depth}")
    report_lines.append(f"  prob_threshold: {model.config.prob_threshold}")
    report_lines.append(f"  safeguard_prob_threshold: {model.config.safeguard_prob_threshold}")
    report_lines.append(f"  safeguard_value_threshold: {model.config.safeguard_value_threshold}")
    
    # Print report
    report_text = "\n".join(report_lines)
    print(report_text)
    
    # Save to file if requested
    if output_file:
        with open(output_file, 'w') as f:
            f.write(report_text)
        print(f"\nReport saved to {output_file}")
    
    return report_text


def main():
    parser = argparse.ArgumentParser(description='Train and validate waste forecasting model')
    parser.add_argument('--data', default=DEFAULT_DATA_PATH, help='Path to data file')
    parser.add_argument('--output', default=DEFAULT_MODEL_PATH, help='Path to save model')
    parser.add_argument('--horizons', nargs='+', type=int, default=[1, 2, 3],
                        help='Forecast horizons (default: 1 2 3)')
    parser.add_argument('--test-months', type=int, default=6,
                        help='Number of test months for validation')
    parser.add_argument('--train-only', action='store_true',
                        help='Skip validation, only train')
    parser.add_argument('--validate-only', action='store_true',
                        help='Only run validation, no training')
    parser.add_argument('--report', default=None,
                        help='Path to save accuracy report')
    
    args = parser.parse_args()
    
    # Load data
    df = load_data(args.data)
    
    print("\n" + "#" * 70)
    print("#" + " " * 20 + "WASTE FORECASTING SYSTEM" + " " * 22 + "#")
    print("#" * 70)
    print(f"\nData: {len(df)} records, {df['ler_code'].nunique()} LERs")
    print(f"Date range: {df['month'].min().strftime('%Y-%m')} to {df['month'].max().strftime('%Y-%m')}")
    print(f"Horizons: {args.horizons}")
    
    validation_results = None
    model = None
    
    # Run validation
    if not args.train_only:
        validation_results = run_validation(
            df, 
            horizons=args.horizons, 
            n_test_months=args.test_months
        )
    
    # Train model
    if not args.validate_only:
        model = train_model(df, horizons=args.horizons, output_path=args.output)
        
        # Test predictions
        test_predictions(model, df)
    
    # Generate report
    if validation_results and model:
        generate_report(
            validation_results, 
            model, 
            df,
            output_file=args.report
        )
    
    print("\n" + "=" * 70)
    print("COMPLETE")
    print("=" * 70)


if __name__ == '__main__':
    main()
