"""
Data Loading Utilities for Waste Forecasting System

Handles loading and preprocessing of waste collection data.
Provides consistent data access across training and prediction.
"""

import json
import re
import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Optional, List, Dict, Set

logger = logging.getLogger(__name__)

# =============================================================================
# LER CODE UTILITIES (DYNAMIC - no hardcoding!)
# =============================================================================

def is_base_ler(ler_code: str) -> bool:
    """
    Check if a LER code is a base (leaf) code vs an aggregate.
    
    Base LERs are 6-digit numeric codes (e.g., '150106', '200101')
    Aggregates contain 'ALL' (e.g., 'ALLALLALL', '15ALLALL', '1501ALL')
    
    This is dynamic - works for ANY valid LER code without hardcoding.
    """
    if not isinstance(ler_code, str):
        return False
    # Base LERs are exactly 6 digits
    return bool(re.match(r'^\d{6}$', ler_code))


def is_aggregate_ler(ler_code: str) -> bool:
    """Check if a LER code is an aggregate (contains 'ALL')"""
    return isinstance(ler_code, str) and 'ALL' in ler_code.upper()


def get_base_lers_from_data(df: pd.DataFrame) -> List[str]:
    """
    Extract all base LER codes from a DataFrame.
    
    This is the CORRECT way to get base LERs - from the data itself,
    not from a hardcoded list. New LERs are automatically included.
    """
    if 'ler_code' not in df.columns:
        raise ValueError("DataFrame must have 'ler_code' column")
    
    all_lers = df['ler_code'].unique()
    base_lers = sorted([ler for ler in all_lers if is_base_ler(ler)])
    
    return base_lers


def compute_hierarchy_from_lers(base_lers: List[str]) -> Dict[str, List[str]]:
    """
    Dynamically compute the aggregation hierarchy from base LER codes.
    
    LER structure: XXYYZZ (category XX, subcategory YY, specific ZZ)
    
    Aggregates:
    - XXYYZZ belongs to XXYYALL, XXALLALL, and ALLALLALL
    
    This works for ANY set of base LERs - no hardcoding needed.
    """
    hierarchy = {'ALLALLALL': list(base_lers)}  # Top-level: all codes
    
    for ler in base_lers:
        if len(ler) != 6:
            continue
            
        # Category level: XXALLALL (e.g., 20ALLALL for 200101)
        cat_agg = f"{ler[:2]}ALLALL"
        if cat_agg not in hierarchy:
            hierarchy[cat_agg] = []
        hierarchy[cat_agg].append(ler)
        
        # Subcategory level: XXYALL (e.g., 2001ALL for 200101)
        subcat_agg = f"{ler[:4]}ALL"
        if subcat_agg not in hierarchy:
            hierarchy[subcat_agg] = []
        hierarchy[subcat_agg].append(ler)
    
    # Sort children for consistency
    for key in hierarchy:
        hierarchy[key] = sorted(hierarchy[key])
    
    return hierarchy


# =============================================================================
# LEGACY CONSTANTS (DEPRECATED - use dynamic functions instead!)
# =============================================================================
# These constants exist ONLY for backward compatibility.
# New code should use:
#   - is_base_ler() / is_aggregate_ler() for checking LER types
#   - get_base_lers_from_data() to get base LERs from actual data
#   - compute_hierarchy_from_lers() to build aggregation hierarchy
#
# WARNING: These lists are static snapshots from January 2026.
# They will NOT include new LERs added to your data!

_KNOWN_BASE_LERS_JAN2026 = ['150106', '150107', '170405', '200101', '200138', '200301']

# For backward compatibility only - prefer dynamic detection
BASE_LERS = _KNOWN_BASE_LERS_JAN2026
HIERARCHY = compute_hierarchy_from_lers(BASE_LERS)
AGGREGATE_LERS = [k for k in HIERARCHY.keys()]  # All aggregate codes


# =============================================================================
# METADATA PARSING (from raw data format)
# =============================================================================

def _parse_metadata(metadata_str):
    """Parse the JSON metadata field and extract LER components."""
    try:
        if pd.isna(metadata_str):
            return None, None, None
        meta = json.loads(metadata_str)
        return meta.get('category'), meta.get('subcategory'), meta.get('ler')
    except (json.JSONDecodeError, TypeError):
        return None, None, None


def _construct_ler_code(category, subcategory, ler):
    """Construct the 6-digit LER code from components."""
    cat_str = str(category).zfill(2) if category != 'ALL' else 'ALL'
    subcat_str = str(subcategory).zfill(2) if subcategory != 'ALL' else 'ALL'
    ler_str = str(ler).zfill(2) if ler != 'ALL' else 'ALL'
    return f"{cat_str}{subcat_str}{ler_str}"


# =============================================================================
# DATA LOADING
# =============================================================================

def load_and_aggregate_data(
    data_path: str,
    events_filename: str = "count_ler_instances_by_month.csv"
) -> pd.DataFrame:
    """
    Load raw daily cumulative data, convert to monthly increments,
    and merge with external event counts.
    
    This handles the raw data format with:
    - metadata JSON field containing LER structure
    - Cumulative 'value' column that needs differencing
    - start_date for date handling
    
    Args:
        data_path: Path to CSV file
        events_filename: Name of events file in same directory
        
    Returns:
        DataFrame with columns: ler_code, month, total_waste_collected, event_count
    """
    logger.info(f"Loading data from {data_path}")
    data_path = Path(data_path)
    df_raw = pd.read_csv(data_path)
    
    # Check if this is already processed data (has 'month' and 'ler_code')
    if 'ler_code' in df_raw.columns and 'month' in df_raw.columns:
        logger.info("Data appears to be pre-processed, using directly")
        df_raw['ler_code'] = df_raw['ler_code'].astype(str).str.strip()
        numeric_ler_mask = df_raw['ler_code'].str.fullmatch(r'\d+')
        df_raw.loc[numeric_ler_mask, 'ler_code'] = (
            df_raw.loc[numeric_ler_mask, 'ler_code'].str.zfill(6)
        )
        df_raw['month'] = pd.to_datetime(df_raw['month'])
        if 'total_waste_collected' not in df_raw.columns and 'total_kg' in df_raw.columns:
            df_raw['total_waste_collected'] = df_raw['total_kg']
        return df_raw
    
    # Process raw data format
    logger.info("Processing raw data format...")
    
    # Extract LER Structure from metadata
    df_raw[['meta_category', 'meta_subcategory', 'meta_ler']] = df_raw['metadata'].apply(
        lambda x: pd.Series(_parse_metadata(x))
    )
    
    df_raw['ler_code'] = df_raw.apply(
        lambda row: _construct_ler_code(row['meta_category'], row['meta_subcategory'], row['meta_ler']), 
        axis=1
    )
    
    # Date Setup
    df_raw['date'] = pd.to_datetime(df_raw['start_date'], utc=True)
    df_raw['year_month'] = df_raw['date'].dt.to_period('M')
    df_raw['month'] = df_raw['year_month'].dt.to_timestamp()

    # Aggregate to Monthly: Get the cumulative value at the latest date within each month
    # IMPORTANT: We use idxmax on date to get the row with the latest date,
    # rather than 'last' which depends on sort order and could be wrong.
    df_raw = df_raw.sort_values(['ler_code', 'month', 'date'])
    idx_max_date = df_raw.groupby(['ler_code', 'month'])['date'].idxmax()
    df_month_end = df_raw.loc[idx_max_date, ['ler_code', 'month', 'value', 'date']].reset_index(drop=True)

    # Sort for differencing
    df_month_end = df_month_end.sort_values(['ler_code', 'month'])

    # Calculate Increments (Diff) - convert cumulative to monthly
    df_month_end['total_waste_collected'] = df_month_end.groupby('ler_code')['value'].diff()
    
    # Fill first month with raw cumulative value (assuming start from 0)
    df_month_end['total_waste_collected'] = df_month_end['total_waste_collected'].fillna(df_month_end['value'])
    
    # Clean negative corrections
    df_month_end.loc[df_month_end['total_waste_collected'] < 0, 'total_waste_collected'] = 0

    # Merge with Events Data
    events_path = data_path.parent / events_filename
    df_month_end = _merge_event_counts(df_month_end, events_path)
    
    logger.info(f"Loaded {len(df_month_end)} records, {df_month_end['ler_code'].nunique()} LERs")
    
    return df_month_end


def _merge_event_counts(df: pd.DataFrame, events_path: Path) -> pd.DataFrame:
    """Merge external event counts if available."""
    if events_path.exists():
        try:
            events = pd.read_csv(events_path)
            
            # Handle different column naming conventions
            if 'dateRange' in events.columns:
                events['month'] = pd.to_datetime(events['dateRange'])
            elif 'month' not in events.columns:
                raise ValueError("No date column found in events file")
            else:
                events['month'] = pd.to_datetime(events['month'])
            
            # Handle different LER column naming
            if 'ler' in events.columns and 'ler_code' not in events.columns:
                # Convert LER format: "13 04 02*" -> "130402" (remove spaces and asterisks)
                events['ler_code'] = events['ler'].str.replace(' ', '').str.replace('*', '')
            
            # Handle count column naming
            if 'count' in events.columns and 'event_count' not in events.columns:
                events['event_count'] = events['count']
            
            df = df.merge(events[['ler_code', 'month', 'event_count']], 
                         on=['ler_code', 'month'], how='left')
            df['event_count'] = df['event_count'].fillna(0)
            logger.info(f"Merged event counts from {events_path}")
        except Exception as e:
            logger.warning(f"Could not merge event counts: {e}")
            df['event_count'] = 0
    else:
        logger.info(f"No events file found at {events_path}, setting event_count=0")
        df['event_count'] = 0
    
    return df


def filter_to_base_lers(df: pd.DataFrame, warn_new_lers: bool = False) -> pd.DataFrame:
    """
    Filter a DataFrame to base LERs only (remove aggregates).
    
    Use this when you already have a DataFrame and need to filter it.
    
    Args:
        df: DataFrame with 'ler_code' column
        warn_new_lers: If True, log when new LERs are found vs known BASE_LERS
        
    Returns:
        DataFrame with only base (leaf) LER codes
    """
    # Dynamically detect base LERs from data
    detected_base_lers = get_base_lers_from_data(df)
    
    # Warn about new LERs if requested
    if warn_new_lers:
        known_lers = set(BASE_LERS)
        new_lers = set(detected_base_lers) - known_lers
        removed_lers = known_lers - set(detected_base_lers)
        
        if new_lers:
            logger.info(f"NEW LERs detected in data (not in BASE_LERS constant): {sorted(new_lers)}")
        
        if removed_lers:
            logger.warning(f"LERs in BASE_LERS but NOT in data: {sorted(removed_lers)}")
    
    # Filter to base LERs only
    df_base = df[df['ler_code'].apply(is_base_ler)].copy()
    
    logger.info(f"Filtered to base LERs: {len(df_base)} records, {len(detected_base_lers)} unique LERs")
    
    return df_base


def load_base_lers_only(data_path: str, warn_new_lers: bool = True) -> pd.DataFrame:
    """
    Load data filtered to base LERs only (no aggregates).
    
    Use this for training - never train on aggregates.
    
    This function DYNAMICALLY detects base LERs from the data:
    - Base LERs are 6-digit numeric codes
    - Aggregates (containing 'ALL') are filtered out
    
    Args:
        data_path: Path to data file
        warn_new_lers: If True, log when new LERs are found vs known BASE_LERS
        
    Returns:
        DataFrame with only base (leaf) LER codes
    """
    df = load_and_aggregate_data(data_path)
    return filter_to_base_lers(df, warn_new_lers=warn_new_lers)


def compute_aggregates(
    predictions: pd.DataFrame,
    hierarchy: Optional[Dict[str, List[str]]] = None
) -> pd.DataFrame:
    """
    Compute aggregate predictions from base LER predictions.
    
    This is the ONLY correct way to get aggregate forecasts -
    never predict aggregates directly.
    
    Args:
        predictions: DataFrame with columns [ler_code, month, prediction]
        hierarchy: Optional custom hierarchy. If None, computed dynamically
                   from the LERs present in predictions.
        
    Returns:
        DataFrame with same columns including aggregate rows
    """
    results = [predictions.copy()]
    
    # Get base LERs from predictions
    base_lers_in_pred = [ler for ler in predictions['ler_code'].unique() if is_base_ler(ler)]
    
    # Use provided hierarchy or compute dynamically
    if hierarchy is None:
        hierarchy = compute_hierarchy_from_lers(base_lers_in_pred)
        logger.info(f"Computed hierarchy dynamically for {len(base_lers_in_pred)} base LERs")
    
    for agg_name, child_lers in hierarchy.items():
        # Filter to children that exist in predictions
        children = predictions[predictions['ler_code'].isin(child_lers)]
        
        if len(children) == 0:
            continue
        
        # Sum by month
        agg_df = children.groupby('month')['prediction'].sum().reset_index()
        agg_df['ler_code'] = agg_name
        
        results.append(agg_df)
    
    return pd.concat(results, ignore_index=True)


def validate_data_for_prediction(
    df: pd.DataFrame,
    min_months: int = 4
) -> Dict[str, dict]:
    """
    Validate that data is suitable for prediction.
    
    Checks:
    - Sufficient history per LER
    - No gaps in monthly data
    - Required columns present
    
    Returns:
        Dict with validation results per LER
    """
    from final_model import FeatureEngineer
    
    validation = FeatureEngineer.validate_consecutive_months(df, min_consecutive=min_months)
    
    issues = []
    for ler, info in validation.items():
        if info['n_months'] < min_months:
            issues.append(f"LER {ler}: only {info['n_months']} months (need {min_months})")
        if info['has_gaps']:
            issues.append(f"LER {ler}: gaps in data at {info['gap_details']}")
    
    return {
        'valid': len(issues) == 0,
        'issues': issues,
        'per_ler': validation
    }


# =============================================================================
# DATA EXPORT
# =============================================================================

def export_predictions_to_csv(
    predictions: pd.DataFrame,
    output_path: str,
    include_aggregates: bool = True
) -> None:
    """
    Export predictions to CSV for downstream consumption.
    """
    df = predictions.copy()
    
    if include_aggregates and 'prediction' in df.columns:
        df = compute_aggregates(df)
    
    df.to_csv(output_path, index=False)
    logger.info(f"Exported {len(df)} predictions to {output_path}")


if __name__ == '__main__':
    # Test data loading
    import sys
    
    if len(sys.argv) > 1:
        data_path = sys.argv[1]
    else:
        data_path = 'data/demo_daily_metrics.csv'
    
    print(f"\nLoading data from: {data_path}")
    df = load_and_aggregate_data(data_path)
    
    print(f"\nData shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"LERs: {sorted(df['ler_code'].unique())}")
    print(f"Date range: {df['month'].min()} to {df['month'].max()}")
    
    print("\nBase LERs only:")
    df_base = load_base_lers_only(data_path)
    print(f"  Records: {len(df_base)}")
    
    print("\nValidation:")
    validation = validate_data_for_prediction(df_base)
    if validation['valid']:
        print("  ✓ Data is valid for prediction")
    else:
        print("  ✗ Issues found:")
        for issue in validation['issues']:
            print(f"    - {issue}")
