"""
CSV Ingestion Module
Reads CSV, validates, parses dates, coerces types, and outputs cleaned Parquet.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import json
from typing import Dict, Any, Optional


def parse_date(date_str: str) -> Optional[datetime]:
    """Parse date string in format 'M/D/YYYY' to datetime."""
    try:
        return pd.to_datetime(date_str, format='%m/%d/%Y')
    except:
        try:
            return pd.to_datetime(date_str)
        except:
            return None


def infer_canonical_month(months_str: str) -> Optional[str]:
    """Convert '21-Jun' format to canonical '2021-06' format."""
    try:
        # Parse '21-Jun' -> '2021-06'
        parts = months_str.split('-')
        if len(parts) == 2:
            year_suffix = parts[0]
            month_name = parts[1]
            
            # Convert year suffix to full year (assuming 20XX for '21', '22', etc.)
            if len(year_suffix) == 2:
                year = 2000 + int(year_suffix)
            else:
                year = int(year_suffix)
            
            # Convert month name to number
            month_map = {
                'Jan': '01', 'Feb': '02', 'Mar': '03', 'Apr': '04',
                'May': '05', 'Jun': '06', 'Jul': '07', 'Aug': '08',
                'Sep': '09', 'Oct': '10', 'Nov': '11', 'Dec': '12'
            }
            month_num = month_map.get(month_name, '01')
            
            return f"{year}-{month_num}"
    except:
        pass
    return None


def ingest_csv(
    csv_path: str,
    output_dir: str = "processed",
    chunk_size: Optional[int] = None,
    validate: bool = True
) -> Dict[str, Any]:
    """
    Ingest CSV file, validate, parse dates, coerce types.
    
    Args:
        csv_path: Path to input CSV
        output_dir: Directory for output Parquet and stats
        chunk_size: If provided, read CSV in chunks
        validate: Whether to validate and report missing values
    
    Returns:
        Dictionary with stats and output paths
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    print(f"Reading CSV from {csv_path}...")
    
    # Read CSV (with or without chunking)
    if chunk_size:
        chunks = []
        for chunk in pd.read_csv(csv_path, chunksize=chunk_size):
            chunks.append(chunk)
        df = pd.concat(chunks, ignore_index=True)
    else:
        df = pd.read_csv(csv_path)
    
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # Validate column names
    expected_cols = ['index', 'DATE', 'Months', 'CUSTOMER', 'Style', 'SKU', 'Size', 'PCS', 'RATE', 'GROSS AMT']
    missing_cols = set(expected_cols) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")
    
    # Parse DATE column
    print("Parsing DATE column...")
    df['DATE'] = df['DATE'].apply(parse_date)
    
    # Infer canonical month from Months column
    print("Inferring canonical months...")
    df['canonical_month'] = df['Months'].apply(infer_canonical_month)
    
    # Coerce numeric types
    print("Coercing numeric types...")
    # Convert PCS to numeric, round to handle any float values, then convert to nullable int
    df['PCS'] = pd.to_numeric(df['PCS'], errors='coerce')
    df['PCS'] = df['PCS'].round().astype('Int64')
    df['RATE'] = pd.to_numeric(df['RATE'], errors='coerce').astype('float64')
    df['GROSS AMT'] = pd.to_numeric(df['GROSS AMT'], errors='coerce').astype('float64')
    
    # Validate and report missing values
    stats = {
        'total_rows': len(df),
        'missing_values': {},
        'date_parse_failures': df['DATE'].isna().sum(),
        'month_parse_failures': df['canonical_month'].isna().sum(),
        'numeric_failures': {}
    }
    
    if validate:
        for col in ['DATE', 'CUSTOMER', 'Style', 'SKU', 'Size', 'PCS', 'RATE', 'GROSS AMT']:
            missing = df[col].isna().sum()
            stats['missing_values'][col] = int(missing)
            if missing > 0:
                print(f"Warning: {missing} missing values in {col}")
        
        stats['numeric_failures']['PCS'] = int(df['PCS'].isna().sum())
        stats['numeric_failures']['RATE'] = int(df['RATE'].isna().sum())
        stats['numeric_failures']['GROSS AMT'] = int(df['GROSS AMT'].isna().sum())
    
    # Drop rows with critical missing values (optional - can be configured)
    initial_count = len(df)
    df = df.dropna(subset=['DATE', 'CUSTOMER', 'PCS', 'GROSS AMT'])
    dropped = initial_count - len(df)
    if dropped > 0:
        print(f"Dropped {dropped} rows with critical missing values")
        stats['dropped_rows'] = dropped
    
    # Save cleaned Parquet
    parquet_path = output_path / "sales_data.parquet"
    df.to_parquet(parquet_path, index=False, engine='pyarrow')
    print(f"Saved cleaned data to {parquet_path}")
    
    # Save sample stats (convert numpy types to native Python types for JSON)
    stats_path = output_path / "ingestion_stats.json"
    # Convert numpy types to native Python types
    stats_json = json.loads(json.dumps(stats, default=str))
    with open(stats_path, 'w') as f:
        json.dump(stats_json, f, indent=2)
    
    # Print summary
    print("\n=== Ingestion Summary ===")
    print(f"Total rows: {stats['total_rows']}")
    print(f"Final rows after cleaning: {len(df)}")
    print(f"Date range: {df['DATE'].min()} to {df['DATE'].max()}")
    print(f"Unique customers: {df['CUSTOMER'].nunique()}")
    print(f"Unique SKUs: {df['SKU'].nunique()}")
    print(f"Total GROSS AMT: {df['GROSS AMT'].sum():,.2f}")
    print(f"Total PCS: {df['PCS'].sum():,}")
    
    return {
        'stats': stats,
        'parquet_path': str(parquet_path),
        'stats_path': str(stats_path),
        'dataframe': df
    }


if __name__ == "__main__":
    import sys
    
    csv_file = sys.argv[1] if len(sys.argv) > 1 else "International sale Report(in).csv"
    
    result = ingest_csv(csv_file)
    print(f"\nIngestion complete! Output saved to {result['parquet_path']}")

