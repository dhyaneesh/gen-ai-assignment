"""
Preprocessing Module
Groups data into semantic chunks by (Months, CUSTOMER, Style) with metadata.
"""

import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Any
from datetime import datetime


def create_chunks(
    parquet_path: str,
    output_dir: str = "processed",
    chunk_by: str = "default"
) -> Dict[str, Any]:
    """
    Create semantic chunks from preprocessed data.
    
    Args:
        parquet_path: Path to cleaned Parquet file
        output_dir: Directory for output files
        chunk_by: Chunking strategy ('default' = Months+CUSTOMER+Style, 'daily' = by date)
    
    Returns:
        Dictionary with chunk metadata and paths
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    print(f"Loading data from {parquet_path}...")
    df = pd.read_parquet(parquet_path)
    
    print(f"Creating chunks with strategy: {chunk_by}...")
    
    chunks = []
    chunk_id = 0
    
    if chunk_by == "default":
        # Group by (Months, CUSTOMER, Style)
        grouped = df.groupby(['Months', 'canonical_month', 'CUSTOMER', 'Style'])
    elif chunk_by == "daily":
        # Group by date
        grouped = df.groupby(['DATE', 'Months', 'canonical_month'])
    else:
        raise ValueError(f"Unknown chunking strategy: {chunk_by}")
    
    for group_key, group_df in grouped:
        if chunk_by == "default":
            months, canonical_month, customer, style = group_key
        else:
            date, months, canonical_month = group_key
            customer = None
            style = None
        
        # Aggregate metrics
        total_pcs = int(group_df['PCS'].sum())
        total_gross = float(group_df['GROSS AMT'].sum())
        avg_rate = float(group_df['RATE'].mean())
        
        # Get date range
        start_date = group_df['DATE'].min()
        end_date = group_df['DATE'].max()
        
        # Get unique SKUs and sizes (filter out None/NaN)
        unique_skus = [s for s in group_df['SKU'].dropna().unique().tolist() if s]
        unique_sizes = [s for s in group_df['Size'].dropna().unique().tolist() if s]
        
        # Get index range
        index_start = int(group_df.index.min())
        index_end = int(group_df.index.max())
        
        # Create text representation for embedding
        if chunk_by == "default":
            text_parts = [
                f"Sales data for {customer}",
                f"Style: {style}",
                f"Month: {months} ({canonical_month})",
                f"Total units sold: {total_pcs}",
                f"Total revenue: {total_gross:.2f}",
                f"SKUs: {', '.join(unique_skus[:5])}" + ("..." if len(unique_skus) > 5 else ""),
                f"Sizes: {', '.join(unique_sizes)}"
            ]
        else:
            text_parts = [
                f"Sales data for {start_date.strftime('%Y-%m-%d')}",
                f"Month: {months} ({canonical_month})",
                f"Total units sold: {total_pcs}",
                f"Total revenue: {total_gross:.2f}",
                f"Customers: {group_df['CUSTOMER'].nunique()}",
                f"SKUs: {group_df['SKU'].nunique()}"
            ]
        
        chunk_text = " | ".join(text_parts)
        
        # Create metadata
        metadata = {
            'chunk_id': chunk_id,
            'index_range': [index_start, index_end],
            'start_date': start_date.isoformat() if pd.notna(start_date) else None,
            'end_date': end_date.isoformat() if pd.notna(end_date) else None,
            'Months': months,
            'canonical_month': canonical_month,
            'CUSTOMER': customer,
            'Style': style,
            'SKU': unique_skus,
            'Size': unique_sizes,
            'total_PCS': total_pcs,
            'total_gross': total_gross,
            'avg_rate': avg_rate,
            'num_rows': len(group_df)
        }
        
        chunks.append({
            'chunk_id': chunk_id,
            'text': chunk_text,
            'metadata': metadata
        })
        
        chunk_id += 1
    
    print(f"Created {len(chunks)} chunks")
    
    # Save chunks as CSV
    chunks_df = pd.DataFrame([
        {
            'chunk_id': c['chunk_id'],
            'text': c['text'],
            **c['metadata']
        }
        for c in chunks
    ])
    
    chunks_csv_path = output_path / "chunks.csv"
    chunks_df.to_csv(chunks_csv_path, index=False)
    print(f"Saved chunks to {chunks_csv_path}")
    
    # Save metadata as JSON
    metadata_path = output_path / "metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump([c['metadata'] for c in chunks], f, indent=2)
    print(f"Saved metadata to {metadata_path}")
    
    # Save full chunks data (text + metadata) for embedding
    chunks_data_path = output_path / "chunks_data.json"
    with open(chunks_data_path, 'w') as f:
        json.dump(chunks, f, indent=2)
    print(f"Saved chunks data to {chunks_data_path}")
    
    # Print summary
    print("\n=== Preprocessing Summary ===")
    print(f"Total chunks: {len(chunks)}")
    print(f"Average rows per chunk: {df.shape[0] / len(chunks):.1f}")
    print(f"Total revenue across chunks: {sum(c['metadata']['total_gross'] for c in chunks):,.2f}")
    
    return {
        'chunks': chunks,
        'chunks_csv_path': str(chunks_csv_path),
        'metadata_path': str(metadata_path),
        'chunks_data_path': str(chunks_data_path),
        'num_chunks': len(chunks)
    }


if __name__ == "__main__":
    import sys
    
    parquet_file = sys.argv[1] if len(sys.argv) > 1 else "processed/sales_data.parquet"
    chunk_strategy = sys.argv[2] if len(sys.argv) > 2 else "default"
    
    result = create_chunks(parquet_file, chunk_by=chunk_strategy)
    print(f"\nPreprocessing complete! Created {result['num_chunks']} chunks")

