#!/usr/bin/env python3
"""
Pipeline Runner Script
Runs the full pipeline: ingest → preprocess → embed → index
"""

import sys
from pathlib import Path
from ingest import ingest_csv
from preprocess import create_chunks
from embed_index import create_embeddings_and_index


def main():
    """Run the full pipeline."""
    # Get CSV file path
    if len(sys.argv) > 1:
        csv_file = sys.argv[1]
    else:
        csv_file = "International sale Report(in).csv"
    
    if not Path(csv_file).exists():
        print(f"Error: CSV file not found: {csv_file}")
        print("Usage: python run_pipeline.py [path_to_csv]")
        sys.exit(1)
    
    print("=" * 60)
    print("Retail Insights Assistant - Pipeline Runner")
    print("=" * 60)
    print()
    
    # Step 1: Ingest
    print("STEP 1: Ingesting CSV...")
    print("-" * 60)
    try:
        ingest_result = ingest_csv(csv_file)
        print("✓ Ingestion complete\n")
    except Exception as e:
        print(f"✗ Ingestion failed: {e}")
        sys.exit(1)
    
    # Step 2: Preprocess
    print("STEP 2: Creating chunks...")
    print("-" * 60)
    try:
        preprocess_result = create_chunks(ingest_result['parquet_path'])
        print("✓ Preprocessing complete\n")
    except Exception as e:
        print(f"✗ Preprocessing failed: {e}")
        sys.exit(1)
    
    # Step 3: Embed and index
    print("STEP 3: Generating embeddings and indexing...")
    print("-" * 60)
    try:
        index_result = create_embeddings_and_index(preprocess_result['chunks_data_path'])
        print("✓ Indexing complete\n")
    except Exception as e:
        print(f"✗ Indexing failed: {e}")
        sys.exit(1)
    
    # Summary
    print("=" * 60)
    print("Pipeline Complete!")
    print("=" * 60)
    print(f"Processed data: {ingest_result['parquet_path']}")
    print(f"Chunks created: {preprocess_result['num_chunks']}")
    print(f"Index created: {index_result['index_path']}")
    print(f"Vectors indexed: {index_result['num_vectors']}")
    print()
    print("Next steps:")
    print("1. Run: streamlit run streamlit_app.py")
    print("2. Or use query_service.py programmatically")
    print()


if __name__ == "__main__":
    main()

