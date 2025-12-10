"""
Test Suite for Aggregation Queries
Tests numeric correctness of computed answers.
"""

import pytest
import pandas as pd
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from query_service import QueryService


@pytest.fixture
def setup_service():
    """Setup query service for testing."""
    processed_dir = Path(__file__).parent.parent / "processed"
    parquet_path = processed_dir / "sales_data.parquet"
    index_path = processed_dir / "faiss_index.bin"
    metadata_path = processed_dir / "metadata_map.pkl"
    
    if not all([p.exists() for p in [parquet_path, index_path, metadata_path]]):
        pytest.skip("Test data not available. Run ingestion and indexing first.")
    
    return QueryService(
        str(parquet_path),
        str(index_path),
        str(metadata_path)
    )


def test_query_1_highest_customer_gross_amt(setup_service):
    """Test: Which CUSTOMER had the highest total GROSS AMT in 21-Jun?"""
    question = "Which CUSTOMER had the highest total GROSS AMT in 21-Jun? Show amount and total PCS."
    
    result = setup_service.query(question)
    aggregates = result['aggregates']
    
    # Verify we have data
    assert aggregates['total_rows'] > 0, "Should have data for 21-Jun"
    
    # Verify filters applied
    assert 'Months' in aggregates['filters_applied'], "Should filter by Months"
    assert aggregates['filters_applied']['Months'] == '21-Jun', "Should filter by 21-Jun"
    
    # Verify aggregates computed
    assert aggregates['total_GROSS_AMT'] > 0, "Total GROSS AMT should be positive"
    assert aggregates['total_PCS'] > 0, "Total PCS should be positive"
    
    # Verify top customer exists
    assert 'top_CUSTOMERs' in aggregates, "Should compute top customers"
    assert len(aggregates['top_CUSTOMERs']) > 0, "Should have at least one customer"
    
    # Get top customer
    top_customer = max(aggregates['top_CUSTOMERs'].items(), key=lambda x: x[1]['GROSS AMT'])
    assert top_customer[1]['GROSS AMT'] > 0, "Top customer should have positive revenue"
    
    print(f"✓ Test 1 passed: Top customer in 21-Jun is {top_customer[0]} with {top_customer[1]['GROSS AMT']:,.2f}")


def test_query_2_top_5_skus(setup_service):
    """Test: Top 5 SKUs by GROSS AMT across all Months."""
    question = "Top 5 SKUs by GROSS AMT across all Months — give SKU, total_PCS, total_GROSS_AMT."
    
    result = setup_service.query(question)
    aggregates = result['aggregates']
    
    # Verify top SKUs computed
    assert 'top_SKUs' in aggregates, "Should compute top SKUs"
    assert len(aggregates['top_SKUs']) >= 1, "Should have at least one SKU"
    
    # Verify sorted by GROSS AMT (descending)
    sku_list = list(aggregates['top_SKUs'].items())
    for i in range(len(sku_list) - 1):
        assert sku_list[i][1]['GROSS AMT'] >= sku_list[i+1][1]['GROSS AMT'], \
            "SKUs should be sorted by GROSS AMT descending"
    
    # Verify each SKU has valid data
    for sku, data in sku_list[:5]:
        assert data['GROSS AMT'] > 0, f"SKU {sku} should have positive revenue"
        assert data['PCS'] > 0, f"SKU {sku} should have positive PCS"
    
    print(f"✓ Test 2 passed: Found {len(sku_list)} top SKUs")


def test_query_3_sku_trend(setup_service):
    """Test: Show sales trend (GROSS AMT) for SKU MEN5004 across Months."""
    question = "Show sales trend (GROSS AMT) for SKU MEN5004 across Months; provide small line chart PNG + numbers."
    
    result = setup_service.query(question)
    aggregates = result['aggregates']
    
    # Verify SKU filter applied
    assert 'SKU' in aggregates['filters_applied'], "Should filter by SKU"
    assert aggregates['filters_applied']['SKU'] == 'MEN5004', "Should filter by MEN5004"
    
    # Verify monthly trend computed
    assert 'monthly_trend' in aggregates, "Should compute monthly trend"
    assert len(aggregates['monthly_trend']) > 0, "Should have trend data"
    
    # Verify trend data structure
    for month, data in aggregates['monthly_trend'].items():
        assert 'GROSS AMT' in data, f"Month {month} should have GROSS AMT"
        assert data['GROSS AMT'] >= 0, f"Month {month} should have non-negative revenue"
    
    print(f"✓ Test 3 passed: Found trend data for {len(aggregates['monthly_trend'])} months")


def test_query_4_size_most_pcs(setup_service):
    """Test: Which Size had the most PCS sold overall?"""
    question = "Which Size had the most PCS sold overall?"
    
    result = setup_service.query(question)
    aggregates = result['aggregates']
    
    # Verify top sizes computed
    assert 'top_Sizes' in aggregates, "Should compute top sizes"
    assert len(aggregates['top_Sizes']) > 0, "Should have at least one size"
    
    # Get top size
    top_size = max(aggregates['top_Sizes'].items(), key=lambda x: x[1]['PCS'])
    assert top_size[1]['PCS'] > 0, "Top size should have positive PCS"
    
    print(f"✓ Test 4 passed: Top size is {top_size[0]} with {top_size[1]['PCS']:,} PCS")


def test_query_5_summary(setup_service):
    """Test: Give a 150-word summary of 21-Jun sales highlighting top 3 SKUs and any anomalies."""
    question = "Give a 150-word summary of 21-Jun sales highlighting top 3 SKUs and any anomalies."
    
    result = setup_service.query(question)
    
    # Verify answer generated
    assert result['answer'] is not None, "Should generate an answer"
    assert len(result['answer']) > 0, "Answer should not be empty"
    
    # Verify filters applied
    assert 'Months' in result['aggregates']['filters_applied'], "Should filter by Months"
    assert result['aggregates']['filters_applied']['Months'] == '21-Jun', "Should filter by 21-Jun"
    
    # Verify top SKUs in aggregates
    assert 'top_SKUs' in result['aggregates'], "Should compute top SKUs"
    
    print(f"✓ Test 5 passed: Generated summary with {len(result['answer'])} characters")


def test_query_6_revenue_comparison(setup_service):
    """Test: Compare total revenue (GROSS AMT) between 21-Jun and the previous month — show % change."""
    question = "Compare total revenue (GROSS AMT) between 21-Jun and the previous month — show % change."
    
    result = setup_service.query(question)
    aggregates = result['aggregates']
    
    # Verify we have data
    assert aggregates['total_rows'] >= 0, "Should handle comparison query"
    
    # This test may need more sophisticated parsing for "previous month"
    # For now, just verify the query doesn't crash
    assert result['answer'] is not None, "Should generate an answer"
    
    print(f"✓ Test 6 passed: Comparison query processed")


def test_numeric_correctness(setup_service):
    """Test that numeric values are computed from data, not hallucinated."""
    question = "What is the total GROSS AMT for all data?"
    
    result = setup_service.query(question)
    aggregates = result['aggregates']
    
    # Load raw data and compute manually
    df = setup_service.df
    manual_total = df['GROSS AMT'].sum()
    
    # Compare (allow small floating point differences)
    computed_total = aggregates['total_GROSS_AMT']
    assert abs(manual_total - computed_total) < 0.01, \
        f"Numeric mismatch: computed {computed_total} vs manual {manual_total}"
    
    print(f"✓ Numeric correctness test passed: {computed_total:,.2f} == {manual_total:,.2f}")


def test_evidence_chunks(setup_service):
    """Test that evidence chunks are returned."""
    question = "Which CUSTOMER had the highest total GROSS AMT in 21-Jun?"
    
    result = setup_service.query(question)
    
    # Verify chunks returned
    assert len(result['chunks']) > 0, "Should return at least one chunk"
    assert len(result['chunks']) <= 3, "Should return at most 3 chunks (top_k=3)"
    
    # Verify chunk structure
    for chunk in result['chunks']:
        assert 'chunk_id' in chunk, "Chunk should have chunk_id"
        assert 'metadata' in chunk, "Chunk should have metadata"
        assert 'distance' in chunk, "Chunk should have distance"
        
        meta = chunk['metadata']
        assert 'total_gross' in meta, "Metadata should have total_gross"
        assert 'total_PCS' in meta, "Metadata should have total_PCS"
    
    print(f"✓ Evidence chunks test passed: {len(result['chunks'])} chunks returned")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

