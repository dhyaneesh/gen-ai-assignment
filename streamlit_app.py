"""
Streamlit UI for Retail Insights Assistant
"""

import streamlit as st
import pandas as pd
import json
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from query_service import QueryService
from ingest import ingest_csv
from preprocess import create_chunks
from embed_index import create_embeddings_and_index

# Page config
st.set_page_config(
    page_title="Retail Insights Assistant",
    page_icon="📊",
    layout="wide"
)

# Initialize session state
if 'query_service' not in st.session_state:
    st.session_state.query_service = None
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []


def load_data():
    """Load and process data if not already loaded."""
    processed_dir = Path("processed")
    
    parquet_path = processed_dir / "sales_data.parquet"
    index_path = processed_dir / "faiss_index.bin"
    metadata_path = processed_dir / "metadata_map.pkl"
    index_mapping_path = processed_dir / "index_to_chunk_id.pkl"
    
    if parquet_path.exists() and index_path.exists() and metadata_path.exists():
        try:
            service = QueryService(
                str(parquet_path),
                str(index_path),
                str(metadata_path),
                str(index_mapping_path) if index_mapping_path.exists() else None
            )
            st.session_state.query_service = service
            st.session_state.data_loaded = True
            return True
        except Exception as e:
            st.error(f"Error loading data: {e}")
            return False
    return False


def process_uploaded_file(uploaded_file):
    """Process uploaded CSV file."""
    with st.spinner("Processing uploaded file..."):
        # Save uploaded file temporarily
        temp_path = Path("temp_upload.csv")
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        try:
            # Step 1: Ingest
            st.info("Step 1/3: Ingesting CSV...")
            ingest_result = ingest_csv(str(temp_path))
            
            # Step 2: Preprocess
            st.info("Step 2/3: Creating chunks...")
            preprocess_result = create_chunks(ingest_result['parquet_path'])
            
            # Step 3: Embed and index
            st.info("Step 3/3: Generating embeddings and indexing...")
            index_result = create_embeddings_and_index(preprocess_result['chunks_data_path'])
            
            # Load query service
            service = QueryService(
                ingest_result['parquet_path'],
                index_result['index_path'],
                index_result['metadata_map_path'],
                index_result.get('index_mapping_path')
            )
            st.session_state.query_service = service
            st.session_state.data_loaded = True
            
            # Clean up temp file
            temp_path.unlink()
            
            st.success("Data processed and indexed successfully!")
            return True
            
        except Exception as e:
            st.error(f"Error processing file: {e}")
            if temp_path.exists():
                temp_path.unlink()
            return False


def format_chunk_evidence(chunk):
    """Format chunk for evidence display."""
    meta = chunk['metadata']
    return {
        'chunk_id': chunk['chunk_id'],
        'Months': meta.get('Months', 'N/A'),
        'CUSTOMER': meta.get('CUSTOMER', 'N/A'),
        'Style': meta.get('Style', 'N/A'),
        'SKU': ', '.join(meta.get('SKU', [])[:3]) + ('...' if len(meta.get('SKU', [])) > 3 else ''),
        'total_PCS': meta.get('total_PCS', 0),
        'total_gross': meta.get('total_gross', 0),
        'date_range': f"{meta.get('start_date', 'N/A')} to {meta.get('end_date', 'N/A')}"
    }


def generate_summary_report(service: QueryService, month: str = None):
    """Generate a structured summary report."""
    if month:
        question = f"Give a 150-word summary of {month} sales highlighting top 3 SKUs and any anomalies."
    else:
        question = "Give a comprehensive summary of all sales data highlighting top 3 SKUs, top customers, and key trends."
    
    result = service.query(question, top_k=5)
    
    # Get additional aggregates
    aggregates = service.compute_aggregates(question)
    
    report = f"""# Retail Sales Summary Report

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**Period:** {month if month else 'All Data'}

## Executive Summary

{result['answer']}

## Key Performance Indicators

- **Total Revenue (GROSS AMT):** {aggregates['total_GROSS_AMT']:,.2f}
- **Total Units Sold (PCS):** {aggregates['total_PCS']:,}
- **Average Rate:** {aggregates['avg_RATE']:.2f}
- **Total Transactions:** {aggregates['total_rows']:,}

## Top Performers

"""
    
    if 'top_SKUs' in aggregates:
        report += "\n### Top 3 SKUs by Revenue\n\n"
        for i, (sku, data) in enumerate(list(aggregates['top_SKUs'].items())[:3], 1):
            report += f"{i}. **{sku}**: {data['GROSS AMT']:,.2f} (PCS: {int(data['PCS']):,})\n"
    
    if 'top_CUSTOMERs' in aggregates:
        report += "\n### Top 3 Customers by Revenue\n\n"
        for i, (customer, data) in enumerate(list(aggregates['top_CUSTOMERs'].items())[:3], 1):
            report += f"{i}. **{customer}**: {data['GROSS AMT']:,.2f} (PCS: {int(data['PCS']):,})\n"
    
    report += "\n## Evidence Sources\n\n"
    for chunk in result['chunks'][:3]:
        evidence = format_chunk_evidence(chunk)
        report += f"- Chunk {evidence['chunk_id']}: {evidence['Months']}, {evidence['CUSTOMER']}, Revenue: {evidence['total_gross']:,.2f}\n"
    
    report += "\n## Recommendations\n\n"
    report += "1. Focus on top-performing SKUs to maximize revenue\n"
    report += "2. Strengthen relationships with top customers\n"
    report += "3. Analyze trends to identify growth opportunities\n"
    
    return report


# Main UI
st.title("📊 Retail Insights Assistant")
st.markdown("Ask questions about your sales data and get AI-powered insights with evidence-backed answers.")

# Sidebar for file upload
with st.sidebar:
    st.header("Data Setup")
    
    # Check if data is already loaded
    if not st.session_state.data_loaded:
        if not load_data():
            st.info("Upload a CSV file to get started")
            uploaded_file = st.file_uploader(
                "Upload Sales CSV",
                type=['csv'],
                help="Upload the International sales Report CSV file"
            )
            
            if uploaded_file is not None:
                if st.button("Process File"):
                    process_uploaded_file(uploaded_file)
        else:
            st.success("Data loaded from processed/ directory")
    else:
        st.success("✅ Data loaded and ready")
        if st.button("Reload Data"):
            st.session_state.data_loaded = False
            st.session_state.query_service = None
            st.rerun()
    
    st.markdown("---")
    st.markdown("### Sample Queries")
    sample_queries = [
        "Which CUSTOMER had the highest total GROSS AMT in 21-Jun?",
        "Top 5 SKUs by GROSS AMT across all Months",
        "Which Size had the most PCS sold overall?",
        "Compare total revenue between 21-Jun and previous month",
    ]
    for query in sample_queries:
        if st.button(f"💡 {query[:50]}...", key=f"sample_{hash(query)}"):
            st.session_state.current_query = query

# Main content area
if st.session_state.data_loaded and st.session_state.query_service:
    # Chat interface
    st.header("💬 Ask a Question")
    
    # Get query from input or sample
    default_query = st.session_state.get('current_query', '')
    if 'current_query' in st.session_state:
        del st.session_state.current_query
    
    query = st.text_input(
        "Enter your question:",
        value=default_query,
        placeholder="e.g., Which CUSTOMER had the highest total GROSS AMT in 21-Jun?"
    )
    
    col1, col2 = st.columns([1, 4])
    with col1:
        ask_button = st.button("Ask", type="primary")
    with col2:
        if st.button("Generate Summary Report"):
            with st.spinner("Generating report..."):
                report = generate_summary_report(st.session_state.query_service)
                st.markdown("---")
                st.markdown(report)
                
                # Download button
                st.download_button(
                    label="Download Report (Markdown)",
                    data=report,
                    file_name=f"sales_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                    mime="text/markdown"
                )
    
    if ask_button and query:
        with st.spinner("Processing query..."):
            result = st.session_state.query_service.query(query, top_k=3)
            
            # Add to chat history
            st.session_state.chat_history.append({
                'question': query,
                'result': result
            })
    
    # Display chat history
    if st.session_state.chat_history:
        st.markdown("---")
        st.header("💭 Conversation History")
        
        for i, chat in enumerate(reversed(st.session_state.chat_history[-5:]), 1):
            with st.expander(f"Q: {chat['question']}", expanded=(i == 1)):
                st.markdown("### Answer")
                st.markdown(chat['result']['answer'])
                
                # Evidence panel
                st.markdown("### Evidence Chunks")
                evidence_df = pd.DataFrame([
                    format_chunk_evidence(chunk)
                    for chunk in chat['result']['chunks']
                ])
                st.dataframe(evidence_df, use_container_width=True)
                
                # Aggregates
                if chat['result']['aggregates']['total_rows'] > 0:
                    st.markdown("### Computed Aggregates")
                    st.markdown(chat['result']['aggregates_markdown'])
                    
                    # Visualizations
                    if 'top_SKUs' in chat['result']['aggregates']:
                        top_skus = chat['result']['aggregates']['top_SKUs']
                        if top_skus:
                            sku_df = pd.DataFrame([
                                {'SKU': sku, 'GROSS AMT': data['GROSS AMT']}
                                for sku, data in list(top_skus.items())[:10]
                            ])
                            fig = px.bar(sku_df, x='SKU', y='GROSS AMT', title="Top SKUs by Revenue")
                            st.plotly_chart(fig, use_container_width=True)
                    
                    if 'monthly_trend' in chat['result']['aggregates']:
                        monthly = chat['result']['aggregates']['monthly_trend']
                        if monthly:
                            trend_df = pd.DataFrame([
                                {'Month': month, 'GROSS AMT': data['GROSS AMT']}
                                for month, data in monthly.items()
                            ])
                            fig = px.line(trend_df, x='Month', y='GROSS AMT', title="Monthly Revenue Trend")
                            st.plotly_chart(fig, use_container_width=True)
        
        if st.button("Clear History"):
            st.session_state.chat_history = []
            st.rerun()

else:
    st.info("👈 Please upload and process a CSV file using the sidebar to get started.")
    
    # Show instructions
    st.markdown("""
    ## Getting Started
    
    1. **Upload CSV**: Use the sidebar to upload your sales CSV file
    2. **Wait for Processing**: The system will:
       - Ingest and validate the data
       - Create semantic chunks
       - Generate embeddings and build search index
    3. **Ask Questions**: Once processed, you can ask questions like:
       - "Which CUSTOMER had the highest total GROSS AMT in 21-Jun?"
       - "Top 5 SKUs by GROSS AMT across all Months"
       - "Show sales trend for SKU MEN5004 across Months"
    
    ## Features
    
    - ✅ Semantic search with RAG
    - ✅ Numeric computations from actual data
    - ✅ Evidence-backed answers
    - ✅ Interactive visualizations
    - ✅ Summary report generation
    """)


