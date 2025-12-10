"""
Query Service Module
Handles retrieval, aggregation, and LLM-based question answering.
"""

import pandas as pd
import numpy as np
import faiss
import pickle
import json
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from sentence_transformers import SentenceTransformer
import re
from datetime import datetime
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("Warning: OpenAI not available. LLM features will be limited.")


class QueryService:
    """Service for querying sales data with RAG."""
    
    def __init__(
        self,
        parquet_path: str,
        index_path: str,
        metadata_map_path: str,
        index_mapping_path: Optional[str] = None,
        model_name: str = "all-MiniLM-L6-v2",
        openai_api_key: Optional[str] = None
    ):
        """Initialize query service."""
        self.parquet_path = parquet_path
        self.df = pd.read_parquet(parquet_path)
        
        # Load FAISS index
        self.index = faiss.read_index(index_path)
        with open(metadata_map_path, 'rb') as f:
            self.metadata_map = pickle.load(f)
        
        # Load index to chunk_id mapping (if available)
        if index_mapping_path and Path(index_mapping_path).exists():
            with open(index_mapping_path, 'rb') as f:
                self.index_to_chunk_id = pickle.load(f)
        else:
            # Fallback: assume sequential chunk_ids (0, 1, 2, ...)
            self.index_to_chunk_id = {i: i for i in range(len(self.metadata_map))}
        
        # Load embedding model
        self.embedding_model = SentenceTransformer(model_name)
        
        # Initialize OpenAI client if available
        self.openai_client = None
        if OPENAI_AVAILABLE:
            api_key = openai_api_key or os.getenv('OPENAI_API_KEY')
            if api_key:
                self.openai_client = OpenAI(api_key=api_key)
    
    def parse_filters(self, question: str) -> Dict[str, Any]:
        """Parse filters from question (Months, DATE range, CUSTOMER, Style, SKU)."""
        filters = {}
        question_lower = question.lower()
        
        # Parse month (e.g., "21-Jun", "June 2021")
        month_patterns = [
            r'(\d{2}-[A-Za-z]{3})',  # 21-Jun
            r'(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\s*(\d{4})?',  # June 2021
        ]
        for pattern in month_patterns:
            match = re.search(pattern, question_lower, re.IGNORECASE)
            if match:
                if '-' in match.group(0):
                    filters['Months'] = match.group(0).upper()
                break
        
        # Parse date range
        date_pattern = r'(\d{1,2}/\d{1,2}/\d{4})'
        dates = re.findall(date_pattern, question)
        if len(dates) >= 2:
            filters['date_start'] = pd.to_datetime(dates[0])
            filters['date_end'] = pd.to_datetime(dates[1])
        elif len(dates) == 1:
            filters['date_start'] = pd.to_datetime(dates[0])
            filters['date_end'] = pd.to_datetime(dates[0])
        
        # Parse customer name (look for capitalized words that might be names)
        # This is a simple heuristic - can be improved
        customer_keywords = ['customer', 'client', 'buyer']
        for keyword in customer_keywords:
            if keyword in question_lower:
                # Try to extract name after keyword
                idx = question_lower.find(keyword)
                remaining = question[idx + len(keyword):].strip()
                words = remaining.split()[:3]  # Take first few words
                if words:
                    potential_name = ' '.join([w.capitalize() for w in words if w.isalpha()])
                    if len(potential_name) > 3:
                        filters['CUSTOMER'] = potential_name
        
        # Parse SKU (usually contains numbers and dashes)
        sku_pattern = r'([A-Z]{2,}\d{4,}(?:-[A-Z]+)*)'
        sku_match = re.search(sku_pattern, question, re.IGNORECASE)
        if sku_match:
            filters['SKU'] = sku_match.group(0).upper()
        
        # Parse Style (similar to SKU but shorter)
        style_pattern = r'([A-Z]{2,}\d{3,})'
        style_match = re.search(style_pattern, question)
        if style_match and 'SKU' not in filters:
            filters['Style'] = style_match.group(0).upper()
        
        return filters
    
    def apply_metadata_filters(self, filters: Dict[str, Any]) -> List[int]:
        """Apply metadata filters to get candidate chunk IDs."""
        candidate_chunk_ids = []
        
        for chunk_id, metadata in self.metadata_map.items():
            match = True
            
            if 'Months' in filters:
                if metadata.get('Months') != filters['Months']:
                    match = False
            
            if 'CUSTOMER' in filters:
                if metadata.get('CUSTOMER') != filters['CUSTOMER']:
                    match = False
            
            if 'Style' in filters:
                if metadata.get('Style') != filters['Style']:
                    match = False
            
            if 'SKU' in filters:
                if filters['SKU'] not in metadata.get('SKU', []):
                    match = False
            
            if 'date_start' in filters:
                if metadata.get('start_date'):
                    chunk_date = pd.to_datetime(metadata['start_date'])
                    if chunk_date < filters['date_start']:
                        match = False
            
            if 'date_end' in filters:
                if metadata.get('end_date'):
                    chunk_date = pd.to_datetime(metadata['end_date'])
                    if chunk_date > filters['date_end']:
                        match = False
            
            if match:
                candidate_chunk_ids.append(chunk_id)
        
        return candidate_chunk_ids
    
    def retrieve_chunks(
        self,
        question: str,
        top_k: int = 3,
        use_filters: bool = True
    ) -> List[Dict[str, Any]]:
        """Retrieve top-k chunks using semantic search and metadata filters."""
        # Parse filters
        filters = self.parse_filters(question) if use_filters else {}
        
        # Apply metadata filters to get candidates
        candidate_chunk_ids = self.apply_metadata_filters(filters) if filters else list(self.metadata_map.keys())
        
        if not candidate_chunk_ids:
            return []
        
        # Generate query embedding
        query_embedding = self.embedding_model.encode([question], convert_to_numpy=True).astype('float32')
        
        # Search in FAISS (only in candidate chunks)
        # For simplicity, we search all and filter, but for production should use index filtering
        k = min(top_k * 2, self.index.ntotal)  # Get more candidates
        distances, indices = self.index.search(query_embedding, k)
        
        # Map FAISS index to chunk_id
        results = []
        seen_chunk_ids = set()
        for dist, faiss_idx in zip(distances[0], indices[0]):
            chunk_id = self.index_to_chunk_id.get(faiss_idx, faiss_idx)
            if chunk_id in candidate_chunk_ids and chunk_id not in seen_chunk_ids:
                if chunk_id in self.metadata_map:
                    metadata = self.metadata_map[chunk_id]
                    results.append({
                        'chunk_id': chunk_id,
                        'distance': float(dist),
                        'metadata': metadata
                    })
                    seen_chunk_ids.add(chunk_id)
                    if len(results) >= top_k:
                        break
        
        # If we don't have enough filtered results, get top-k from all
        if len(results) < top_k:
            for dist, faiss_idx in zip(distances[0], indices[0]):
                chunk_id = self.index_to_chunk_id.get(faiss_idx, faiss_idx)
                if chunk_id not in seen_chunk_ids and chunk_id in self.metadata_map:
                    metadata = self.metadata_map[chunk_id]
                    results.append({
                        'chunk_id': chunk_id,
                        'distance': float(dist),
                        'metadata': metadata
                    })
                    seen_chunk_ids.add(chunk_id)
                    if len(results) >= top_k:
                        break
        
        return results[:top_k]
    
    def compute_aggregates(self, question: str, filters: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Compute numeric aggregates from the dataframe based on question."""
        if filters is None:
            filters = self.parse_filters(question)
        
        # Filter dataframe
        df_filtered = self.df.copy()
        
        if 'Months' in filters:
            df_filtered = df_filtered[df_filtered['Months'] == filters['Months']]
        
        if 'CUSTOMER' in filters:
            df_filtered = df_filtered[df_filtered['CUSTOMER'] == filters['CUSTOMER']]
        
        if 'Style' in filters:
            df_filtered = df_filtered[df_filtered['Style'] == filters['Style']]
        
        if 'SKU' in filters:
            df_filtered = df_filtered[df_filtered['SKU'] == filters['SKU']]
        
        if 'date_start' in filters:
            df_filtered = df_filtered[df_filtered['DATE'] >= filters['date_start']]
        
        if 'date_end' in filters:
            df_filtered = df_filtered[df_filtered['DATE'] <= filters['date_end']]
        
        aggregates = {
            'total_rows': len(df_filtered),
            'total_PCS': int(df_filtered['PCS'].sum()) if len(df_filtered) > 0 else 0,
            'total_GROSS_AMT': float(df_filtered['GROSS AMT'].sum()) if len(df_filtered) > 0 else 0.0,
            'avg_RATE': float(df_filtered['RATE'].mean()) if len(df_filtered) > 0 else 0.0,
            'filters_applied': filters
        }
        
        # Detect query type and compute specific aggregates
        question_lower = question.lower()
        
        # Top N queries
        if 'top' in question_lower and any(word in question_lower for word in ['sku', 'customer', 'style', 'size']):
            n_match = re.search(r'top\s+(\d+)', question_lower)
            n = int(n_match.group(1)) if n_match else 5
            
            if 'sku' in question_lower:
                top_skus = df_filtered.groupby('SKU').agg({
                    'PCS': 'sum',
                    'GROSS AMT': 'sum'
                }).sort_values('GROSS AMT', ascending=False).head(n)
                aggregates['top_SKUs'] = top_skus.to_dict('index')
            
            if 'customer' in question_lower:
                top_customers = df_filtered.groupby('CUSTOMER').agg({
                    'PCS': 'sum',
                    'GROSS AMT': 'sum'
                }).sort_values('GROSS AMT', ascending=False).head(n)
                aggregates['top_CUSTOMERs'] = top_customers.to_dict('index')
            
            if 'size' in question_lower:
                top_sizes = df_filtered.groupby('Size').agg({
                    'PCS': 'sum',
                    'GROSS AMT': 'sum'
                }).sort_values('PCS', ascending=False).head(n)
                aggregates['top_Sizes'] = top_sizes.to_dict('index')
        
        # Trend queries
        if 'trend' in question_lower or 'across' in question_lower:
            if 'month' in question_lower:
                monthly = df_filtered.groupby('Months').agg({
                    'GROSS AMT': 'sum',
                    'PCS': 'sum'
                }).sort_index()
                aggregates['monthly_trend'] = monthly.to_dict('index')
        
        # Comparison queries
        if 'compare' in question_lower or 'change' in question_lower or '%' in question_lower:
            # This would need more sophisticated parsing
            pass
        
        return aggregates
    
    def format_aggregates_markdown(self, aggregates: Dict[str, Any]) -> str:
        """Format aggregates as markdown table."""
        lines = []
        
        if aggregates['total_rows'] == 0:
            return "**No data found** for the specified filters."
        
        lines.append("### Aggregates")
        lines.append(f"- Total rows: {aggregates['total_rows']}")
        lines.append(f"- Total PCS: {aggregates['total_PCS']:,}")
        lines.append(f"- Total GROSS AMT: {aggregates['total_GROSS_AMT']:,.2f}")
        lines.append(f"- Average RATE: {aggregates['avg_RATE']:.2f}")
        
        if 'top_SKUs' in aggregates:
            lines.append("\n### Top SKUs by GROSS AMT")
            lines.append("| SKU | Total PCS | Total GROSS AMT |")
            lines.append("|-----|-----------|-----------------|")
            for sku, data in aggregates['top_SKUs'].items():
                lines.append(f"| {sku} | {int(data['PCS']):,} | {data['GROSS AMT']:,.2f} |")
        
        if 'top_CUSTOMERs' in aggregates:
            lines.append("\n### Top Customers by GROSS AMT")
            lines.append("| CUSTOMER | Total PCS | Total GROSS AMT |")
            lines.append("|----------|-----------|----------------|")
            for customer, data in aggregates['top_CUSTOMERs'].items():
                lines.append(f"| {customer} | {int(data['PCS']):,} | {data['GROSS AMT']:,.2f} |")
        
        if 'top_Sizes' in aggregates:
            lines.append("\n### Top Sizes by PCS")
            lines.append("| Size | Total PCS | Total GROSS AMT |")
            lines.append("|------|-----------|----------------|")
            for size, data in aggregates['top_Sizes'].items():
                lines.append(f"| {size} | {int(data['PCS']):,} | {data['GROSS AMT']:,.2f} |")
        
        if 'monthly_trend' in aggregates:
            lines.append("\n### Monthly Trend")
            lines.append("| Month | Total PCS | Total GROSS AMT |")
            lines.append("|-------|-----------|----------------|")
            for month, data in aggregates['monthly_trend'].items():
                lines.append(f"| {month} | {int(data['PCS']):,} | {data['GROSS AMT']:,.2f} |")
        
        return "\n".join(lines)
    
    def query(self, question: str, top_k: int = 3) -> Dict[str, Any]:
        """Main query method that combines retrieval, aggregation, and LLM."""
        # Retrieve chunks
        chunks = self.retrieve_chunks(question, top_k=top_k)
        
        # Compute aggregates
        aggregates = self.compute_aggregates(question)
        
        # Format context
        chunks_text = "\n\n".join([
            f"[Chunk {c['chunk_id']}] {c['metadata']}"
            for c in chunks
        ])
        
        aggregates_md = self.format_aggregates_markdown(aggregates)
        
        # Build prompt
        prompt = f"""CONTEXT:

{chunks_text}

AGGREGATES:

{aggregates_md}

USER_QUESTION:

{question}

INSTRUCTIONS:

1. Provide TL;DR (1 sentence).
2. Provide concise Answer (<= 6 sentences).
3. If numeric, show the computed number(s) and the pandas/SQL expression used to compute it.
4. List top-3 evidence chunks as:
   - [chunk_id] metadata: {{start_date — end_date, Months, CUSTOMER, Style, SKU, total_PCS, total_gross}}
   - snippet: "..." (max 35 words)
5. If uncertain or missing data, say "Insufficient data — [describe]" and list what's missing.
6. Output in Markdown with headings: TL;DR, Answer, KPIs (table if relevant), Evidence, SQL/Pandas.
"""
        
        # Call LLM if available
        llm_response = None
        if self.openai_client:
            try:
                response = self.openai_client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "You are a retail insights assistant. Answer questions accurately based on the provided data. Always cite numeric values from the aggregates."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.1,
                    max_tokens=1000
                )
                llm_response = response.choices[0].message.content
            except Exception as e:
                print(f"Error calling LLM: {e}")
                llm_response = None
        
        # If no LLM, generate basic response
        if not llm_response:
            llm_response = self._generate_basic_response(question, aggregates, chunks)
        
        return {
            'question': question,
            'answer': llm_response,
            'chunks': chunks,
            'aggregates': aggregates,
            'aggregates_markdown': aggregates_md
        }
    
    def _generate_basic_response(self, question: str, aggregates: Dict[str, Any], chunks: List[Dict]) -> str:
        """Generate a basic response without LLM."""
        response_parts = ["## TL;DR"]
        
        if aggregates['total_rows'] == 0:
            response_parts.append("Insufficient data — no rows match the specified filters.")
        else:
            response_parts.append(f"Found {aggregates['total_rows']} rows with total revenue of {aggregates['total_GROSS_AMT']:,.2f}.")
        
        response_parts.append("\n## Answer")
        response_parts.append(f"Based on the data: Total PCS = {aggregates['total_PCS']:,}, Total GROSS AMT = {aggregates['total_GROSS_AMT']:,.2f}.")
        
        response_parts.append("\n## Evidence")
        for chunk in chunks[:3]:
            meta = chunk['metadata']
            response_parts.append(f"- [chunk_{chunk['chunk_id']}] {meta.get('Months', 'N/A')}, {meta.get('CUSTOMER', 'N/A')}, PCS: {meta.get('total_PCS', 0)}, Gross: {meta.get('total_gross', 0):.2f}")
        
        return "\n".join(response_parts)


if __name__ == "__main__":
    import sys
    
    parquet = sys.argv[1] if len(sys.argv) > 1 else "processed/sales_data.parquet"
    index = sys.argv[2] if len(sys.argv) > 2 else "processed/faiss_index.bin"
    metadata = sys.argv[3] if len(sys.argv) > 3 else "processed/metadata_map.pkl"
    index_mapping = sys.argv[4] if len(sys.argv) > 4 else "processed/index_to_chunk_id.pkl"
    
    index_mapping = index_mapping if Path(index_mapping).exists() else None
    service = QueryService(parquet, index, metadata, index_mapping)
    
    # Test query
    question = "Which CUSTOMER had the highest total GROSS AMT in 21-Jun?"
    result = service.query(question)
    print(result['answer'])

