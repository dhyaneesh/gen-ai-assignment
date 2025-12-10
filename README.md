# Retail Insights Assistant

A comprehensive RAG-based system for querying and analyzing retail sales data with AI-powered insights, evidence-backed answers, and accurate numeric computations.

## Features

- ✅ **CSV Ingestion**: Validates, parses dates, and coerces types
- ✅ **Semantic Chunking**: Groups data by (Months, CUSTOMER, Style) with rich metadata
- ✅ **Vector Search**: FAISS-based semantic search with metadata filtering
- ✅ **Numeric Accuracy**: All numeric answers computed from actual data (no LLM hallucination)
- ✅ **RAG Pipeline**: Retrieval-Augmented Generation with evidence chunks
- ✅ **Interactive UI**: Streamlit-based chat interface with visualizations
- ✅ **Summary Reports**: Generate structured markdown reports
- ✅ **Test Suite**: Comprehensive tests for numeric correctness

## Project Structure

```
.
├── ingest.py              # CSV ingestion and validation
├── preprocess.py          # Chunking and metadata creation
├── embed_index.py         # Embedding generation and FAISS indexing
├── query_service.py       # Retrieval, aggregation, and LLM wrapper
├── streamlit_app.py       # Streamlit UI
├── requirements.txt       # Python dependencies
├── tests/
│   └── test_aggregations.py  # Test suite
├── processed/             # Processed data and indices (generated)
├── data/                  # Input data directory
└── screenshots/           # UI screenshots

```

## Installation

### Prerequisites

- Python 3.8+
- pip

### Setup

1. **Clone or navigate to the project directory**

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Set up environment variables** (optional, for LLM features):
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

## Quick Start

### Option 1: Process Existing CSV

If you have the CSV file `International sale Report(in).csv` in the project root:

```bash
# Step 1: Ingest CSV
python ingest.py "International sale Report(in).csv"

# Step 2: Preprocess and create chunks
python preprocess.py processed/sales_data.parquet

# Step 3: Generate embeddings and create index
python embed_index.py processed/chunks_data.json

# Step 4: Launch Streamlit UI
streamlit run streamlit_app.py
```

### Option 2: Use Streamlit UI (Recommended)

1. **Launch the app**:
```bash
streamlit run streamlit_app.py
```

2. **Upload CSV** via the sidebar
3. **Wait for processing** (ingestion → chunking → indexing)
4. **Start asking questions**!

## Usage Examples

### Sample Queries

1. **Customer Analysis**:
   - "Which CUSTOMER had the highest total GROSS AMT in 21-Jun? Show amount and total PCS."

2. **Top Products**:
   - "Top 5 SKUs by GROSS AMT across all Months — give SKU, total_PCS, total_GROSS_AMT."

3. **Trend Analysis**:
   - "Show sales trend (GROSS AMT) for SKU MEN5004 across Months; provide small line chart PNG + numbers."

4. **Size Analysis**:
   - "Which Size had the most PCS sold overall?"

5. **Summary Reports**:
   - "Give a 150-word summary of 21-Jun sales highlighting top 3 SKUs and any anomalies."

6. **Comparisons**:
   - "Compare total revenue (GROSS AMT) between 21-Jun and the previous month — show % change."

### Programmatic Usage

```python
from query_service import QueryService

# Initialize service
service = QueryService(
    "processed/sales_data.parquet",
    "processed/faiss_index.bin",
    "processed/metadata_map.pkl"
)

# Query
result = service.query("Top 5 SKUs by GROSS AMT")
print(result['answer'])
print(result['aggregates'])
```

## Data Schema

The system expects CSV files with the following columns:

- `index` (int): Row index
- `DATE` (string, e.g., "6/5/2021"): Converted to datetime
- `Months` (string, e.g., "21-Jun"): Used for grouping
- `CUSTOMER` (string): Customer name
- `Style` (string): Product style
- `SKU` (string): Stock keeping unit
- `Size` (string): Product size
- `PCS` (int): Units sold per row
- `RATE` (float): Unit rate
- `GROSS AMT` (float): Revenue for the row

## Testing

Run the test suite to verify numeric correctness:

```bash
pytest tests/test_aggregations.py -v
```

The test suite includes:
- Query 1: Highest customer by GROSS AMT
- Query 2: Top 5 SKUs
- Query 3: SKU trend analysis
- Query 4: Size analysis
- Query 5: Summary generation
- Query 6: Revenue comparison
- Numeric correctness verification
- Evidence chunk validation

## Configuration

### Environment Variables

Create a `.env` file with:

```env
OPENAI_API_KEY=your_api_key_here
```

### Model Configuration

Default embedding model: `all-MiniLM-L6-v2` (fast, good quality)

To use a different model, modify `embed_index.py`:
```python
create_embeddings_and_index(..., model_name="sentence-transformers/all-mpnet-base-v2")
```

## Performance

### Prototype Performance

- **Ingestion**: ~1-2 seconds per 10K rows
- **Chunking**: ~0.5 seconds per 10K rows
- **Embedding**: ~2-3 seconds per 100 chunks (batch size 32)
- **Query Latency**: < 3 seconds (with LLM), < 1 second (without LLM)

### Optimization Tips

1. **Increase batch size** for embeddings (if memory allows):
   ```python
   create_embeddings_and_index(..., batch_size=64)
   ```

2. **Use GPU** for embeddings (if available):
   ```python
   model = SentenceTransformer(model_name, device='cuda')
   ```

3. **Reduce top_k** for faster retrieval:
   ```python
   result = service.query(question, top_k=2)
   ```

## Architecture

See [architecture.md](architecture.md) for detailed architecture and scaling plan for 100GB datasets.

## Output Files

After processing, the `processed/` directory contains:

- `sales_data.parquet`: Cleaned and validated data
- `ingestion_stats.json`: Ingestion statistics
- `chunks.csv`: Chunk metadata as CSV
- `chunks_data.json`: Full chunk data (text + metadata)
- `metadata.json`: Chunk metadata only
- `faiss_index.bin`: FAISS vector index
- `embeddings.npy`: Embeddings backup
- `metadata_map.pkl`: Chunk ID to metadata mapping

## Troubleshooting

### Common Issues

1. **"No module named 'faiss'"**:
   ```bash
   pip install faiss-cpu  # or faiss-gpu for GPU support
   ```

2. **Memory errors during embedding**:
   - Reduce batch_size in `embed_index.py`
   - Process in smaller chunks

3. **OpenAI API errors**:
   - Check API key in `.env`
   - System will fall back to basic responses without LLM

4. **Date parsing errors**:
   - Ensure DATE column format is `M/D/YYYY`
   - Check `ingest.py` for date parsing logic

## Cost Estimates

### Embedding Generation

- Model: `all-MiniLM-L6-v2` (free, local)
- Cost: $0 (runs locally)
- Time: ~2-3s per 100 chunks

### Vector Database (Production)

- **FAISS** (prototype): Free, local storage
- **Pinecone**: ~$70/month for 1M vectors
- **Milvus**: Self-hosted, infrastructure costs
- **Weaviate**: Cloud pricing varies

### LLM API (Optional)

- **GPT-4o-mini**: ~$0.15 per 1M input tokens, ~$0.60 per 1M output tokens
- Average query: ~500 input tokens, ~200 output tokens = ~$0.0002 per query

## License

This project is provided as-is for demonstration purposes.

## Contributing

Contributions welcome! Please ensure:
- All tests pass
- Numeric answers are computed from data (not LLM)
- Evidence chunks are included in responses

## Support

For issues or questions, please check:
1. Test suite output
2. Processed data statistics
3. Architecture documentation

