# Quick Start Guide

## Installation (5 minutes)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Set up OpenAI API key for LLM features
cp config.example.env .env
# Edit .env and add: OPENAI_API_KEY=your_key_here
```

## Run the Pipeline

### Option 1: Automated Pipeline (Recommended)

```bash
python run_pipeline.py "International sale Report(in).csv"
```

This will:
1. Ingest and validate the CSV
2. Create semantic chunks
3. Generate embeddings and build FAISS index

### Option 2: Manual Steps

```bash
# Step 1: Ingest
python ingest.py "International sale Report(in).csv"

# Step 2: Preprocess
python preprocess.py processed/sales_data.parquet

# Step 3: Embed and index
python embed_index.py processed/chunks_data.json
```

## Launch the UI

```bash
streamlit run streamlit_app.py
```

Then:
1. Open your browser to the URL shown (usually http://localhost:8501)
2. If data is already processed, it will load automatically
3. Otherwise, upload a CSV via the sidebar
4. Start asking questions!

## Example Queries

Try these in the chat interface:

1. **"Which CUSTOMER had the highest total GROSS AMT in 21-Jun?"**
2. **"Top 5 SKUs by GROSS AMT across all Months"**
3. **"Which Size had the most PCS sold overall?"**
4. **"Show sales trend for SKU MEN5004 across Months"**

## Run Tests

```bash
pytest tests/test_aggregations.py -v
```

## Troubleshooting

**Issue**: `ModuleNotFoundError: No module named 'faiss'`
- **Solution**: `pip install faiss-cpu` (or `faiss-gpu` for GPU)

**Issue**: Memory error during embedding
- **Solution**: Reduce batch_size in `embed_index.py` (line 10, change `batch_size=32` to `batch_size=16`)

**Issue**: OpenAI API errors
- **Solution**: System works without OpenAI (basic responses). Add API key to `.env` for LLM features.

**Issue**: Date parsing errors
- **Solution**: Ensure DATE column format is `M/D/YYYY` (e.g., `6/5/2021`)

## Next Steps

- Read [README.md](README.md) for detailed documentation
- Check [architecture.md](architecture.md) for scaling to large datasets
- Explore the code in `query_service.py` to customize queries

