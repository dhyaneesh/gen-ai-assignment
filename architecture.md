# Retail Insights Assistant - Architecture & Scaling Plan

## System Architecture

```
┌─────────────────┐
│   CSV Input     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   ingest.py     │  → Parse, validate, type coercion
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  preprocess.py  │  → Chunk by (Months, CUSTOMER, Style)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ embed_index.py  │  → Generate embeddings, build FAISS index
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ query_service.py│  → RAG: Retrieve → Aggregate → LLM
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ streamlit_app.py│  → UI: Chat, visualizations, reports
└─────────────────┘
```

## Component Details

### 1. Ingestion Layer (`ingest.py`)

**Responsibilities**:
- Read CSV (supports chunked reading for large files)
- Parse DATE → datetime
- Infer canonical month from "21-Jun" → "2021-06"
- Coerce types: PCS (int), RATE (float), GROSS AMT (float)
- Validate and report missing values
- Output cleaned Parquet

**Output**: `sales_data.parquet`, `ingestion_stats.json`

### 2. Preprocessing Layer (`preprocess.py`)

**Responsibilities**:
- Group data into semantic chunks
- Default: Group by (Months, CUSTOMER, Style)
- Alternative: Daily grouping
- Create metadata: {index_range, dates, totals, SKUs, sizes}
- Generate text representation for embedding

**Output**: `chunks.csv`, `chunks_data.json`, `metadata.json`

### 3. Embedding & Indexing (`embed_index.py`)

**Responsibilities**:
- Load sentence transformer model
- Generate embeddings in batches
- Build FAISS L2 index
- Store metadata mapping (chunk_id → metadata)

**Output**: `faiss_index.bin`, `embeddings.npy`, `metadata_map.pkl`

### 4. Query Service (`query_service.py`)

**Responsibilities**:
- Parse filters from questions (Months, DATE, CUSTOMER, Style, SKU)
- Apply metadata filters → candidate chunks
- Semantic search in FAISS → top-k chunks
- Compute numeric aggregates from dataframe
- Format prompt with context + aggregates
- Call LLM (or generate basic response)
- Return answer + evidence + aggregates

**Key Methods**:
- `parse_filters()`: Extract filters from natural language
- `apply_metadata_filters()`: Filter chunks by metadata
- `retrieve_chunks()`: Semantic search
- `compute_aggregates()`: Pandas aggregations
- `query()`: End-to-end query processing

### 5. UI Layer (`streamlit_app.py`)

**Responsibilities**:
- File upload and processing pipeline
- Chat interface
- Evidence panel (top-3 chunks)
- Visualizations (charts)
- Summary report generation
- Export to markdown

## Data Flow

```
CSV → Parquet → Chunks → Embeddings → FAISS Index
                                    ↓
                            Query → Filter → Search → Aggregate → LLM → Answer
```

## Scaling to 100GB

### Current Prototype Limitations

- **Memory**: Loads entire dataset into RAM
- **Embedding**: Single-threaded, sequential batches
- **Index**: FAISS in-memory (not sharded)
- **Storage**: Local filesystem

### Production Architecture for 100GB

#### 1. Storage Layer

**Raw Data**:
- Store CSVs in **S3/GCS** (object storage)
- Partition by: `year=2021/month=06/customer=.../file.csv`
- Use lifecycle policies for cold storage

**Processed Data**:
- Convert to **Parquet/Delta Lake** format
- Partition by: `year=2021/month=06/customer=...`
- Store in **S3/GCS** or **HDFS**
- Benefits: Columnar, compressed, queryable

**Vector Embeddings**:
- Store as **Parquet** (float32 arrays) as backup
- Primary: Managed vector DB (Pinecone/Milvus/Weaviate)
- Partition index by month ranges or customer shards

#### 2. Processing Layer

**Batch Processing**:
- Use **Apache Spark** or **Databricks**
- Process in parallel across partitions
- Chunking strategy: Larger windows (week×region×style) to reduce chunk count
- Embedding generation: Distributed across worker nodes

**Incremental Updates**:
- Micro-batch new files (hourly/daily)
- Transform → Embed → Upsert vectors
- Avoid full reindex (only update affected partitions)

#### 3. Vector Database

**Options**:

1. **Pinecone** (Managed):
   - Pros: Fully managed, auto-scaling, metadata filtering
   - Cons: Cost (~$70/month for 1M vectors)
   - Best for: Quick deployment, moderate scale

2. **Milvus** (Self-hosted):
   - Pros: Open-source, scalable, supports sharding
   - Cons: Infrastructure management
   - Best for: Large scale, cost control

3. **Weaviate** (Cloud/Self-hosted):
   - Pros: GraphQL API, hybrid search
   - Cons: Learning curve
   - Best for: Complex queries, graph relationships

**Sharding Strategy**:
- Partition by `canonical_month` (12 shards)
- Or by `CUSTOMER` hash (N shards)
- Reduces search scope by 10-100x

#### 4. Query Layer

**Numeric Aggregations**:
- Query **BigQuery/Snowflake** or **Spark SQL** against Parquet
- Fast, accurate, no LLM hallucination
- Use partitioned tables for performance

**Semantic Search**:
- Query vector DB with metadata filters
- Retrieve top-k chunks
- Combine with numeric aggregates

**LLM Layer**:
- Use **OpenAI API** or self-hosted (Llama, Mistral)
- Batch requests for cost efficiency
- Cache common queries

#### 5. Caching & Performance

**Caching Strategy**:
- Cache frequent queries (Redis/Memcached)
- Cache embeddings for common filters
- Cache LLM responses (with TTL)

**Cold Storage**:
- Keep only recent N months in vector DB
- Archive older data to S3
- Load on-demand if needed

### Cost & Latency Tradeoffs

| Component | Prototype | Production (100GB) |
|-----------|-----------|-------------------|
| **Storage** | Local disk | S3: ~$23/TB/month |
| **Processing** | Single machine | Spark cluster: ~$500-2000/month |
| **Vector DB** | FAISS (free) | Pinecone: ~$70-700/month |
| **LLM API** | Optional | ~$0.0002/query |
| **Query Latency** | < 3s | < 1s (with caching) |
| **Ingestion Time** | Minutes | Hours (distributed) |

### Incremental Update Plan

1. **New Files Arrive** (S3 event trigger)
2. **Validate & Transform** (Spark job)
3. **Generate Embeddings** (Distributed workers)
4. **Upsert to Vector DB** (Batch API)
5. **Update Metadata Index** (Atomic update)
6. **Invalidate Cache** (Query cache)

**Frequency**: Hourly micro-batches, daily full sync

### Monitoring & Observability

**Metrics to Track**:
- Embedding throughput (vectors/second)
- Index latency (query time)
- LLM tokens/cost per query
- Accuracy checks (periodic test queries)
- Data freshness (last update time)

**Tools**:
- **Prometheus** + **Grafana** for metrics
- **ELK Stack** for logs
- **DataDog** or **New Relic** for APM

### Example Production Setup

```
┌─────────────┐
│   S3/GCS    │  Raw CSVs, Parquet partitions
└──────┬──────┘
       │
       ▼
┌─────────────┐
│   Spark     │  Batch processing, aggregations
│  Cluster    │
└──────┬──────┘
       │
       ├──→ Parquet (S3) ──→ BigQuery/Snowflake (numeric queries)
       │
       └──→ Embeddings ──→ Pinecone/Milvus (semantic search)
                              │
                              ▼
                         ┌─────────────┐
                         │  API Layer  │  FastAPI/Flask
                         └──────┬──────┘
                                │
                                ▼
                         ┌─────────────┐
                         │   Streamlit │  UI
                         │     / Web   │
                         └─────────────┘
```

## Migration Path

1. **Phase 1**: Move to cloud storage (S3/GCS)
2. **Phase 2**: Convert to Parquet, partition by month
3. **Phase 3**: Set up Spark cluster for processing
4. **Phase 4**: Migrate to managed vector DB
5. **Phase 5**: Implement incremental updates
6. **Phase 6**: Add caching and optimization

## Conclusion

The prototype is designed for small-to-medium datasets (< 10GB). For 100GB+ production deployments:

- Use distributed processing (Spark)
- Partition data by time/customer
- Use managed vector DB with sharding
- Query numeric data from data warehouse
- Implement incremental updates
- Add caching and monitoring

Expected production latency: **< 1s** (with caching), **< 3s** (cold queries).

