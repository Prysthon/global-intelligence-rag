# global-intelligence-rag

A project for studying retrieval-augmented generation (RAG) over public corporate
documents. It collects SEC filings, retrieves relevant passages with hybrid search,
and uses a language model to answer questions with the retrieved context.

The project is under development, with a focus on embeddings, semantic chunking,
retrieval and the integration of these components into an API.

## What it does

- Fetches the latest **10-K** and **10-Q** filings for the configured companies
  directly from SEC EDGAR.
- Extracts selected sections and splits their text using semantic clustering and
  token-aware chunking.
- Collects recent Yahoo Finance articles with yfinance, extracts their text with
  Trafilatura and indexes them in a separate `news_chunks` table.
- Generates dense, sparse and ColBERT embeddings for each chunk.
- Stores text, embeddings and source metadata in **PostgreSQL with pgvector**.
- Combines dense and sparse rankings using **Reciprocal Rank Fusion (RRF)**, then
  reranks the candidates with **ColBERT**.
- Exposes search and RAG through **FastAPI**.
- Generates answers using **LangChain and a model hosted on Groq**, returning the
  retrieved passages and their sources alongside the answer.

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion
        SEC["SEC EDGAR: latest 10-K and 10-Q"] --> Sections["Selected filing sections"]
        Sections --> Chunker["Semantic chunking: HDBSCAN and token limits"]
        Chunker --> PassageEmbeddings["Dense, sparse and ColBERT embeddings"]
        PassageEmbeddings --> DB[(PostgreSQL + pgvector)]
        Yahoo["Yahoo Finance"] --> NewsText["Trafilatura and paragraph chunking"]
        NewsText --> NewsEmbeddings["Dense, sparse and ColBERT embeddings"]
        NewsEmbeddings --> News[("news_chunks in the same PostgreSQL database")]
    end

    subgraph Retrieval
        Question["Question and k"] --> QueryEmbeddings["Query embeddings"]
        QueryEmbeddings --> Dense["Dense cosine search: top 10"]
        QueryEmbeddings --> Sparse["Sparse dot product: top 10"]
        DB --> Dense
        DB --> Sparse
        Dense --> RRF["RRF: up to 20 candidates"]
        Sparse --> RRF
        RRF --> ColBERT["ColBERT MaxSim reranking"]
        QueryEmbeddings --> ColBERT
        ColBERT --> Results["Top-k passages and source metadata"]
    end

    Results --> Search["POST /search: retrieved passages"]
    Results --> Context["Question and retrieved context"]
    Context --> LLM["LangChain and Groq LLM"]
    LLM --> RAG["POST /rag: answer and retrieved passages"]
    Results --> RAG
```

The ingestion and query flows share the embedding service and database repository.
The API reuses the same retrieval pipeline for `/search` and `/rag`.

## Stack

| Component | Implementation |
| --- | --- |
| Document collection | EdgarTools, yfinance and Trafilatura |
| Chunking | Sentence Transformers, HDBSCAN and a tokenizer |
| Dense embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Sparse embeddings | FastEmbed `Qdrant/bm25` representations |
| Reranking | `colbert-ir/colbertv2.0` |
| Storage | PostgreSQL, pgvector, SQLAlchemy Core and psycopg |
| Data contracts and configuration | Pydantic and pydantic-settings |
| API | FastAPI and Uvicorn |
| Answer generation | LangChain and ChatGroq |

The language model is configured through `GROQ_MODEL`; `.env.example` uses
`openai/gpt-oss-20b`, served by Groq.

## Project structure

```text
src/global_intelligence/
├── config.py              # Environment settings and ingestion defaults
├── models/                # Typed filings, embeddings, chunks and API contracts
├── database/
│   ├── connection.py      # Database engine and explicit schema setup
│   ├── schema.py          # Table and column definitions
│   └── repository.py      # Persistence and database queries
├── embeddings/
│   └── service.py         # Document and query embeddings
├── ingestion/
│   ├── edgar_client.py    # Filing collection and section extraction
│   ├── news_client.py     # Yahoo Finance listing and article extraction
│   ├── news_pipeline.py   # Incremental news ingestion
│   ├── simple_chunker.py  # Paragraph chunking for news
│   ├── chunker.py         # Semantic chunking
│   └── pipeline.py        # Collection, encoding and persistence
├── retrieval/
│   ├── sparse.py          # Sparse similarity and ranking
│   ├── fusion.py          # Reciprocal Rank Fusion
│   ├── reranker.py        # ColBERT scoring
│   ├── pipeline.py        # Hybrid retrieval and score normalization
│   └── rag.py             # Context construction and answer generation
└── api/
    ├── main.py            # FastAPI application
    └── routers/           # Health, search and RAG endpoints

scripts/
├── setup_database.py      # Recreate the configured filings table
├── ingest.py              # Collect and index filings and news
└── search.py              # Run an example query from the command line
```

## Run locally

Requirements: Python **3.12.6 or newer**, [uv](https://docs.astral.sh/uv/), and Docker
with Docker Compose.

### 1. Install dependencies and configure the environment

```bash
uv sync
cp .env.example .env
```

Edit `.env` with your EDGAR contact email and Groq API key. The example also
contains the database URL, embedding models and Groq model.

Defaults in `src/global_intelligence/config.py` select `AAPL` and both `10-K` and
`10-Q`. Update `Settings.tickers` to include additional companies. The table name
defaults to `document_chunks` and can be configured with `TABLE_NAME`.

### 2. Start PostgreSQL

```bash
docker compose up -d postgres
```

Compose starts PostgreSQL with pgvector on port `5432` and persists its data in a
Docker volume.

### 3. Ingest filings and news

```bash
uv run scripts/ingest.py
```

The script prepares the database once, then indexes the configured SEC filings
and recent Yahoo Finance news with a shared embedding service. It recreates the
filings table on each run and creates `news_chunks` if needed. The first run may
download the embedding and chunking models.
`uv run scripts/setup_database.py` recreates the filings table separately.

For news, the command checks up to 50 recent items per configured ticker
(`AAPL` by default) and selects up to 10 stories with a `finance.yahoo.com`
canonical URL and a valid publication date. Set `NEWS_MAX_STORIES` in `.env`
to adjust how many stories are selected. Limits above 50 also increase the
number of items checked. Trafilatura extracts the selected articles, and the
chunks follow the same 300-token budget as filings.

`news_chunks` uses the same schema as the filings table. The `form_type` is
`NEWS`, `report_date` stores the UTC publication date, and `source` stores the
canonical URL. The title appears at the start of the first chunk. Each ticker
and article URL is indexed once, so later runs keep the full history.
`/search` and `/rag` currently query the filings table.

### 4. Start the API

```bash
uv run uvicorn global_intelligence.api.main:app --app-dir src --reload
```

- API: `http://127.0.0.1:8000`
- Interactive documentation: `http://127.0.0.1:8000/docs`

To query the existing database without starting the API:

```bash
uv run scripts/search.py
```

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Returns `{"status": "ok"}` when the API is responding |
| `POST` | `/search` | Returns passages, source metadata and normalized ColBERT scores |
| `POST` | `/rag` | Returns a generated answer and the passages supplied as context |

### Search

```bash
curl -X POST http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "What are the main financial risks?", "k": 3}'
```

`SearchResponse.results` contains objects with `content`, `metadata` and
`colbert_score`. Metadata includes `ticker`, `company_name`, `form_type`,
`report_date` and `source_url`. The report date identifies the end of the reporting
period. IDs, embedding matrices and intermediate ranking scores remain internal.

### RAG

```bash
curl -X POST http://127.0.0.1:8000/rag \
  -H 'Content-Type: application/json' \
  -d '{"query": "What credit risks are associated with the investment portfolio?", "k": 3}'
```

`RagResponse` contains:

- `query`: the original question.
- `answer`: the language model's response.
- `results`: the passages and source metadata used to build the context.

Both requests accept `query` and a positive `k`, which defaults to `3`. The current
retrieval configuration considers at most 20 fused candidates, so increasing `k`
beyond that does not expand the candidate pool.
