# global-intelligence-rag

A project for studying retrieval-augmented generation (RAG) over SEC filings and
Yahoo Finance news. It uses hybrid search to answer questions and support
parallel financial analysis.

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
- Runs fundamental, momentum and news sentiment analyses concurrently and
  combines their findings with the supporting passages.

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion
        SEC["SEC EDGAR: latest 10-K and 10-Q"] --> Sections["Selected filing sections"]
        Sections --> Chunker["Semantic chunking: HDBSCAN and token limits"]
        Chunker --> PassageEmbeddings["Dense, sparse and ColBERT embeddings"]
        PassageEmbeddings --> DB[(document_chunks)]
        Yahoo["Yahoo Finance"] --> NewsText["Trafilatura and paragraph chunking"]
        NewsText --> NewsEmbeddings["Dense, sparse and ColBERT embeddings"]
        NewsEmbeddings --> News[(news_chunks)]
    end

    subgraph Retrieval
        Question["Query, k and filters"] --> QueryEmbeddings["Query embeddings"]
        DB --> Candidates["Matching chunks from the selected table"]
        News --> Candidates
        QueryEmbeddings --> Dense["Dense cosine search: top 10"]
        QueryEmbeddings --> Sparse["Sparse dot product: top 10"]
        Candidates --> Dense
        Candidates --> Sparse
        Dense --> RRF["RRF: up to 20 candidates"]
        Sparse --> RRF
        RRF --> ColBERT["ColBERT MaxSim reranking"]
        QueryEmbeddings --> ColBERT
        ColBERT --> Results["Top-k passages and source metadata"]
    end

    Results --> Search["POST /search/documents or /search/news"]
    Results -->|"Filing passages"| Context["Question and retrieved context"]
    Context --> LLM["LangChain and Groq LLM"]
    LLM --> RAG["POST /rag: answer and retrieved passages"]
    Results -->|"Filing passages"| RAG
```

The ingestion and query flows share the embedding service and database repository.
The search routes use the same ranking logic over separate tables in PostgreSQL
with pgvector. `/rag` shares the filings pipeline with `/search/documents`.

### Parallel analysis workflow

```mermaid
flowchart TD
    Request["POST /agent"] --> Match["Match the first indexed company in the question"]
    Match -->|"Unique match"| Ticker["Resolved ticker"]
    Match -->|"No match or tie"| Fallback["Resolve ticker with LangChain and Groq"]
    Fallback -->|"Indexed ticker"| Ticker
    Fallback -->|"Unresolved"| Invalid["HTTP 400"]
    Match -->|"Empty index"| Invalid

    subgraph Branches["Concurrent analyses"]
        Fundamentals["Fundamentals · 4 searches over 10-K filings"]
        Momentum["Momentum · 3 searches over 10-Q filings"]
        Sentiment["Sentiment · 1 search over indexed news"]
    end

    Ticker --> Fundamentals
    Ticker --> Momentum
    Ticker --> Sentiment
    Fundamentals --> Aggregate["Aggregate available analyses"]
    Momentum --> Aggregate
    Sentiment --> Aggregate
    Aggregate --> Response["Analyses, synthesis and cited passages"]
```

The workflow starts the three branches with `asyncio.gather`. Each branch uses
the corresponding hybrid retrieval pipeline in a worker thread. Branches with
matching passages deduplicate them by chunk ID and generate a structured
analysis with LangChain and ChatGroq. Once the branches finish, the aggregator
synthesizes the available analyses and their source references.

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
├── prompts/               # Prompts for RAG and parallel analysis
├── retrieval/
│   ├── sparse.py          # Sparse similarity and ranking
│   ├── fusion.py          # Reciprocal Rank Fusion
│   ├── reranker.py        # ColBERT scoring
│   ├── pipeline.py        # Hybrid retrieval and score normalization
│   ├── rag.py             # Context construction and answer generation
│   ├── ticker_extractor.py # Ticker resolution from indexed company metadata
│   └── agent.py           # Parallel analysis and aggregation
└── api/
    ├── main.py            # FastAPI application
    └── routers/           # Health, search, RAG and agent endpoints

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

## Unit tests

Run the suite from the repository root with Python and uv.

```bash
uv run --locked pytest tests/unit
```

The tests use mocked repositories, retrieval pipelines and LLM responses. They
cover ticker resolution and the agent's recommendation rule when evidence is
incomplete. The ticker tests read their cases from the
[ticker dataset](evaluations/datasets/ticker.json).

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Returns `{"status": "ok"}` when the API is responding |
| `POST` | `/search/documents` | Searches SEC filings with optional ticker and form type filters |
| `POST` | `/search/news` | Searches indexed news with an optional ticker filter |
| `POST` | `/search` | Alias for `/search/documents` |
| `POST` | `/rag` | Returns a generated answer and the passages supplied as context |
| `POST` | `/agent` | Runs and aggregates three financial analyses for one indexed ticker |

### Search

Both search routes take `query`, a positive `k` that defaults to `3`, and an
optional case-insensitive `ticker`. Document search also accepts `form_type`
(`10-K` or `10-Q`).

```bash
curl -X POST http://127.0.0.1:8000/search/documents \
  -H 'Content-Type: application/json' \
  -d '{"query": "What are the main financial risks?", "ticker": "AAPL", "form_type": "10-K"}'

curl -X POST http://127.0.0.1:8000/search/news \
  -H 'Content-Type: application/json' \
  -d '{"query": "What are the recent product announcements?", "ticker": "AAPL"}'
```

Both routes return `results` with `content`, `metadata` and `colbert_score` for
each passage. Metadata includes `ticker`, `company_name` and `source_url`. Filing
results also have `form_type` and `report_date` (the end of the reporting period).
News results have `published_date` (the UTC publication date). An empty result
is returned as `{"results": []}`. News search returns HTTP `503` if the news table
has yet to be created by ingestion.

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

`/rag` takes `query` and a positive `k` that defaults to `3`. The retrieval
pipeline considers at most 20 fused candidates per query.

### Parallel analysis

```bash
curl -X POST http://127.0.0.1:8000/agent \
  -H 'Content-Type: application/json' \
  -d '{"query": "What are the main risks and opportunities for Apple?", "limit": 3}'
```

The API takes `query` and an optional `limit` of 1 through 20 passages per
search, with a default of 3. It selects the first indexed company named in
the question or identified by its ticker. When local matching cannot resolve
the company, LangChain and Groq try to select it from the indexed candidates.
The response includes the resolved `ticker`. An unresolved question returns
HTTP `400` with instructions to include a company name or ticker in the question.

Fundamentals uses `10-K` filings, momentum uses `10-Q` filings, and sentiment
uses indexed news. The API returns each analysis, `final_recommendation` and
`sources` grouped by branch with references such as `F1`, dates and original URLs.
An empty branch has a null analysis. The aggregation returns a null `action`
when coverage is incomplete, alongside a synthesis of the available evidence.
