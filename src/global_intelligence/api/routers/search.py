from fastapi import APIRouter, HTTPException
from psycopg.errors import UndefinedTable
from sqlalchemy.exc import ProgrammingError

from global_intelligence.config import DocumentSettings
from global_intelligence.database.connection import Database
from global_intelligence.database.repository import ChunkRepository
from global_intelligence.database.schema import NEWS_TABLE_NAME, create_chunk_table
from global_intelligence.embeddings.service import EmbeddingService
from global_intelligence.models import (
    DocumentSearchRequest,
    NewsMetadata,
    NewsSearchResponse,
    NewsSearchResult,
    SearchRequest,
    SearchResponse,
)
from global_intelligence.retrieval.pipeline import RetrievalPipeline

router = APIRouter(tags=["search"])

settings = DocumentSettings()
database = Database(
    database_url=settings.database_url,
    dense_dimension=settings.dense_dimension,
    table_name=settings.table_name,
)
embedding_service = EmbeddingService(
    settings.dense_model, settings.sparse_model, settings.colbert_model
)
document_repository = ChunkRepository(database.engine, database.table)
document_pipeline = RetrievalPipeline(embedding_service, document_repository)
news_table = create_chunk_table(database.metadata, settings.dense_dimension, NEWS_TABLE_NAME)
news_repository = ChunkRepository(database.engine, news_table)
news_pipeline = RetrievalPipeline(embedding_service, news_repository)


@router.post("/search", response_model=SearchResponse, name="search")
@router.post("/search/documents", response_model=SearchResponse)
def search_documents(payload: DocumentSearchRequest) -> SearchResponse:
    return document_pipeline.search(
        payload.query, k=payload.k, ticker=payload.ticker, form_type=payload.form_type
    )


@router.post(
    "/search/news",
    response_model=NewsSearchResponse,
    responses={503: {"description": "Tabela de notícias indisponível."}},
)
def search_news(payload: SearchRequest) -> NewsSearchResponse:
    try:
        response = news_pipeline.search(payload.query, k=payload.k, ticker=payload.ticker)
    except ProgrammingError as exc:
        if not isinstance(exc.orig, UndefinedTable):
            raise
        raise HTTPException(
            status_code=503, detail="Execute a ingestão para criar a tabela de notícias."
        ) from exc

    return NewsSearchResponse(
        results=[
            NewsSearchResult(
                content=result.content,
                metadata=NewsMetadata(
                    ticker=result.metadata.ticker,
                    company_name=result.metadata.company_name,
                    source_url=result.metadata.source_url,
                    published_date=result.metadata.report_date,
                ),
                colbert_score=result.colbert_score,
            )
            for result in response.results
        ]
    )
