import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from global_intelligence.config import DocumentSettings, NewsSettings
from global_intelligence.database.connection import Database
from global_intelligence.database.repository import ChunkRepository
from global_intelligence.database.schema import NEWS_TABLE_NAME, create_chunk_table
from global_intelligence.embeddings.service import EmbeddingService
from global_intelligence.ingestion.chunker import SemanticChunker
from global_intelligence.ingestion.edgar_client import EdgarClient
from global_intelligence.ingestion.news_client import NewsClient
from global_intelligence.ingestion.news_pipeline import NewsIngestionPipeline
from global_intelligence.ingestion.pipeline import DocumentIngestionPipeline
from global_intelligence.ingestion.simple_chunker import SimpleChunker


def main():
    document_settings = DocumentSettings()
    news_settings = NewsSettings()
    embedding_service = EmbeddingService(
        document_settings.dense_model,
        document_settings.sparse_model,
        document_settings.colbert_model,
    )

    database = Database(
        database_url=document_settings.database_url,
        dense_dimension=document_settings.dense_dimension,
        table_name=document_settings.table_name,
    )
    news_table = create_chunk_table(
        database.metadata, document_settings.dense_dimension, NEWS_TABLE_NAME
    )
    database.setup()

    document_repository = ChunkRepository(database.engine, database.table)
    document_pipeline = DocumentIngestionPipeline(
        EdgarClient(document_settings.edgar_identity),
        SemanticChunker(model_name=document_settings.dense_model),
        embedding_service,
        document_repository,
    )
    document_chunks = document_pipeline.run(
        document_settings.tickers, document_settings.form_types
    )
    document_count = document_repository.count_chunks([chunk.id for chunk in document_chunks])
    print(f"Documentos: {document_count} chunks confirmados no banco.")

    news_repository = ChunkRepository(database.engine, news_table)
    news_pipeline = NewsIngestionPipeline(
        NewsClient(),
        SimpleChunker(model_name=document_settings.dense_model),
        embedding_service,
        news_repository,
    )
    news_chunks = news_pipeline.run(document_settings.tickers, news_settings.news_max_stories)
    news_count = news_repository.count_chunks([chunk.id for chunk in news_chunks])
    print(f"Notícias: {news_count} novos chunks confirmados no banco.")


if __name__ == "__main__":
    main()
