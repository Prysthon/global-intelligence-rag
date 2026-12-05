import json
from uuid import NAMESPACE_URL, uuid5

from global_intelligence.database.repository import ChunkRepository
from global_intelligence.embeddings.service import EmbeddingService
from global_intelligence.ingestion.news_client import NewsClient
from global_intelligence.ingestion.simple_chunker import SimpleChunker
from global_intelligence.models import DocumentChunk


class NewsIngestionPipeline:
    def __init__(
        self,
        client: NewsClient,
        chunker: SimpleChunker,
        embedding_service: EmbeddingService,
        repository: ChunkRepository,
    ):
        self._client = client
        self._chunker = chunker
        self._embedding_service = embedding_service
        self._repository = repository

    def run(self, tickers: list[str], max_stories: int) -> list[DocumentChunk]:
        chunks = []

        for ticker in tickers:
            for story in self._client.fetch_news(ticker, max_stories):
                metadata = story.metadata
                first_chunk_id = self._chunk_id(metadata.ticker, metadata.source_url, 0)
                if self._repository.count_chunks([first_chunk_id]):
                    continue

                text = self._client.get_text(metadata.source_url)
                if not text or not text.strip():
                    continue

                content = f"{story.title}\n\n{text}"
                story_chunks = [
                    DocumentChunk(
                        id=self._chunk_id(metadata.ticker, metadata.source_url, index),
                        content=chunk,
                        metadata=metadata,
                        embeddings=self._embedding_service.embed_passage(chunk),
                    )
                    for index, chunk in enumerate(self._chunker.create_chunks(content))
                ]
                if self._repository.insert_document_if_new(story_chunks):
                    chunks.extend(story_chunks)

        return chunks

    @staticmethod
    def _chunk_id(ticker: str, source_url: str, index: int) -> str:
        key = json.dumps(["news", ticker, source_url, index])
        return str(uuid5(NAMESPACE_URL, key))
