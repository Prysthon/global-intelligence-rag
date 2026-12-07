from collections.abc import Mapping
from typing import Any

from sqlalchemy import Engine, Select, Table, func, insert, select
from sqlalchemy.dialects.postgresql import insert as postgres_insert

from global_intelligence.models import (
    Chunk,
    ChunkMetadata,
    Embeddings,
    SearchResult,
)


class ChunkRepository:
    def __init__(self, engine: Engine, table: Table):
        self._engine = engine
        self._table = table

    def insert_chunks(self, chunks: list[Chunk]) -> None:
        records = [self._to_record(chunk) for chunk in chunks]
        with self._engine.begin() as connection:
            connection.execute(insert(self._table), records)

    def insert_document_if_new(self, chunks: list[Chunk]) -> bool:
        if not chunks:
            return False

        first_chunk, *remaining_chunks = chunks
        insert_first = (
            postgres_insert(self._table)
            .values(self._to_record(first_chunk))
            .on_conflict_do_nothing(index_elements=[self._table.c.id])
            .returning(self._table.c.id)
        )
        with self._engine.begin() as connection:
            if connection.execute(insert_first).scalar_one_or_none() is None:
                return False
            if remaining_chunks:
                connection.execute(
                    insert(self._table),
                    [self._to_record(chunk) for chunk in remaining_chunks],
                )
        return True

    def count_chunks(self, chunk_ids: list[str]) -> int:
        query = (
            select(func.count())
            .select_from(self._table)
            .where(self._table.c.id.in_(chunk_ids))
        )

        with self._engine.connect() as connection:
            return connection.execute(query).scalar_one()

    def list_companies(self) -> list[tuple[str, str]]:
        query = select(self._table.c.ticker, self._table.c.company_name).distinct()
        with self._engine.connect() as connection:
            return [(ticker, name) for ticker, name in connection.execute(query)]

    def search_dense(
        self,
        query_dense: list[float],
        *,
        ticker: str | None = None,
        form_type: str | None = None,
    ) -> list[SearchResult]:
        dense_distance = self._table.c.dense_embedding.cosine_distance(
            query_dense
        ).label("distance")
        query = (
            self._matching_chunks(ticker, form_type)
            .add_columns(dense_distance)
            .order_by(dense_distance)
            .limit(10)
        )

        with self._engine.connect() as connection:
            rows = connection.execute(query).mappings().all()

        return [
            SearchResult(
                id=row["id"],
                content=row["content"],
                metadata=self._metadata_from_record(row),
                colbert_embedding=row["colbert_embedding"],
                distance=row["distance"],
            )
            for row in rows
        ]

    def get_chunks(
        self, *, ticker: str | None = None, form_type: str | None = None
    ) -> list[Chunk]:
        query = self._matching_chunks(ticker, form_type)
        with self._engine.connect() as connection:
            rows = connection.execute(query).mappings().all()

        return [
            Chunk(
                id=row["id"],
                content=row["content"],
                metadata=self._metadata_from_record(row),
                embeddings=Embeddings(
                    dense=row["dense_embedding"],
                    sparse=row["sparse_embedding"],
                    colbert=row["colbert_embedding"],
                ),
            )
            for row in rows
        ]

    def _matching_chunks(self, ticker: str | None, form_type: str | None) -> Select:
        query = self._table.select()
        if ticker is not None:
            query = query.where(func.upper(self._table.c.ticker) == ticker.strip().upper())
        if form_type is not None:
            query = query.where(self._table.c.form_type == form_type)
        return query

    @staticmethod
    def _to_record(chunk: Chunk) -> dict[str, Any]:
        return {
            "id": chunk.id,
            "content": chunk.content,
            "dense_embedding": chunk.embeddings.dense,
            "sparse_embedding": chunk.embeddings.sparse.model_dump(),
            "colbert_embedding": chunk.embeddings.colbert,
            "ticker": chunk.metadata.ticker,
            "company_name": chunk.metadata.company_name,
            "form_type": chunk.metadata.form_type,
            "report_date": chunk.metadata.report_date,
            "source": chunk.metadata.source_url,
        }

    @staticmethod
    def _metadata_from_record(row: Mapping[str, Any]) -> ChunkMetadata:
        return ChunkMetadata(
            ticker=row["ticker"],
            company_name=row["company_name"],
            form_type=row["form_type"],
            report_date=row["report_date"],
            source_url=row["source"],
        )
