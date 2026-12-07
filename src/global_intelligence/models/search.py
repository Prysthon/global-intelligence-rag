from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

from global_intelligence.models.chunk import ChunkMetadata


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, description="Texto da consulta.")
    k: int = Field(default=3, ge=1, description="Limite de resultados retornados.")
    ticker: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None = Field(
        default=None, description="Filtra os trechos pelo ticker da empresa."
    )


class DocumentSearchRequest(SearchRequest):
    form_type: Literal["10-K", "10-Q"] | None = Field(
        default=None, description="Filtra os relatórios pelo tipo de formulário."
    )


class SearchResult(BaseModel):
    id: str = Field(exclude=True, description="Identificador do chunk recuperado.")
    content: str = Field(description="Texto do chunk recuperado.")
    metadata: ChunkMetadata = Field(description="Metadados da fonte do resultado.")
    colbert_embedding: list[list[float]] = Field(
        exclude=True, description="Matriz usada no reranking."
    )
    distance: float | None = Field(
        default=None, exclude=True, description="Distância cosseno na busca densa."
    )
    score: float | None = Field(default=None, exclude=True, description="Pontuação da busca esparsa ou do RRF.")
    colbert_score: float | None = Field(
        default=None,
        description="Pontuação ColBERT, normalizada pelo maior score nos resultados finais.",
    )


class SearchResponse(BaseModel):
    results: list[SearchResult] = Field(
        description="Resultados finais da busca, ordenados por relevância."
    )


class NewsMetadata(BaseModel):
    ticker: str = Field(description="Ticker da empresa, como AAPL.")
    company_name: str = Field(description="Nome da empresa.")
    source_url: str = Field(description="URL da matéria.")
    published_date: date = Field(description="Data de publicação da matéria em UTC.")


class NewsSearchResult(BaseModel):
    content: str = Field(description="Texto do chunk da matéria.")
    metadata: NewsMetadata = Field(description="Metadados da matéria que originou o trecho.")
    colbert_score: float | None = Field(
        default=None, description="Pontuação ColBERT normalizada do trecho."
    )


class NewsSearchResponse(BaseModel):
    results: list[NewsSearchResult] = Field(
        description="Trechos de notícias ordenados por relevância."
    )
