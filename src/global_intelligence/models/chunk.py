from datetime import date

from pydantic import BaseModel, Field

from global_intelligence.models.embeddings import Embeddings


class ChunkMetadata(BaseModel):
    ticker: str = Field(description="Ticker da empresa, como AAPL.")
    company_name: str = Field(description="Nome da empresa.")
    form_type: str = Field(description="Tipo da fonte, como 10-K, 10-Q ou NEWS.")
    report_date: date = Field(description="Data do período reportado ou da publicação da notícia.")
    source_url: str = Field(description="URL da fonte original.")


class Chunk(BaseModel):
    id: str = Field(description="Identificador único do chunk.")
    content: str = Field(description="Texto do chunk.")
    metadata: ChunkMetadata = Field(description="Metadados da fonte do chunk.")
    embeddings: Embeddings = Field(description="Embeddings gerados para o conteúdo.")
