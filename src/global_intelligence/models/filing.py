from pydantic import BaseModel, Field

from global_intelligence.models.chunk import ChunkMetadata


class FilingData(BaseModel):
    metadata: ChunkMetadata = Field(description="Identificação do relatório coletado.")
    items: dict[str, str] = Field(description="Texto de cada seção extraída do relatório.")
