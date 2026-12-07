import asyncio

from fastapi import APIRouter, HTTPException

from global_intelligence.api.routers.search import (
    document_pipeline,
    document_repository,
    news_pipeline,
    news_repository,
    settings,
)
from global_intelligence.models.agent import AgentRequest, AgentResponse
from global_intelligence.retrieval.agent import AgentService
from global_intelligence.retrieval.ticker_extractor import TickerExtractor

router = APIRouter(tags=["agent"])
agent_service = AgentService(settings, document_pipeline, news_pipeline)
ticker_extractor = TickerExtractor(document_repository, news_repository)


@router.post(
    "/agent",
    response_model=AgentResponse,
    responses={400: {"description": "Ticker ausente, ambíguo ou fora do índice."}},
)
async def agent(payload: AgentRequest) -> AgentResponse:
    ticker = await asyncio.to_thread(
        ticker_extractor.extract_ticker, payload.query, payload.ticker
    )
    if ticker is None:
        raise HTTPException(
            status_code=400, detail="Informe um ticker indexado para identificar a empresa."
        )

    return await agent_service.analyze(payload.query, ticker, limit=payload.limit)
