from fastapi import APIRouter, HTTPException
from langchain_groq import ChatGroq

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
agent_model = ChatGroq(
    model=settings.groq_model,
    api_key=settings.groq_api_key,
    temperature=0,
)
agent_service = AgentService(agent_model, document_pipeline, news_pipeline)
ticker_extractor = TickerExtractor(document_repository, news_repository, agent_model)


@router.post(
    "/agent",
    response_model=AgentResponse,
    responses={400: {"description": "Empresa indexada não identificada na pergunta."}},
)
async def agent(payload: AgentRequest) -> AgentResponse:
    ticker = await ticker_extractor.extract_ticker(payload.query)
    if ticker is None:
        raise HTTPException(
            status_code=400,
            detail=(
                "Não foi possível identificar uma empresa indexada. "
                "Inclua o nome ou ticker na pergunta."
            ),
        )

    return await agent_service.analyze(payload.query, ticker, limit=payload.limit)
