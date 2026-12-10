import asyncio
from datetime import date
from unittest.mock import AsyncMock, Mock

from langchain_core.runnables import RunnableLambda
from langchain_groq import ChatGroq

from global_intelligence.models.agent import (
    FinalRecommendation,
    FundamentalAnalysis,
    MomentumAnalysis,
)
from global_intelligence.models.chunk import ChunkMetadata
from global_intelligence.models.search import SearchResponse, SearchResult
from global_intelligence.retrieval.agent import AgentService
from global_intelligence.retrieval.pipeline import RetrievalPipeline


def test_analyze_clears_buy_recommendation_without_sentiment_sources():
    def search_documents(_query, *, ticker, form_type, **_options):
        return SearchResponse(
            results=[
                SearchResult(
                    id=form_type,
                    content=f"Receita em crescimento no relatório {form_type}.",
                    metadata=ChunkMetadata(
                        ticker=ticker,
                        company_name="Apple Inc.",
                        form_type=form_type,
                        report_date=date(2025, 9, 30),
                        source_url=f"https://example.com/filings/{form_type}",
                    ),
                    colbert_embedding=[],
                )
            ]
        )

    documents = Mock(spec=RetrievalPipeline)
    documents.search.side_effect = search_documents
    news = Mock(spec=RetrievalPipeline)
    news.search.return_value = SearchResponse(results=[])

    model_responses = {
        FundamentalAnalysis: FundamentalAnalysis(
            overall_investment_thesis="A receita anual cresceu.",
            investment_grade="A",
            confidence_score=0.8,
            key_strengths=["Crescimento da receita"],
            key_concerns=[],
        ),
        MomentumAnalysis: MomentumAnalysis(
            overall_momentum="positive",
            momentum_strength="strong",
            key_momentum_drivers=["Receita trimestral em alta"],
            momentum_risks=[],
            short_term_outlook="bullish",
            momentum_score=0.8,
        ),
        FinalRecommendation: FinalRecommendation(
            action="BUY",
            confidence=0.8,
            rationale="Os relatórios indicam crescimento.",
            key_risks=[],
            key_opportunities=["Crescimento da receita"],
            time_horizon="Medium-term",
        ),
    }
    llm = AsyncMock(side_effect=model_responses.__getitem__)

    def with_structured_output(schema, **_options):
        async def respond(_prompt):
            return await llm(schema)

        return RunnableLambda(respond)

    model = Mock(spec=ChatGroq)
    model.with_structured_output.side_effect = with_structured_output
    service = AgentService(model, documents, news)

    result = asyncio.run(service.analyze("Como está a Apple?", ticker="AAPL"))

    assert result.fundamental_analysis == model_responses[FundamentalAnalysis]
    assert result.momentum_analysis == model_responses[MomentumAnalysis]
    assert result.sentiment_analysis is None
    llm.assert_any_await(FinalRecommendation)
    assert result.final_recommendation.action is None
