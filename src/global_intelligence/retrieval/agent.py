import asyncio
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Generic, TypeVar, cast

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq
from pydantic import BaseModel

from global_intelligence.config import DocumentSettings
from global_intelligence.models.agent import (
    AgentResponse,
    AgentSource,
    AgentSources,
    FinalRecommendation,
    FundamentalAnalysis,
    MomentumAnalysis,
    SentimentAnalysis,
)
from global_intelligence.models.search import SearchResult
from global_intelligence.prompts.financial_analysis import (
    AGGREGATION_PROMPT,
    FUNDAMENTAL_PROMPT,
    FUNDAMENTAL_TOPICS,
    MOMENTUM_PROMPT,
    MOMENTUM_TOPICS,
    SENTIMENT_PROMPT,
    SENTIMENT_TOPICS,
)
from global_intelligence.retrieval.pipeline import RetrievalPipeline

Analysis = TypeVar("Analysis", bound=BaseModel)


@dataclass(frozen=True)
class _AnalysisBranch(Generic[Analysis]):
    pipeline: RetrievalPipeline
    chain: Runnable[dict[str, str], Analysis]
    topics: tuple[str, ...]
    reference_prefix: str
    form_type: str | None = None


def _structured_chain(
    model: ChatGroq, instructions: str, schema: type[Analysis]
) -> Runnable[dict[str, str], Analysis]:
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", instructions),
            (
                "user",
                "Ticker {ticker}\nData de referência {today}\n\n"
                "Pergunta\n{query}\n\nContexto\n{context}",
            ),
        ]
    )
    return cast(
        Runnable[dict[str, str], Analysis],
        prompt | model.with_structured_output(schema, method="json_schema", strict=True),
    )


class AgentService:
    def __init__(
        self,
        settings: DocumentSettings,
        document_pipeline: RetrievalPipeline,
        news_pipeline: RetrievalPipeline,
    ):
        model = ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=0,
        )
        self._fundamental = _AnalysisBranch(
            pipeline=document_pipeline,
            chain=_structured_chain(model, FUNDAMENTAL_PROMPT, FundamentalAnalysis),
            topics=FUNDAMENTAL_TOPICS,
            reference_prefix="F",
            form_type="10-K",
        )
        self._momentum = _AnalysisBranch(
            pipeline=document_pipeline,
            chain=_structured_chain(model, MOMENTUM_PROMPT, MomentumAnalysis),
            topics=MOMENTUM_TOPICS,
            reference_prefix="M",
            form_type="10-Q",
        )
        self._sentiment = _AnalysisBranch(
            pipeline=news_pipeline,
            chain=_structured_chain(model, SENTIMENT_PROMPT, SentimentAnalysis),
            topics=SENTIMENT_TOPICS,
            reference_prefix="S",
        )
        self._aggregation = _structured_chain(
            model, AGGREGATION_PROMPT, FinalRecommendation
        )

    async def analyze(self, query: str, ticker: str, limit: int = 3) -> AgentResponse:
        question = {
            "query": query,
            "ticker": ticker,
            "today": datetime.now(UTC).date().isoformat(),
        }
        (
            (fundamental, fundamental_sources),
            (momentum, momentum_sources),
            (sentiment, sentiment_sources),
        ) = await asyncio.gather(
            self._analyze_branch(self._fundamental, question, limit),
            self._analyze_branch(self._momentum, question, limit),
            self._analyze_branch(self._sentiment, question, limit),
        )

        sources = AgentSources(
            fundamental=fundamental_sources,
            momentum=momentum_sources,
            sentiment=sentiment_sources,
        )
        action_allowed = (
            fundamental is not None
            and fundamental.investment_grade is not None
            and momentum is not None
            and momentum.overall_momentum is not None
            and sentiment is not None
            and sentiment.sentiment_direction is not None
        )
        recommendation = await self._aggregate(
            question,
            {"fundamental": fundamental, "momentum": momentum, "sentiment": sentiment},
            sources,
            action_allowed,
        )
        return AgentResponse(
            query=query,
            ticker=ticker,
            fundamental_analysis=fundamental,
            momentum_analysis=momentum,
            sentiment_analysis=sentiment,
            final_recommendation=recommendation,
            sources=sources,
        )

    async def _analyze_branch(
        self, branch: _AnalysisBranch[Analysis], question: dict[str, str], limit: int
    ) -> tuple[Analysis | None, list[AgentSource]]:
        sources = await asyncio.to_thread(
            self._search_sources, branch, question["query"], question["ticker"], limit
        )
        if not sources:
            return None, sources

        context = json.dumps(
            [source.model_dump(mode="json") for source in sources], ensure_ascii=False
        )
        analysis = await branch.chain.ainvoke({**question, "context": context})
        return analysis, sources

    @staticmethod
    def _search_sources(
        branch: _AnalysisBranch[Analysis], query: str, ticker: str, limit: int
    ) -> list[AgentSource]:
        results: dict[str, SearchResult] = {}
        for topic in branch.topics:
            response = branch.pipeline.search(
                f"{ticker} {topic}\n{query}", k=limit, ticker=ticker, form_type=branch.form_type
            )
            for result in response.results:
                results.setdefault(result.id, result)

        return [
            AgentSource(
                reference=f"{branch.reference_prefix}{index}",
                content=result.content,
                date=result.metadata.report_date,
                source_url=result.metadata.source_url,
            )
            for index, result in enumerate(results.values(), start=1)
        ]

    async def _aggregate(
        self,
        question: dict[str, str],
        analyses: dict[str, BaseModel | None],
        sources: AgentSources,
        action_allowed: bool,
    ) -> FinalRecommendation:
        if all(analysis is None for analysis in analyses.values()):
            return FinalRecommendation(
                action=None,
                confidence=0,
                rationale="Evidência insuficiente para analisar este ticker.",
                key_risks=[],
                key_opportunities=[],
                time_horizon=None,
            )

        context = json.dumps(
            {
                "action_allowed": action_allowed,
                "analyses": {
                    name: analysis.model_dump(mode="json") if analysis is not None else None
                    for name, analysis in analyses.items()
                },
                "sources": sources.model_dump(
                    mode="json", exclude={name: {"__all__": {"content"}} for name in analyses}
                ),
            },
            ensure_ascii=False,
        )
        recommendation = await self._aggregation.ainvoke({**question, "context": context})
        if not action_allowed:
            return recommendation.model_copy(update={"action": None})
        return recommendation
