import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class AgentRequest(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    limit: int = Field(default=3, ge=1, le=20, description="Limite de trechos por busca.")


class TickerResolution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticker: str | None


class FundamentalAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    overall_investment_thesis: str
    investment_grade: Literal["A", "B", "C", "D"] | None
    confidence_score: float = Field(ge=0, le=1)
    key_strengths: list[str]
    key_concerns: list[str]


class MomentumAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    overall_momentum: Literal["positive", "neutral", "negative"] | None
    momentum_strength: Literal["strong", "moderate", "weak"] | None
    key_momentum_drivers: list[str]
    momentum_risks: list[str]
    short_term_outlook: Literal["bullish", "neutral", "bearish"] | None
    momentum_score: float | None = Field(ge=0, le=10)


class SentimentAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sentiment_score: float | None = Field(ge=1, le=10)
    sentiment_direction: Literal["Positive", "Neutral", "Negative"] | None
    key_news_themes: list[str]
    recent_catalysts: list[str]
    market_outlook: str


class FinalRecommendation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["BUY", "HOLD", "SELL"] | None
    confidence: float = Field(ge=0, le=1)
    rationale: str
    key_risks: list[str]
    key_opportunities: list[str]
    time_horizon: Literal["Short-term", "Medium-term", "Long-term"] | None


class AgentSource(BaseModel):
    reference: str
    content: str
    date: datetime.date = Field(description="Data de referência do relatório ou da notícia.")
    source_url: str


class AgentSources(BaseModel):
    fundamental: list[AgentSource]
    momentum: list[AgentSource]
    sentiment: list[AgentSource]


class AgentResponse(BaseModel):
    query: str
    ticker: str
    fundamental_analysis: FundamentalAnalysis | None
    momentum_analysis: MomentumAnalysis | None
    sentiment_analysis: SentimentAnalysis | None
    final_recommendation: FinalRecommendation
    sources: AgentSources
