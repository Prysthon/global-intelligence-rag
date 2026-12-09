import asyncio
import json
import re
from typing import cast

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq

from global_intelligence.database.repository import ChunkRepository
from global_intelligence.models.agent import TickerResolution
from global_intelligence.prompts.financial_analysis import TICKER_PROMPT

COMPANY_SUFFIXES = {
    "co", "company", "corp", "corporation", "inc", "incorporated", "llc", "limited", "ltd",
    "plc",
}


class TickerExtractor:
    def __init__(
        self, documents: ChunkRepository, news: ChunkRepository, model: ChatGroq
    ):
        self._repositories = (documents, news)
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", TICKER_PROMPT),
                ("user", "Pergunta\n{query}\n\nEmpresas indexadas\n{companies}"),
            ]
        )
        self._chain = cast(
            Runnable[dict[str, str], TickerResolution],
            prompt | model.with_structured_output(
                TickerResolution, method="json_schema", strict=True
            ),
        )

    async def extract_ticker(self, query: str) -> str | None:
        companies = await asyncio.to_thread(self._list_companies)
        if not companies:
            return None

        first_matches = self._first_matches(query, companies)
        if len(first_matches) == 1:
            return next(iter(first_matches))

        candidates = {
            ticker: sorted(companies[ticker])
            for ticker in sorted(first_matches or companies)
        }
        resolution = await self._chain.ainvoke(
            {"query": query, "companies": json.dumps(candidates, ensure_ascii=False)}
        )
        ticker = (resolution.ticker or "").strip().upper()
        return ticker if ticker in candidates else None

    def _list_companies(self) -> dict[str, set[str]]:
        companies: dict[str, set[str]] = {}
        for repository in self._repositories:
            for symbol, name in repository.list_companies():
                ticker = symbol.strip().upper()
                if ticker:
                    companies.setdefault(ticker, set()).add(name)
        return companies

    @classmethod
    def _first_matches(cls, query: str, companies: dict[str, set[str]]) -> set[str]:
        mentions: list[tuple[re.Match[str], str]] = []

        for match in re.finditer(r"\$?\w+(?:[.-]\w+)*", query):
            token = match.group()
            ticker = token.lstrip("$").upper()
            if ticker in companies and (
                token.startswith("$") or len(token) > 2 or token.isupper()
            ):
                mentions.append((match, ticker))

        for ticker, names in companies.items():
            for name in names:
                match = cls._company_match(query, name)
                if match:
                    mentions.append((match, ticker))

        if not mentions:
            return set()

        first_match, _ = min(mentions, key=lambda mention: (mention[0].start(), -mention[0].end()))
        return {ticker for match, ticker in mentions if match.span() == first_match.span()}

    @staticmethod
    def _company_match(query: str, name: str) -> re.Match[str] | None:
        words = re.findall(r"\w+", name)
        name_end = len(words)
        while name_end and words[name_end - 1].casefold() in COMPANY_SUFFIXES:
            name_end -= 1
        if not name_end:
            return None

        pattern = r"\W+".join(re.escape(word) for word in words[:name_end])
        if name_end < len(words):
            suffix = r"\W+".join(re.escape(word) for word in words[name_end:])
            pattern += rf"(?:\W+{suffix})?"
        return re.search(rf"(?<!\w){pattern}(?!\w)", query, flags=re.IGNORECASE)
