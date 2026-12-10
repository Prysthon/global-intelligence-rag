import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.runnables import RunnableLambda
from langchain_groq import ChatGroq

from global_intelligence.database.repository import ChunkRepository
from global_intelligence.models.agent import TickerResolution
from global_intelligence.retrieval.ticker_extractor import TickerExtractor

DATASET_PATH = Path(__file__).resolve().parents[2] / "evaluations/datasets/ticker.json"
DATASET_CASES = {
    case["id"]: case for case in json.loads(DATASET_PATH.read_text(encoding="utf-8"))
}


@pytest.fixture
def documents():
    repository = Mock(spec=ChunkRepository)
    repository.list_companies.return_value = []
    return repository


@pytest.fixture
def news():
    repository = Mock(spec=ChunkRepository)
    repository.list_companies.return_value = []
    return repository


@pytest.fixture
def dataset_case(request, documents, news):
    case = DATASET_CASES[request.param]
    companies = [
        (ticker, name)
        for ticker, names in case["catalog"].items()
        for name in names
    ]
    documents.list_companies.return_value = companies[:1]
    news.list_companies.return_value = companies[1:]
    return case


@pytest.fixture
def llm():
    return AsyncMock(return_value=TickerResolution(ticker=None))


@pytest.fixture
def extractor(documents, news, llm):
    async def respond(prompt):
        return await llm(prompt)

    model = Mock(spec=ChatGroq)
    model.with_structured_output.return_value = RunnableLambda(respond)
    return TickerExtractor(documents, news, model)


def assert_llm_prompt(llm, query, candidates):
    llm.assert_awaited_once()
    prompt = llm.await_args.args[0]
    question, catalog = prompt.to_messages()[-1].content.split(
        "\n\nEmpresas indexadas\n", maxsplit=1
    )
    assert question == f"Pergunta\n{query}"
    assert json.loads(catalog) == candidates


@pytest.mark.parametrize(
    "dataset_case",
    ["lowercase-cashtag", "company-name-without-suffix", "first-company-mentioned"],
    indirect=True,
)
def test_resolves_indexed_company_without_llm(extractor, llm, dataset_case):
    result = asyncio.run(extractor.extract_ticker(dataset_case["query"]))

    assert result == dataset_case["expected_ticker"]
    llm.assert_not_awaited()


@pytest.mark.parametrize(
    ("dataset_case", "llm_ticker"),
    [
        ("unindexed-ticker", "TSLA"),
        ("indirect-company-reference", " aapl "),
        ("unrelated-query-with-short-ticker-word", None),
    ],
    indirect=["dataset_case"],
)
def test_resolves_or_rejects_ticker_with_llm(extractor, llm, dataset_case, llm_ticker):
    query = dataset_case["query"]
    llm.return_value = TickerResolution(ticker=llm_ticker)

    assert asyncio.run(extractor.extract_ticker(query)) == dataset_case["expected_ticker"]
    assert_llm_prompt(llm, query, dataset_case["catalog"])


def test_returns_none_without_llm_when_catalog_is_empty(extractor, llm):
    assert asyncio.run(extractor.extract_ticker("Qual foi o resultado de AAPL?")) is None
    llm.assert_not_awaited()


def test_resolves_company_indexed_only_in_news(extractor, news, llm):
    news.list_companies.return_value = [("MSFT", "Microsoft Corporation")]

    assert (
        asyncio.run(extractor.extract_ticker("Qual foi o resultado de MSFT?")) == "MSFT"
    )
    llm.assert_not_awaited()


@pytest.mark.parametrize(
    ("llm_ticker", "expected"),
    [("GOOGL", "GOOGL"), ("AAPL", None)],
    ids=["matching-share-class", "indexed-ticker-outside-candidates"],
)
def test_limits_llm_candidates_for_ambiguous_company_name(
    extractor, documents, llm, llm_ticker, expected
):
    query = "Como foi o trimestre da Alphabet?"
    documents.list_companies.return_value = [
        ("AAPL", "Apple Inc."),
        ("GOOG", "Alphabet Inc."),
        ("GOOGL", "Alphabet Inc."),
    ]
    llm.return_value = TickerResolution(ticker=llm_ticker)

    assert asyncio.run(extractor.extract_ticker(query)) == expected
    assert_llm_prompt(
        llm, query, {"GOOG": ["Alphabet Inc."], "GOOGL": ["Alphabet Inc."]}
    )
