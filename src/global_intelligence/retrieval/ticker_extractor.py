import re

from global_intelligence.database.repository import ChunkRepository

COMPANY_SUFFIXES = {
    "co", "company", "corp", "corporation", "inc", "incorporated", "llc", "limited",
    "ltd", "plc",
}


class TickerExtractor:
    def __init__(self, documents: ChunkRepository, news: ChunkRepository):
        self._repositories = (documents, news)

    def extract_ticker(self, query: str, ticker: str | None = None) -> str | None:
        companies = {
            (symbol.strip().upper(), name)
            for repository in self._repositories
            for symbol, name in repository.list_companies()
        }
        known_tickers = {symbol for symbol, _ in companies}
        if ticker is not None:
            symbol = ticker.strip().upper()
            return symbol if symbol in known_tickers else None

        tokens = re.findall(r"\$?\w+(?:[.-]\w+)*", query)
        mentioned_tickers = {
            token.lstrip("$").upper()
            for token in tokens
            if token.startswith("$") or len(token) > 2 or token.isupper()
        }
        matches = known_tickers & mentioned_tickers
        query_words = " " + " ".join(re.findall(r"\w+", query.casefold())) + " "

        for symbol, company_name in companies:
            name_words = re.findall(r"\w+", company_name.casefold())
            while name_words and name_words[-1] in COMPANY_SUFFIXES:
                name_words.pop()
            name = " ".join(name_words)
            if name and f" {name} " in query_words:
                matches.add(symbol)

        return next(iter(matches)) if len(matches) == 1 else None
