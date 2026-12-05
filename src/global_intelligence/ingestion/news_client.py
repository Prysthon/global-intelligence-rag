from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import urlsplit, urlunsplit

import trafilatura
import yfinance as yf

from global_intelligence.models import FilingMetadata


@dataclass(frozen=True)
class NewsStory:
    title: str
    metadata: FilingMetadata


class NewsClient:
    def fetch_news(self, ticker: str, max_stories: int = 10) -> list[NewsStory]:
        if max_stories < 1:
            return []

        ticker = ticker.strip().upper()
        company = yf.Ticker(ticker)
        stories = []
        company_name = None

        candidate_limit = max(50, max_stories)
        for item in company.get_news(count=candidate_limit):
            content = item.get("content") or {}
            if content.get("contentType") != "STORY":
                continue

            url = (content.get("canonicalUrl") or {}).get("url")
            title = content.get("title")
            published = content.get("pubDate")
            if not url or not title or not published:
                continue

            try:
                parts = urlsplit(url)
                published_at = datetime.fromisoformat(published)
                if published_at.tzinfo is None:
                    published_at = published_at.replace(tzinfo=UTC)
                published_date = published_at.astimezone(UTC).date()
            except (TypeError, ValueError, OverflowError):
                continue

            if (
                parts.scheme != "https"
                or parts.netloc.lower() not in ("finance.yahoo.com", "finance.yahoo.com:443")
                or parts.path in ("", "/")
            ):
                continue

            if company_name is None:
                info = company.get_info() or {}
                company_name = info.get("longName") or info.get("shortName") or ticker

            metadata = FilingMetadata(
                ticker=ticker,
                company_name=company_name,
                form_type="NEWS",
                report_date=published_date,
                source_url=urlunsplit(("https", "finance.yahoo.com", parts.path, parts.query, "")),
            )
            stories.append(NewsStory(title=title.strip(), metadata=metadata))
            if len(stories) == max_stories:
                break

        return stories

    def get_text(self, source_url: str) -> str | None:
        downloaded = trafilatura.fetch_url(source_url)
        if not downloaded:
            return None
        return trafilatura.extract(downloaded, url=source_url, include_comments=False)
