"""
News ingestion service — polls RSS feeds and NewsAPI.
Produces NewsItem objects with standardized fields.
"""
from __future__ import annotations

import asyncio
import hashlib
import time
from typing import List, Optional

import feedparser
from src.config import Config
from src.models.news_item import NewsItem


# ── Source configuration ───────────────────────────────────────────────────────
# Each entry: (name, url, source_type)
DEFAULT_RSS_FEEDS: list[tuple[str, str, str]] = [
    ("Reuters Top News", "https://feeds.reuters.com/reuters/topNews", "wire"),
    ("Reuters Business", "https://feeds.reuters.com/reuters/businessNews", "wire"),
    ("Reuters Politics", "https://feeds.reuters.com/reuters/politicsNews", "wire"),
    ("AP Top News", "https://feeds.apnews.com/rss/apf-topnews", "wire"),
    ("AP Politics", "https://feeds.apnews.com/rss/apf-politics", "wire"),
    ("BBC News", "https://feeds.bbci.co.uk/news/rss.xml", "major_media"),
    ("BBC Business", "https://feeds.bbci.co.uk/news/business/rss.xml", "major_media"),
    ("CNBC Top News", "https://www.cnbc.com/id/100003114/device/rss/rss.html", "major_media"),
    ("Politico", "https://rss.politico.com/politics-news.xml", "major_media"),
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/", "major_media"),
]


def _make_news_id(url: Optional[str], source: str, title: str) -> str:
    """Deterministic ID from url or (source, title)."""
    key = url if url else f"{source}:{title}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _parse_ts(entry) -> float:
    """Extract unix timestamp from a feedparser entry."""
    import email.utils
    for attr in ("published_parsed", "updated_parsed"):
        val = getattr(entry, attr, None)
        if val:
            import calendar
            return float(calendar.timegm(val))
    # Fallback: try the raw string
    for attr in ("published", "updated"):
        raw = getattr(entry, attr, None)
        if raw:
            try:
                return float(email.utils.mktime_tz(email.utils.parsedate_tz(raw)))
            except Exception:
                pass
    return time.time()


def _classify_source_type(domain: str) -> str:
    official = ["federalreserve", "whitehouse", "sec.gov", "treasury", "bls.gov", "nber"]
    wire = ["reuters", "apnews", "bloomberg", "afp"]
    social = ["twitter", "x.com", "reddit"]
    if any(o in domain for o in official):
        return "official"
    if any(w in domain for w in wire):
        return "wire"
    if any(s in domain for s in social):
        return "social"
    return "major_media"


class RSSFeedIngestion:
    """Polls a list of RSS feeds and returns new NewsItems."""

    def __init__(self, feeds: list[tuple[str, str, str]] = DEFAULT_RSS_FEEDS) -> None:
        self._feeds = feeds
        self._seen_ids: set[str] = set()

    async def poll_async(self) -> List[NewsItem]:
        """Poll all feeds concurrently and return new items."""
        tasks = [self._poll_feed_async(name, url, stype) for name, url, stype in self._feeds]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        items: list[NewsItem] = []
        for r in results:
            if isinstance(r, list):
                items.extend(r)
        return items

    def poll(self) -> List[NewsItem]:
        """Synchronous poll — for use in backtesting / CLI scripts."""
        items: list[NewsItem] = []
        for name, url, stype in self._feeds:
            try:
                items.extend(self._poll_feed(name, url, stype))
            except Exception as e:
                print(f"[ingestion] Error polling {name}: {e}")
        return items

    async def _poll_feed_async(self, name: str, url: str, stype: str) -> List[NewsItem]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._poll_feed, name, url, stype)

    def _poll_feed(self, name: str, url: str, stype: str) -> List[NewsItem]:
        feed = feedparser.parse(url)
        items: list[NewsItem] = []
        for entry in feed.entries:
            raw_url = getattr(entry, "link", None)
            title = getattr(entry, "title", "")
            body = getattr(entry, "summary", "") or ""
            news_id = _make_news_id(raw_url, name, title)

            if news_id in self._seen_ids:
                continue
            self._seen_ids.add(news_id)

            ts = _parse_ts(entry)
            # Skip very old items
            if time.time() - ts > 3 * 3600:
                continue

            domain = url.split("/")[2] if "/" in url else url
            source_type = _classify_source_type(domain)

            items.append(
                NewsItem(
                    news_id=news_id,
                    ts=ts,
                    source=domain,
                    author=getattr(entry, "author", None),
                    title=title,
                    body=body,
                    url=raw_url,
                    source_type=source_type,
                    raw_entities=[],
                    metadata={"feed_name": name, "feed_url": url},
                )
            )
        return items


class NewsAPIIngestion:
    """Polls NewsAPI.org for top headlines."""

    def __init__(self, api_key: str, language: str = "en") -> None:
        self._api_key = api_key
        self._language = language
        self._seen_ids: set[str] = set()

    async def poll_async(self) -> List[NewsItem]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.poll)

    def poll(self) -> List[NewsItem]:
        if not self._api_key:
            return []
        try:
            from newsapi import NewsApiClient
            client = NewsApiClient(api_key=self._api_key)
            response = client.get_top_headlines(language=self._language, page_size=100)
            articles = response.get("articles", [])
        except Exception as e:
            print(f"[newsapi] Error: {e}")
            return []

        items: list[NewsItem] = []
        for a in articles:
            raw_url = a.get("url")
            title = a.get("title") or ""
            body = a.get("description") or a.get("content") or ""
            news_id = _make_news_id(raw_url, "newsapi", title)
            if news_id in self._seen_ids:
                continue
            self._seen_ids.add(news_id)

            # Parse timestamp
            import dateutil.parser
            published_at = a.get("publishedAt", "")
            try:
                ts = dateutil.parser.parse(published_at).timestamp()
            except Exception:
                ts = time.time()

            source_name = (a.get("source") or {}).get("name", "") or ""
            domain = source_name.lower().replace(" ", "")

            items.append(
                NewsItem(
                    news_id=news_id,
                    ts=ts,
                    source=source_name,
                    author=a.get("author"),
                    title=title,
                    body=body,
                    url=raw_url,
                    source_type=_classify_source_type(domain),
                    raw_entities=[],
                    metadata={"provider": "newsapi"},
                )
            )
        return items


class NewsIngestionService:
    """Combines multiple ingestion sources into a single poll interface."""

    def __init__(self, config: Config) -> None:
        self._sources: list = [RSSFeedIngestion()]
        if config.NEWSAPI_KEY:
            self._sources.append(NewsAPIIngestion(config.NEWSAPI_KEY))

    async def poll_async(self) -> List[NewsItem]:
        tasks = [s.poll_async() for s in self._sources]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        items: list[NewsItem] = []
        for r in results:
            if isinstance(r, list):
                items.extend(r)
        return items

    def poll(self) -> List[NewsItem]:
        items: list[NewsItem] = []
        for s in self._sources:
            try:
                items.extend(s.poll())
            except Exception as e:
                print(f"[ingestion] Source error: {e}")
        return items
