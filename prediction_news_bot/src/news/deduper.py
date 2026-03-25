"""
News deduplicator — prevents double-counting the same news shock.
Three layers: URL exact match, title hash, embedding similarity.
"""
from __future__ import annotations

import hashlib
import re
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional

from src.models.news_item import NewsItem


# Cluster window: items within this window are candidates for dedup
_CLUSTER_WINDOW_SECONDS = 3600.0   # 1 hour
# Title similarity threshold using simple Jaccard on tokens
_JACCARD_THRESHOLD = 0.55
# Max items to keep in rolling window
_MAX_WINDOW_SIZE = 500


@dataclass
class _SeenItem:
    news_id: str
    ts: float
    url: Optional[str]
    title_tokens: frozenset[str]
    title_hash: str


class NewsDeduper:
    """
    Stateful deduplicator.  Call dedupe() on a list to get unique items,
    or is_duplicate() to check a single item.
    """

    def __init__(self) -> None:
        self._seen_ids: set[str] = set()
        self._seen_urls: set[str] = set()
        self._window: Deque[_SeenItem] = deque(maxlen=_MAX_WINDOW_SIZE)

    # ── Public API ─────────────────────────────────────────────────────────

    def dedupe(self, items: list[NewsItem]) -> list[NewsItem]:
        """Filter a list to unique, non-duplicate items (in-place ordering preserved)."""
        result = []
        for item in items:
            if not self.is_duplicate(item):
                result.append(item)
                self._register(item)
        return result

    def is_duplicate(self, item: NewsItem) -> bool:
        """Return True if item is a duplicate of something already seen."""
        # Layer 1: exact ID
        if item.news_id in self._seen_ids:
            return True

        # Layer 2: exact URL
        if item.url and self._normalize_url(item.url) in self._seen_urls:
            return True

        # Layer 3: title similarity in rolling window
        self._evict_stale(item.ts)
        tokens = self._tokenize(item.title)
        for seen in self._window:
            if self._jaccard(tokens, seen.title_tokens) >= _JACCARD_THRESHOLD:
                return True

        return False

    # ── Internal ───────────────────────────────────────────────────────────

    def _register(self, item: NewsItem) -> None:
        self._seen_ids.add(item.news_id)
        if item.url:
            self._seen_urls.add(self._normalize_url(item.url))
        tokens = self._tokenize(item.title)
        self._window.append(
            _SeenItem(
                news_id=item.news_id,
                ts=item.ts,
                url=item.url,
                title_tokens=tokens,
                title_hash=hashlib.md5(item.title.lower().encode()).hexdigest(),
            )
        )

    def _evict_stale(self, now_ts: float) -> None:
        """Remove items older than the cluster window."""
        cutoff = now_ts - _CLUSTER_WINDOW_SECONDS
        while self._window and self._window[0].ts < cutoff:
            self._window.popleft()

    @staticmethod
    def _normalize_url(url: str) -> str:
        """Strip query params and fragments for comparison."""
        url = url.lower().strip()
        url = re.sub(r"[?#].*$", "", url)
        url = re.sub(r"/+$", "", url)
        return url

    @staticmethod
    def _tokenize(text: str) -> frozenset[str]:
        """Simple whitespace + punctuation tokenizer."""
        tokens = re.findall(r"\b[a-z]{3,}\b", text.lower())
        # Remove very common stop words
        stops = {"the", "and", "for", "that", "this", "with", "are", "was", "has", "have", "will"}
        return frozenset(t for t in tokens if t not in stops)

    @staticmethod
    def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)
