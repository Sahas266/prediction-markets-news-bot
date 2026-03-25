"""Tests for RelevanceModel."""
import time
import pytest
from src.models.market_definition import MarketDefinition
from src.models.news_item import NewsItem
from src.signal.relevance_model import RelevanceModel


def _make_market(**kwargs):
    defaults = dict(
        market_id="m", venue="polymarket",
        title="Will the Fed cut rates?", description="",
        resolution_rule="Resolves YES if Fed cuts rates.",
        event_type="macro",
        entities=["Federal Reserve", "FOMC"],
        aliases=["Fed", "Jerome Powell"],
        keywords=["rate cut", "interest rate", "FOMC", "monetary policy"],
        deadline_ts=time.time() + 86400,
        catalyst_tags=["fomc_meeting"],
    )
    defaults.update(kwargs)
    return MarketDefinition(**defaults)


def _make_item(**kwargs):
    defaults = dict(
        news_id="n1", ts=time.time(),
        source="reuters.com", author=None,
        title="Fed cuts interest rates by 25 basis points",
        body="The Federal Reserve cut interest rates at its FOMC meeting.",
        url=None, source_type="wire",
    )
    defaults.update(kwargs)
    return NewsItem(**defaults)


@pytest.fixture
def model():
    return RelevanceModel()


def test_high_relevance_on_perfect_match(model):
    market = _make_market()
    item = _make_item()
    # Entity match (partial) + keyword hits + event type + catalyst → expect >= 0.5
    score, expl = model.score(market, item, entities=["Federal Reserve"])
    assert score >= 0.50


def test_low_relevance_on_unrelated_news(model):
    market = _make_market()
    item = _make_item(
        title="Bitcoin reaches all-time high of $200k",
        body="Bitcoin ETF inflows hit record levels.",
    )
    score, _ = model.score(market, item, entities=["Bitcoin"])
    assert score < 0.3


def test_score_range(model):
    market = _make_market()
    item = _make_item()
    score, _ = model.score(market, item)
    assert 0.0 <= score <= 1.0


def test_explanation_not_empty(model):
    market = _make_market()
    item = _make_item()
    _, expl = model.score(market, item)
    assert len(expl) >= 1
