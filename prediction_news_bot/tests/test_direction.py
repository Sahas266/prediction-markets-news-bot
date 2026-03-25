"""Tests for DirectionModel."""
import time
import pytest
from src.models.market_definition import MarketDefinition
from src.models.news_item import NewsItem
from src.signal.direction_model import DirectionModel


def _market(event_type: str) -> MarketDefinition:
    return MarketDefinition(
        market_id="m", venue="polymarket",
        title="Test", description="", resolution_rule="",
        event_type=event_type,
        entities=[], aliases=[], keywords=[],
        deadline_ts=time.time() + 86400,
        catalyst_tags=[],
    )


def _item(title: str, body: str = "") -> NewsItem:
    return NewsItem(
        news_id="n", ts=time.time(),
        source="reuters.com", author=None,
        title=title, body=body, url=None,
        source_type="wire",
    )


@pytest.fixture
def model():
    return DirectionModel()


def test_macro_rate_cut_positive(model):
    score, _ = model.score(_market("macro"), _item("Fed cuts rates by 25 bps"))
    assert score > 0


def test_macro_rate_hike_negative(model):
    score, _ = model.score(_market("macro"), _item("Fed hikes rates to combat inflation"))
    assert score < 0


def test_regulatory_approval_positive(model):
    score, _ = model.score(_market("regulatory"), _item("Drug approved by FDA"))
    assert score > 0.5


def test_regulatory_rejected_negative(model):
    score, _ = model.score(_market("regulatory"), _item("FDA issues complete response letter"))
    assert score < -0.5


def test_election_wins_positive(model):
    score, _ = model.score(_market("election"), _item("Candidate wins primary election"))
    assert score > 0


def test_neutral_no_signal(model):
    score, _ = model.score(_market("macro"), _item("Market observers watch central bank closely"))
    assert score == 0.0


def test_score_range(model):
    score, _ = model.score(_market("macro"), _item("Fed cuts rates"))
    assert -1.0 <= score <= 1.0
