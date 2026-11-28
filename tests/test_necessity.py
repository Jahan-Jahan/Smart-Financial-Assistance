from decimal import Decimal

from finance_ai_core.common.types import Category
from finance_ai_core.nlp.necessity import NecessityScorer


def test_scores_stay_in_range_and_have_rationale():
    scorer = NecessityScorer()
    for category in Category:
        result = scorer.score("anything", category, Decimal("10"))
        assert 1 <= result.score <= 5 and result.rationale


def test_essential_keyword_raises_score_whole_word_only():
    scorer = NecessityScorer()
    base = scorer.score("something", Category.OTHER).score
    assert scorer.score("Monthly rent", Category.OTHER).score == base + 1
    assert scorer.score("Current account fee", Category.OTHER).score == base   # "current" != "rent"


def test_large_amount_lowers_score_for_essential_categories():
    scorer = NecessityScorer()
    normal = scorer.score("weekly shop", Category.FOOD, Decimal("40")).score
    splurge = scorer.score("weekly shop", Category.FOOD, Decimal("400")).score
    assert splurge == normal - 1
