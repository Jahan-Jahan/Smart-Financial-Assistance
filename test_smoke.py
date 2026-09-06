"""
Smoke tests for the AI core. Run with: python -m pytest finance_ai_core/tests/ -v
These are not exhaustive unit tests, they verify the modules import and
behave sanely end-to-end.
"""
from datetime import date
from decimal import Decimal

import numpy as np

from finance_ai_core.advisory.risk_engine import CategoryBudget, RiskEngine
from finance_ai_core.common.types import Category, Severity, Transaction
from finance_ai_core.nlp.classifier import (
    KeywordRuleClassifier,
    MLCategoryClassifier,
    TransactionClassifier,
)
from finance_ai_core.nlp.necessity import NecessityScorer
from finance_ai_core.ocr.extractor import _parse_amount, _parse_date, _guess_merchant_name
from finance_ai_core.ocr.preprocessor import PreprocessConfig, ReceiptPreprocessor


# ---- OCR preprocessing ----------------------------------------------------

def test_preprocessor_on_synthetic_image():
    """Use a synthetic noisy grayscale array instead of a real photo so the
    test has no external file dependency."""
    rng = np.random.default_rng(42)
    fake_receipt = (rng.random((400, 300, 3)) * 255).astype(np.uint8)
    pre = ReceiptPreprocessor(PreprocessConfig(deskew=False))
    result = pre.process(image_array=fake_receipt)
    assert result.ndim == 2  # grayscale/binary output
    assert result.shape[0] <= 2000 and result.shape[1] <= 2000
    print("OK: preprocessor produced", result.shape, result.dtype)


def test_field_parsing_heuristics():
    assert _parse_amount("Total: $42.99") == Decimal("42.99")
    assert _parse_amount("no numbers here") is None
    assert _parse_date("Date: 03/15/2024") == date(2024, 3, 15)
    merchant = _guess_merchant_name(["STARBUCKS #4821", "03/15/2024", "Total: $5.75"])
    assert merchant == "STARBUCKS #4821"
    print("OK: field parsing heuristics")


# ---- NLP classification ----------------------------------------------------

def test_keyword_classifier():
    clf = KeywordRuleClassifier()
    result = clf.classify("Starbucks coffee run")
    assert result.category == Category.FOOD
    assert result.confidence > 0
    print("OK: keyword classifier ->", result.category.value, result.confidence)


def test_ml_classifier_trains_and_predicts():
    descriptions = [
        "starbucks coffee", "grocery store run", "mcdonalds lunch",
        "netflix subscription", "spotify premium", "movie tickets",
        "uber ride home", "gas station fillup", "parking garage fee",
        "electric bill payment", "internet bill", "water utility",
    ]
    labels = [
        "Food", "Food", "Food",
        "Entertainment", "Entertainment", "Entertainment",
        "Transport", "Transport", "Transport",
        "Utilities", "Utilities", "Utilities",
    ]
    clf = MLCategoryClassifier()
    clf.train(descriptions, labels)
    result = clf.classify("chipotle burrito lunch")
    assert result.category in (Category.FOOD, Category.OTHER)
    print("OK: ML classifier ->", result.category.value, f"{result.confidence:.2f}")


def test_composed_transaction_classifier_falls_back_to_rules():
    # Untrained ML model -> should transparently use keyword rules.
    composed = TransactionClassifier()
    result = composed.classify("Spent $10 on coffee")
    assert result.category == Category.FOOD
    print("OK: composed classifier fallback ->", result.category.value)


# ---- Necessity scoring ------------------------------------------------------

def test_necessity_scoring():
    scorer = NecessityScorer()
    rent = scorer.score("Monthly rent payment", Category.HOUSING, Decimal("1500"))
    coffee = scorer.score("Starbucks coffee", Category.FOOD, Decimal("6.50"))
    assert rent.score >= coffee.score
    assert rent.score == 5
    print("OK: necessity ->", rent.score, "(rent) vs", coffee.score, "(coffee)")


# ---- Risk engine -------------------------------------------------------------

def test_risk_engine_flags_over_budget_category():
    engine = RiskEngine(safe_zone_pct=0.80, critical_zone_pct=1.00)
    txns = [
        Transaction(
            user_id="u1", amount=Decimal("180"), transaction_date=date.today(),
            raw_description="dining out", category=Category.ENTERTAINMENT,
            necessity_score=1,
        )
    ]
    budgets = [CategoryBudget(category=Category.ENTERTAINMENT, allocated_amount=Decimal("200"))]
    events = engine.check_category_budget("u1", txns, budgets)
    assert len(events) == 1
    assert events[0].severity == Severity.WARNING
    print("OK: risk engine safe-zone alert ->", events[0].message)


def test_risk_engine_50_30_20_rule():
    engine = RiskEngine()
    txns = [
        Transaction(user_id="u1", amount=Decimal("1200"), transaction_date=date.today(),
                    raw_description="rent", category=Category.HOUSING, necessity_score=5),
        Transaction(user_id="u1", amount=Decimal("900"), transaction_date=date.today(),
                    raw_description="shopping spree", category=Category.ENTERTAINMENT, necessity_score=1),
    ]
    events = engine.check_budget_rule("u1", txns, monthly_income=Decimal("3000"))
    # wants = 900/3000 = 30% -> right at target, no alert
    # needs = 1200/3000 = 40% -> under target, no alert
    # so we expect no CRITICAL/WARNING here; let's push wants over target instead
    txns.append(Transaction(user_id="u1", amount=Decimal("300"), transaction_date=date.today(),
                             raw_description="concert tickets", category=Category.ENTERTAINMENT, necessity_score=1))
    events = engine.check_budget_rule("u1", txns, monthly_income=Decimal("3000"))
    wants_events = [e for e in events if "wants" in e.message]
    assert len(wants_events) == 1
    print("OK: 50/30/20 rule ->", wants_events[0].message)


if __name__ == "__main__":
    test_preprocessor_on_synthetic_image()
    test_field_parsing_heuristics()
    test_keyword_classifier()
    test_ml_classifier_trains_and_predicts()
    test_composed_transaction_classifier_falls_back_to_rules()
    test_necessity_scoring()
    test_risk_engine_flags_over_budget_category()
    test_risk_engine_50_30_20_rule()
    print("\nAll smoke tests passed.")
