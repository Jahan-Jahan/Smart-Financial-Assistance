import shutil
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from finance_ai_core.common.types import Category, ExtractedReceipt, Severity
from finance_api.db import Database
from finance_api.service import FinanceService

MARCH = date(2025, 3, 10)


def make_service(**kwargs) -> FinanceService:
    return FinanceService(Database(), **kwargs)


def test_add_transaction_classifies_scores_and_stores():
    svc = make_service()
    result = svc.add_transaction("u1", Decimal("4.50"), MARCH, "Starbucks coffee")
    assert result.transaction.id and result.classification.category == Category.FOOD
    assert result.classification.source == "rules" and 1 <= result.necessity.score <= 5
    assert [t.id for t in svc.list_transactions("u1", 2025, 3)] == [result.transaction.id]


def test_category_override_is_used_and_marked_as_user_choice():
    result = make_service().add_transaction("u1", Decimal("9"), MARCH, "Starbucks coffee", category=Category.TECH)
    assert result.classification.category == Category.TECH
    assert result.classification.source == "user" and result.classification.confidence == 1.0


def test_input_validation():
    svc = make_service()
    with pytest.raises(ValueError):
        svc.add_transaction("u1", Decimal("0"), MARCH, "x")
    with pytest.raises(ValueError):
        svc.add_transaction("u1", Decimal("-5"), MARCH, "x")
    with pytest.raises(ValueError):
        svc.add_transaction("u1", Decimal("5"), MARCH, "   ")
    with pytest.raises(ValueError):
        svc.add_transaction("u1", Decimal("5"), MARCH, "x" * 201)
    with pytest.raises(ValueError):
        svc.set_income("u1", Decimal("0"))
    with pytest.raises(ValueError):
        svc.set_budget("u1", Category.FOOD, Decimal("-1"))


def test_budget_alert_fires_once_when_the_threshold_is_crossed():
    svc = make_service()
    svc.set_budget("u1", Category.ENTERTAINMENT, Decimal("100"))
    assert svc.add_transaction("u1", Decimal("50"), MARCH, "Netflix").advisories == []
    crossing = svc.add_transaction("u1", Decimal("35"), MARCH, "cinema tickets")
    assert [(e.severity, e.category) for e in crossing.advisories] == [(Severity.WARNING, Category.ENTERTAINMENT)]
    assert crossing.advisories[0].triggered_by_transaction_id == crossing.transaction.id
    assert svc.add_transaction("u1", Decimal("2"), MARCH, "game").advisories == []   # no repeat alert
    assert len(svc.list_advisories("u1")) == 1                                       # and it was persisted


def test_budget_history_is_per_month():
    svc = make_service()
    svc.set_budget("u1", Category.ENTERTAINMENT, Decimal("100"))
    svc.add_transaction("u1", Decimal("90"), date(2025, 2, 10), "Netflix")
    assert svc.add_transaction("u1", Decimal("10"), MARCH, "Netflix").advisories == []   # February does not count


def test_rule_alert_requires_income_to_be_set():
    svc = make_service()
    assert svc.add_transaction("u1", Decimal("2000"), MARCH, "rent payment").advisories == []
    svc.set_income("u2", Decimal("3000"))
    assert len(svc.add_transaction("u2", Decimal("2000"), MARCH, "rent payment").advisories) == 1


def test_monthly_summary_totals_groups_and_savings_flag():
    svc = make_service(today=lambda: date(2025, 4, 15))   # March is over, April is current
    svc.set_income("u1", Decimal("3000"))
    svc.set_budget("u1", Category.FOOD, Decimal("100"))
    svc.add_transaction("u1", Decimal("90"), MARCH, "Starbucks coffee")
    svc.add_transaction("u1", Decimal("1000"), MARCH, "rent payment")

    march = svc.monthly_summary("u1", 2025, 3)
    assert march["total_spent"] == Decimal("1090") and march["transaction_count"] == 2
    assert march["by_category"][Category.FOOD] == Decimal("90")
    assert march["month_is_over"] is True
    assert any("savings" in a.message for a in march["alerts"])        # shortfall is reported for a closed month
    assert any(a.category == Category.FOOD for a in march["alerts"])   # 90% of the food budget
    assert abs(march["budgets"][0].pct_used - 0.9) < 1e-9

    april = svc.monthly_summary("u1", 2025, 4)
    assert april["month_is_over"] is False and april["transaction_count"] == 0


def test_delete_transaction():
    svc = make_service()
    txn = svc.add_transaction("u1", Decimal("5"), MARCH, "coffee").transaction
    assert svc.delete_transaction("u1", txn.id) is True
    assert svc.list_transactions("u1") == []


# ---- receipts ---------------------------------------------------------------------

class FakePipeline:
    def extract(self, image_bytes: bytes) -> ExtractedReceipt:
        return ExtractedReceipt(raw_text="CAFE ROMA\nTOTAL 8.37", amount=Decimal("8.37"),
                                transaction_date=MARCH, merchant_name="Starbucks", confidence=0.9)


def test_extract_receipt_suggests_a_category_and_stores_nothing():
    svc = make_service(receipt_extractor_factory=FakePipeline)
    result = svc.extract_receipt(b"image-bytes")
    assert result.receipt.amount == Decimal("8.37")
    assert result.suggested_category.category == Category.FOOD
    assert svc.list_transactions("u1") == []


def test_extract_receipt_requires_configuration():
    with pytest.raises(RuntimeError):
        make_service().extract_receipt(b"x")


def test_real_pipeline_end_to_end_with_tesseract(tmp_path):
    pytest.importorskip("cv2")
    pytest.importorskip("pytesseract")
    pytest.importorskip("PIL")
    if shutil.which("tesseract") is None:
        pytest.skip("tesseract binary not found")
    from eval.make_synthetic_receipts import FONT_CANDIDATES, generate
    from finance_api.service import build_receipt_pipeline

    if not any(Path(f).exists() for f in FONT_CANDIDATES):
        pytest.skip("no monospace TrueType font available")
    label = next(lab for lab in generate(tmp_path, count=4, seed=7) if lab["condition"] == "clean")
    svc = make_service(receipt_extractor_factory=lambda: build_receipt_pipeline("tesseract"))
    result = svc.extract_receipt((tmp_path / label["file"]).read_bytes())
    assert result.receipt.amount == Decimal(label["total"])
    assert result.receipt.transaction_date == date.fromisoformat(label["date"])
    with pytest.raises(ValueError):
        svc.extract_receipt(b"this is not an image")
